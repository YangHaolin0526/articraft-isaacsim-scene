"""Stage 4 — articulation + physics -> URDF (+ Isaac PhysX physics.json sidecar).

Deterministic URDF assembly (robust) on top of the geometry-measured
articulation.json from stage 3, with physical property *values* filled by an LLM
(mass/density, static+dynamic friction, restitution, joint drive dynamics) so the
asset drops cleanly into Isaac Sim's PhysX solver. Soft/deformable assets get a
deformable material block instead of joints.

Collision = primitive box proxy per link (PhysX-friendly, like the haolin codegen).
Visual = the per-part OBJ exported by the segmenter (URDF-importer friendly).
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from xml.sax.saxutils import escape

import llm
from catalog import load_catalog
from config import ASSETS_DIR, HY_VENV_PYTHON, LLM_PLANNER, TARGET_HEIGHT_M

GLB2OBJ = Path(__file__).resolve().parent / "glb_to_obj.py"

PHYS_SYSTEM = "You are a physics TD assigning PhysX/Isaac-Sim material and joint properties. Output ONLY strict JSON."

PHYS_PROMPT = """Object: {name} (category {category}). Materials: {materials}.
It will be simulated in Isaac Sim (PhysX). Real approx height: {height} m.
Links (box dims in meters, x y z):
{links}
Joints:
{joints}

Return strict JSON:
{{
  "links": {{ "<link>": {{"mass_kg": <num>, "friction_static": <0..1.5>,
     "friction_dynamic": <0..1.5>, "restitution": <0..0.9>, "material": "<short>"}} }},
  "joints": {{ "<joint>": {{"damping": <num>, "friction": <num>, "stiffness": <num>,
     "effort": <num N or Nm>, "velocity": <num>}} }},
  "solver_hint": {{"position_iterations": <int>, "velocity_iterations": <int>}}
}}
CRITICAL: give the REAL-WORLD mass of each part in kg, as a whole object — most things are
hollow shells, NOT solid blocks (a filing cabinet body ~25kg and a drawer ~4kg, a laptop
lid ~0.6kg, a microwave door ~1.5kg). Do NOT multiply density by bounding-box volume.
Pick effort/velocity to actuate that mass smoothly. Return ONLY JSON."""

# conservative fallbacks if the LLM call fails
DEFAULT_LINK = {"mass_kg": None, "density_kgm3": 300.0, "friction_static": 0.7,
                "friction_dynamic": 0.5, "restitution": 0.1, "material": "generic"}
DEFAULT_JOINT = {"damping": 2.0, "friction": 1.0, "stiffness": 0.0, "effort": 80.0, "velocity": 1.0}


def _box_inertia(mass: float, sx: float, sy: float, sz: float) -> tuple[float, float, float]:
    ixx = mass / 12.0 * (sy * sy + sz * sz)
    iyy = mass / 12.0 * (sx * sx + sz * sz)
    izz = mass / 12.0 * (sx * sx + sy * sy)
    return ixx, iyy, izz


def _center(bb_min, bb_max):
    return [(bb_min[i] + bb_max[i]) / 2.0 for i in range(3)]


def _prismatic_travel(part, body, axis):
    """Geometric closing travel (normalized units): how far the part protrudes past
    the body footprint along the opening axis. Computed, not guessed (per the
    sim-ready-segment skill: close = front_edge - part_front)."""
    ai = max(range(3), key=lambda i: abs(axis[i]))
    if axis[ai] < 0:  # opens toward -axis: protrudes below body min
        return max(body["bbox_min"][ai] - part["bbox_min"][ai], 0.0)
    return max(part["bbox_max"][ai] - body["bbox_max"][ai], 0.0)  # opens toward +axis


def _extent(bb_min, bb_max):
    return [max(bb_max[i] - bb_min[i], 1e-4) for i in range(3)]


def _phys_props(entry, links_desc, joints_desc, height, model):
    try:
        reply = llm.chat(
            [{"role": "system", "content": PHYS_SYSTEM},
             {"role": "user", "content": PHYS_PROMPT.format(
                 name=entry["name"], category=entry.get("category", "?"),
                 materials=entry.get("materials", "generic"), height=round(height, 3),
                 links=links_desc, joints=joints_desc)}],
            model=model, temperature=0.4, max_tokens=2000, timeout=120)
        return llm.extract_json(reply)
    except Exception as e:  # noqa: BLE001
        print(f"[stage4] physics LLM failed ({str(e)[:100]}); using defaults")
        return {}


def build(slug: str, model: str = LLM_PLANNER) -> dict:
    entry = next((e for e in load_catalog() if e["slug"] == slug), None)
    if entry is None:
        raise SystemExit(f"slug {slug!r} not in catalog")
    asset_dir = ASSETS_DIR / slug
    art = json.loads((asset_dir / "seg" / "articulation.json").read_text())
    meshes_dir = asset_dir / "meshes"
    meshes_dir.mkdir(exist_ok=True)

    parts = {p["name"]: p for p in art["parts"]}
    # meters scale: normalized height (body z-extent) -> real height
    body = parts.get("body") or next(iter(parts.values()))
    norm_h = _extent(body["bbox_min"], body["bbox_max"])[2]
    height_m = float(entry.get("scale_hint_m") or TARGET_HEIGHT_M)
    f = height_m / max(norm_h, 1e-3)

    # joint lookup by part name
    joints = {j["part"]: j for j in art.get("articulation", [])}

    # describe links/joints for the LLM
    links_desc, joints_desc = [], []
    for name, p in parts.items():
        ext = [round(e * f, 4) for e in _extent(p["bbox_min"], p["bbox_max"])]
        links_desc.append(f"  - {name}: {ext}")
    for part, j in joints.items():
        joints_desc.append(f"  - {part}_joint: {j.get('joint')} axis {j.get('axis')}")
    props = _phys_props(entry, "\n".join(links_desc), "\n".join(joints_desc) or "  (none)",
                        height_m, model)
    lp = props.get("links", {})
    jp = props.get("joints", {})

    # textured visual meshes: convert each part GLB -> OBJ+MTL+PNG via trimesh
    # (preserves the Hunyuan texture, which Blender's OBJ export drops). Each part
    # goes in its own subdir so the material.mtl / texture PNG names don't collide.
    visuals = {}
    for name in parts:
        glb = asset_dir / "seg" / f"part_{name}.glb"
        if not glb.exists():
            continue
        sub = meshes_dir / name
        sub.mkdir(parents=True, exist_ok=True)
        obj = sub / f"{name}.obj"
        try:
            subprocess.run([str(HY_VENV_PYTHON), str(GLB2OBJ), str(glb), str(obj)],
                           check=True, capture_output=True, timeout=300)
            visuals[name] = f"{name}/{name}.obj"
        except Exception as e:  # noqa: BLE001  fall back to self-contained textured GLB
            print(f"[stage4] glb->obj {name} failed ({str(e)[:80]}); referencing GLB")
            shutil.copy(glb, meshes_dir / f"{name}.glb")
            visuals[name] = f"{name}.glb"

    import math

    # assemble URDF + physics sidecar
    urdf_links, urdf_joints = [], []
    phys = {"object": slug, "engine": "isaac-physx", "units": "meters",
            "scale_to_meters": round(f, 6), "links": {}, "joints": {},
            "solver": props.get("solver_hint", {"position_iterations": 16, "velocity_iterations": 1})}

    def _urdf_type(jt):
        return {"continuous": ("continuous", False), "prismatic": ("prismatic", True),
                "revolute": ("revolute", True), "hinge": ("revolute", True)}.get(jt, ("fixed", False))

    # joint origin (meters) per child link -> used to express its visual/collision in link frame
    joint_origin = {}
    for part, j in joints.items():
        og = j.get("hinge_origin") or _center(parts[part]["bbox_min"], parts[part]["bbox_max"])
        joint_origin[part] = [round(v * f, 5) for v in og]

    for name, p in parts.items():
        c = [v * f for v in _center(p["bbox_min"], p["bbox_max"])]
        ext = [round(v * f, 5) for v in _extent(p["bbox_min"], p["bbox_max"])]
        oj = joint_origin.get(name, [0.0, 0.0, 0.0])  # link frame offset from world
        co = [round(c[i] - oj[i], 5) for i in range(3)]   # box center in link frame
        vo = [round(-oj[i], 5) for i in range(3)]         # mesh (world coords) in link frame
        m = {**DEFAULT_LINK, **lp.get(name, {})}
        vol = ext[0] * ext[1] * ext[2]
        if m.get("mass_kg"):
            mass = max(round(float(m["mass_kg"]), 4), 0.02)
        else:  # fallback: hollow-shell approximation, not solid block
            mass = max(round(m.get("density_kgm3", 300.0) * vol * 0.15, 4), 0.02)
        ixx, iyy, izz = _box_inertia(mass, *ext)
        vis = visuals.get(name)
        vis_xml = (f'    <visual><origin xyz="{vo[0]} {vo[1]} {vo[2]}"/>'
                   f'<geometry><mesh filename="meshes/{vis}" scale="{f:.5f} {f:.5f} {f:.5f}"/></geometry></visual>\n'
                   if vis else "")
        urdf_links.append(
            f'  <link name="{name}">\n'
            f'    <inertial><origin xyz="{co[0]} {co[1]} {co[2]}"/>'
            f'<mass value="{mass}"/>'
            f'<inertia ixx="{ixx:.5f}" ixy="0" ixz="0" iyy="{iyy:.5f}" iyz="0" izz="{izz:.5f}"/></inertial>\n'
            f'{vis_xml}'
            f'    <collision><origin xyz="{co[0]} {co[1]} {co[2]}"/>'
            f'<geometry><box size="{ext[0]} {ext[1]} {ext[2]}"/></geometry></collision>\n'
            f'  </link>')
        phys["links"][name] = {"mass_kg": mass, "box_size_m": ext,
                               "friction_static": m["friction_static"],
                               "friction_dynamic": m["friction_dynamic"],
                               "restitution": m["restitution"], "material": m["material"]}

    for part, j in joints.items():
        jn = f"{part}_joint"
        urdf_type, has_limit = _urdf_type(j.get("joint", "fixed"))
        axis = j.get("axis", [0, 0, 1])
        origin = joint_origin[part]
        rng = j.get("range", [0, 0])
        if urdf_type == "prismatic":
            # modeled pose (q=0) is the open extreme; closed flush at q=-travel.
            travel = round(_prismatic_travel(parts[part], body, axis) * f, 5)
            lo, hi = -travel, 0.0
        else:  # revolute / continuous: range is degrees
            lo, hi = round(math.radians(min(rng)), 5), round(math.radians(max(rng)), 5)
        jd = {**DEFAULT_JOINT, **jp.get(jn, {})}
        limit_xml = (f'<limit lower="{lo}" upper="{hi}" effort="{jd["effort"]}" velocity="{jd["velocity"]}"/>'
                     if has_limit else f'<limit effort="{jd["effort"]}" velocity="{jd["velocity"]}"/>')
        if urdf_type == "fixed":
            limit_xml = ""
        urdf_joints.append(
            f'  <joint name="{jn}" type="{urdf_type}">\n'
            f'    <parent link="body"/>\n    <child link="{part}"/>\n'
            f'    <origin xyz="{origin[0]} {origin[1]} {origin[2]}" rpy="0 0 0"/>\n'
            f'    <axis xyz="{axis[0]} {axis[1]} {axis[2]}"/>\n'
            f'    {limit_xml}\n'
            f'    <dynamics damping="{jd["damping"]}" friction="{jd["friction"]}"/>\n'
            f'  </joint>')
        phys["joints"][jn] = {"type": urdf_type, "axis": axis, "origin_m": origin,
                              "limit": [lo, hi] if has_limit else None,
                              "stiffness": jd["stiffness"], "damping": jd["damping"],
                              "effort": jd["effort"], "velocity": jd["velocity"]}

    # gazebo friction tags (read by several importers)
    gz = "".join(
        f'  <gazebo reference="{n}"><mu1>{d["friction_static"]}</mu1>'
        f'<mu2>{d["friction_dynamic"]}</mu2></gazebo>\n'
        for n, d in phys["links"].items())

    # deformable / soft body
    if entry.get("deformable"):
        phys["deformable"] = props.get("deformable") or {
            "type": "fem_softbody", "youngs_modulus_pa": 5e5, "poissons_ratio": 0.4,
            "damping": 0.05, "rest_offset": 0.001, "self_collision": True}

    urdf = (f'<?xml version="1.0"?>\n<robot name="{escape(slug)}">\n'
            + "\n".join(urdf_links) + "\n"
            + ("\n".join(urdf_joints) + "\n" if urdf_joints else "")
            + gz + "</robot>\n")
    (asset_dir / "asset.urdf").write_text(urdf)
    (asset_dir / "physics.json").write_text(json.dumps(phys, indent=2, ensure_ascii=False))

    result = {"slug": slug, "urdf": str(asset_dir / "asset.urdf"),
              "links": list(parts), "joints": list(phys["joints"]),
              "scale_to_meters": round(f, 5)}
    print("STAGE4_OK " + json.dumps(result))
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("slug")
    ap.add_argument("--model", default=LLM_PLANNER)
    args = ap.parse_args()
    res = build(args.slug, model=args.model)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
