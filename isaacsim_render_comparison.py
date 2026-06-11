"""Render appearance-pipeline assets in Isaac Sim.

This script is intended to be launched by Isaac Sim's Python entry point, for
example:

    OMNI_KIT_ACCEPT_EULA=YES CUDA_VISIBLE_DEVICES=0 isaacsim \
        experiments/appearance_pipeline/isaacsim_render_comparison.py --headless

It builds USD comparison stages directly from the already generated URDF,
bare OBJ meshes, and textured OBJ/MTL/PNG assets.  The left object is the
flat-material appearance URDF, and the right object uses the textured meshes.
"""

from __future__ import annotations

import argparse
import math
import re
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
PIPELINE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PIPELINE_DIR / "output"
BARE_MESH_DIR = PIPELINE_DIR / "models" / "assets" / "meshes"
TEXTURED_MESH_DIR = OUTPUT_DIR / "textured_meshes"
ISAAC_OUTPUT_DIR = OUTPUT_DIR / "isaacsim"

ASSETS = ("desk_lamp", "sofa", "coffee_table")


@dataclass(frozen=True)
class VisualInfo:
    mesh: str
    xyz: tuple[float, float, float]
    rgba: tuple[float, float, float, float]


@dataclass(frozen=True)
class LinkInfo:
    name: str
    visual: VisualInfo | None


@dataclass(frozen=True)
class JointInfo:
    name: str
    joint_type: str
    parent: str
    child: str
    xyz: tuple[float, float, float]


@dataclass(frozen=True)
class ObjMesh:
    vertices: list[tuple[float, float, float]]
    texcoords: list[tuple[float, float]]
    face_vertex_counts: list[int]
    face_vertex_indices: list[int]
    face_vertex_uvs: list[tuple[float, float]]
    material_name: str | None


def _float_tuple(text: str | None, count: int, default: float = 0.0) -> tuple[float, ...]:
    if not text:
        return tuple([default] * count)
    values = [float(item) for item in text.split()]
    if len(values) != count:
        raise ValueError(f"Expected {count} floats, got {text!r}")
    return tuple(values)


def _parse_urdf(asset_name: str) -> tuple[dict[str, LinkInfo], list[JointInfo], str]:
    urdf_path = OUTPUT_DIR / asset_name / f"{asset_name}_appearance.urdf"
    root = ET.parse(urdf_path).getroot()

    links: dict[str, LinkInfo] = {}
    for link in root.findall("link"):
        link_name = link.attrib["name"]
        visual_node = link.find("visual")
        visual = None
        if visual_node is not None:
            origin_node = visual_node.find("origin")
            geometry_node = visual_node.find("geometry")
            mesh_node = geometry_node.find("mesh") if geometry_node is not None else None
            material_node = visual_node.find("material")
            color_node = material_node.find("color") if material_node is not None else None
            if mesh_node is not None:
                visual = VisualInfo(
                    mesh=mesh_node.attrib["filename"],
                    xyz=_float_tuple(origin_node.attrib.get("xyz") if origin_node is not None else None, 3),
                    rgba=_float_tuple(
                        color_node.attrib.get("rgba") if color_node is not None else None,
                        4,
                        default=1.0,
                    ),
                )
        links[link_name] = LinkInfo(name=link_name, visual=visual)

    joints = []
    children = set()
    for joint in root.findall("joint"):
        origin_node = joint.find("origin")
        parent_node = joint.find("parent")
        child_node = joint.find("child")
        if parent_node is None or child_node is None:
            continue
        parent = parent_node.attrib["link"]
        child = child_node.attrib["link"]
        children.add(child)
        joints.append(
            JointInfo(
                name=joint.attrib["name"],
                joint_type=joint.attrib.get("type", "fixed"),
                parent=parent,
                child=child,
                xyz=_float_tuple(origin_node.attrib.get("xyz") if origin_node is not None else None, 3),
            )
        )

    roots = [name for name in links if name not in children]
    root_link = roots[0] if roots else next(iter(links))
    return links, joints, root_link


def _compute_link_translations(
    links: dict[str, LinkInfo], joints: list[JointInfo], root_link: str
) -> dict[str, tuple[float, float, float]]:
    children_by_parent: dict[str, list[JointInfo]] = {}
    for joint in joints:
        children_by_parent.setdefault(joint.parent, []).append(joint)

    translations: dict[str, tuple[float, float, float]] = {root_link: (0.0, 0.0, 0.0)}
    pending = [root_link]
    while pending:
        parent = pending.pop()
        parent_xyz = translations[parent]
        for joint in children_by_parent.get(parent, []):
            xyz = (
                parent_xyz[0] + joint.xyz[0],
                parent_xyz[1] + joint.xyz[1],
                parent_xyz[2] + joint.xyz[2],
            )
            translations[joint.child] = xyz
            pending.append(joint.child)

    for link_name in links:
        translations.setdefault(link_name, (0.0, 0.0, 0.0))
    return translations


def _parse_mtl(mtl_path: Path) -> dict[str, dict[str, str]]:
    materials: dict[str, dict[str, str]] = {}
    current: dict[str, str] | None = None
    for raw_line in mtl_path.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(maxsplit=1)
        key = parts[0]
        value = parts[1] if len(parts) > 1 else ""
        if key == "newmtl":
            current = {}
            materials[value] = current
        elif current is not None:
            current[key] = value
    return materials


def _resolve_index(raw: str, length: int) -> int:
    idx = int(raw)
    return idx - 1 if idx > 0 else length + idx


def _parse_obj(obj_path: Path) -> ObjMesh:
    vertices: list[tuple[float, float, float]] = []
    texcoords: list[tuple[float, float]] = []
    face_vertex_counts: list[int] = []
    face_vertex_indices: list[int] = []
    face_vertex_uvs: list[tuple[float, float]] = []
    material_name: str | None = None

    for raw_line in obj_path.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if parts[0] == "v":
            vertices.append((float(parts[1]), float(parts[2]), float(parts[3])))
        elif parts[0] == "vt":
            texcoords.append((float(parts[1]), float(parts[2])))
        elif parts[0] == "usemtl" and len(parts) > 1:
            material_name = parts[1]
        elif parts[0] == "f":
            face = parts[1:]
            if len(face) < 3:
                continue
            face_vertex_counts.append(len(face))
            for item in face:
                fields = item.split("/")
                face_vertex_indices.append(_resolve_index(fields[0], len(vertices)))
                if len(fields) > 1 and fields[1]:
                    face_vertex_uvs.append(texcoords[_resolve_index(fields[1], len(texcoords))])
                else:
                    face_vertex_uvs.append((0.0, 0.0))

    return ObjMesh(
        vertices=vertices,
        texcoords=texcoords,
        face_vertex_counts=face_vertex_counts,
        face_vertex_indices=face_vertex_indices,
        face_vertex_uvs=face_vertex_uvs,
        material_name=material_name,
    )


def _safe_name(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9_]+", "_", value)
    if not value or value[0].isdigit():
        value = f"_{value}"
    return value


def _add_translate(stage, path: str, xyz: tuple[float, float, float]):
    from pxr import Gf, UsdGeom

    xform = UsdGeom.Xform.Define(stage, path)
    xform.AddTranslateOp().Set(Gf.Vec3d(*xyz))
    return xform


def _make_material(
    stage,
    path: str,
    rgba: tuple[float, float, float, float],
    texture_path: Path | None,
    roughness: float = 0.65,
    metallic: float = 0.0,
):
    from pxr import Gf, Sdf, UsdShade

    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, f"{path}/PreviewSurface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
    shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(float(rgba[3]))
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
        Gf.Vec3f(float(rgba[0]), float(rgba[1]), float(rgba[2]))
    )

    if texture_path is not None:
        st_reader = UsdShade.Shader.Define(stage, f"{path}/PrimvarReader_st")
        st_reader.CreateIdAttr("UsdPrimvarReader_float2")
        st_reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")

        tex_shader = UsdShade.Shader.Define(stage, f"{path}/DiffuseTexture")
        tex_shader.CreateIdAttr("UsdUVTexture")
        tex_shader.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(texture_path))
        tex_shader.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
            st_reader.ConnectableAPI(), "result"
        )
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
            tex_shader.ConnectableAPI(), "rgb"
        )

    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material


def _add_mesh(
    stage,
    mesh_path: Path,
    prim_path: str,
    translate: tuple[float, float, float],
    rgba: tuple[float, float, float, float],
    texture_path: Path | None,
):
    from pxr import Gf, Sdf, UsdGeom, UsdShade

    obj = _parse_obj(mesh_path)
    mesh = UsdGeom.Mesh.Define(stage, prim_path)
    mesh.CreatePointsAttr([Gf.Vec3f(*vertex) for vertex in obj.vertices])
    mesh.CreateFaceVertexCountsAttr(obj.face_vertex_counts)
    mesh.CreateFaceVertexIndicesAttr(obj.face_vertex_indices)
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.AddTranslateOp().Set(Gf.Vec3d(*translate))

    if obj.face_vertex_uvs:
        primvar = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
            "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying
        )
        primvar.Set([Gf.Vec2f(u, v) for u, v in obj.face_vertex_uvs])

    mat_path = f"{prim_path}_Material"
    material = _make_material(stage, mat_path, rgba, texture_path)
    UsdShade.MaterialBindingAPI(mesh).Bind(material)


def _make_asset_pair(stage, asset_name: str, y_offset: float, pair_gap: float):
    links, joints, root_link = _parse_urdf(asset_name)
    link_xyz = _compute_link_translations(links, joints, root_link)

    _add_translate(stage, f"/World/{asset_name}", (0.0, y_offset, 0.0))
    bare_root = f"/World/{asset_name}/Bare"
    textured_root = f"/World/{asset_name}/Textured"
    _add_translate(stage, bare_root, (-pair_gap / 2.0, 0.0, 0.0))
    _add_translate(stage, textured_root, (pair_gap / 2.0, 0.0, 0.0))

    for link_name, link in links.items():
        if link.visual is None:
            continue

        base_xyz = link_xyz[link_name]
        visual_xyz = link.visual.xyz
        translate = (
            base_xyz[0] + visual_xyz[0],
            base_xyz[1] + visual_xyz[1],
            base_xyz[2] + visual_xyz[2],
        )

        bare_mesh = (OUTPUT_DIR / asset_name / link.visual.mesh).resolve()
        if not bare_mesh.exists():
            bare_mesh = (BARE_MESH_DIR / Path(link.visual.mesh).name).resolve()

        textured_mesh = (
            TEXTURED_MESH_DIR / asset_name / f"{asset_name}_{link_name}.obj"
        ).resolve()
        textured_png = (
            TEXTURED_MESH_DIR / asset_name / f"{asset_name}_{link_name}_tex.png"
        ).resolve()

        safe_link = _safe_name(link_name)
        _add_mesh(
            stage,
            bare_mesh,
            f"{bare_root}/{safe_link}",
            translate,
            link.visual.rgba,
            texture_path=None,
        )
        _add_mesh(
            stage,
            textured_mesh if textured_mesh.exists() else bare_mesh,
            f"{textured_root}/{safe_link}",
            translate,
            link.visual.rgba,
            texture_path=textured_png if textured_png.exists() else None,
        )


def _add_lighting(stage):
    from pxr import Gf, UsdLux, UsdPhysics

    UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")

    dome = UsdLux.DomeLight.Define(stage, "/World/DomeLight")
    dome.CreateIntensityAttr(450.0)
    dome.CreateColorAttr(Gf.Vec3f(0.95, 0.97, 1.0))

    key = UsdLux.DistantLight.Define(stage, "/World/KeyLight")
    key.CreateIntensityAttr(2300.0)
    key.CreateAngleAttr(0.35)
    key.AddRotateXYZOp().Set(Gf.Vec3f(-45.0, 0.0, 35.0))

    fill = UsdLux.DistantLight.Define(stage, "/World/FillLight")
    fill.CreateIntensityAttr(650.0)
    fill.CreateAngleAttr(0.6)
    fill.AddRotateXYZOp().Set(Gf.Vec3f(-20.0, 0.0, -140.0))


def _add_ground(stage):
    from pxr import Gf, Sdf, UsdGeom, UsdShade

    plane = UsdGeom.Mesh.Define(stage, "/World/Ground")
    plane.CreatePointsAttr(
        [
            Gf.Vec3f(-2.2, -2.2, -0.002),
            Gf.Vec3f(2.2, -2.2, -0.002),
            Gf.Vec3f(2.2, 2.2, -0.002),
            Gf.Vec3f(-2.2, 2.2, -0.002),
        ]
    )
    plane.CreateFaceVertexCountsAttr([4])
    plane.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    plane.CreateSubdivisionSchemeAttr("none")

    material = UsdShade.Material.Define(stage, "/World/GroundMaterial")
    shader = UsdShade.Shader.Define(stage, "/World/GroundMaterial/PreviewSurface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.42, 0.42, 0.40))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.85)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI(plane).Bind(material)


def _build_stage(stage_path: Path, asset: str | None, pair_gap: float):
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.CreateNew(str(stage_path))
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    _add_lighting(stage)
    _add_ground(stage)

    assets = (asset,) if asset else ASSETS
    spacing = 1.0
    start_y = -spacing * (len(assets) - 1) / 2.0
    for idx, asset_name in enumerate(assets):
        _make_asset_pair(stage, asset_name, start_y + idx * spacing, pair_gap)

    stage.GetRootLayer().Save()
    return stage


def _render_with_replicator(
    output_dir: Path,
    asset: str | None,
    width: int,
    height: int,
    samples: int,
):
    import carb.settings
    import omni.replicator.core as rep

    settings = carb.settings.get_settings()
    settings.set("/rtx/pathtracing/spp", samples)
    settings.set("/rtx/pathtracing/totalSpp", samples)
    settings.set("/rtx/post/dlss/execMode", 2)
    rep.orchestrator.set_capture_on_play(False)

    if asset:
        camera_position = (1.15, -1.2, 0.75)
        look_at = (0.0, 0.0, 0.22)
    else:
        camera_position = (1.9, -2.2, 1.35)
        look_at = (0.0, 0.0, 0.25)

    camera = rep.create.camera(position=camera_position, look_at=look_at, clipping_range=(0.01, 20.0))
    render_product = rep.create.render_product(camera, (width, height))
    writer = rep.WriterRegistry.get("BasicWriter")
    writer.initialize(
        output_dir=str(output_dir),
        rgb=True,
        image_output_format="png",
        frame_padding=4,
    )
    writer.attach([render_product])

    rep.orchestrator.step(rt_subframes=8, pause_timeline=False)
    rep.orchestrator.wait_until_complete()
    writer.detach()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset", choices=ASSETS, help="Render one asset instead of the full sheet.")
    parser.add_argument("--output-dir", type=Path, default=ISAAC_OUTPUT_DIR)
    parser.add_argument("--width", type=int, default=1600)
    parser.add_argument("--height", type=int, default=900)
    parser.add_argument("--samples", type=int, default=96)
    parser.add_argument("--pair-gap", type=float, default=0.75)
    parser.add_argument("--no-render", action="store_true", help="Only export the USD stage.")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()

    # Isaac Sim must be initialized before importing most omni modules.  Keep this
    # import inside main so the script can still be inspected by normal Python.
    from isaacsim import SimulationApp

    simulation_app = SimulationApp(
        {
            "headless": True,
            "renderer": "PathTracing",
            "width": args.width,
            "height": args.height,
        }
    )

    try:
        import omni.usd

        args.output_dir.mkdir(parents=True, exist_ok=True)
        stage_name = f"{args.asset}_comparison.usd" if args.asset else "all_assets_comparison.usd"
        stage_path = args.output_dir / stage_name
        _build_stage(stage_path, args.asset, args.pair_gap)
        omni.usd.get_context().open_stage(str(stage_path))

        for _ in range(24):
            simulation_app.update()

        if not args.no_render:
            render_dir = args.output_dir / (args.asset or "all_assets")
            render_dir.mkdir(parents=True, exist_ok=True)
            _render_with_replicator(render_dir, args.asset, args.width, args.height, args.samples)

        print(f"USD stage: {stage_path}")
        if not args.no_render:
            print(f"Render output: {args.output_dir / (args.asset or 'all_assets')}")
        return 0
    finally:
        simulation_app.close()


if __name__ == "__main__":
    raise SystemExit(main())
