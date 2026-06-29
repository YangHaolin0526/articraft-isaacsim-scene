"""Blender-side segmentation driver (headless, Cycles-CPU).

Run:  blender -b -P seg_driver.py -- <action> <glb> <outdir> <libdir> [plan.json]

Actions
-------
inspect : import + normalize the mesh, render 4 orientation views, and dump a
          geometry-evidence JSON (bbox, vert/face counts, loose-part count,
          per-axis vertex histograms). This is what the vision-LLM looks at.
segment : import + normalize, then apply an LLM-authored plan.json that gives a
          world-coordinate predicate per movable part. Separate each part from the
          body, render a color-coded seg-check, and export segmented + per-part GLBs
          and a measured articulation.json.

Coordinates are the NORMALIZED mesh's own world coords: Blender's glTF import puts
the asset Z-up; we then recenter XY, drop min-Z to 0, and uniformly scale so the
largest dimension is ~1.0. Predicates and joint axes are written in these coords.
"""
import sys, os, json, math
import bpy

ARGV = sys.argv[sys.argv.index("--") + 1:]
ACTION, GLB, OUTDIR = ARGV[0], ARGV[1], ARGV[2]
LIBDIR = ARGV[3]
PLAN = ARGV[4] if len(ARGV) > 4 else None
sys.path.insert(0, LIBDIR)
import simready as sr  # noqa: E402

os.makedirs(OUTDIR, exist_ok=True)
SAFE_BUILTINS = {"abs": abs, "min": min, "max": max, "round": round, "len": len}


def _all_meshes():
    return [o for o in bpy.data.objects if o.type == "MESH" and o.name != "ground"]


def normalize(target=1.0):
    """Join all imported meshes into one body, recenter, drop to floor, unit-scale.
    Bakes the transform so face-centroid world coords == normalized coords."""
    meshes = _all_meshes()
    bpy.ops.object.select_all(action="DESELECT")
    for o in meshes:
        o.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    if len(meshes) > 1:
        bpy.ops.object.join()
    body = bpy.context.view_layer.objects.active
    body.name = "body"
    # current world bbox
    mn, mx = sr.bbox(body)
    ext = mx - mn
    scale = target / max(ext.x, ext.y, ext.z)
    # move so XY centered, min-Z at 0, then scale about origin
    cx = (mn.x + mx.x) / 2.0
    cy = (mn.y + mx.y) / 2.0
    body.location.x -= cx
    body.location.y -= cy
    body.location.z -= mn.z
    bpy.ops.object.select_all(action="DESELECT")
    body.select_set(True)
    bpy.context.view_layer.objects.active = body
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=False)
    body.scale = (scale, scale, scale)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    # after scaling, re-drop to floor / recenter (scale was about origin which is now base)
    mn, mx = sr.bbox(body)
    body.location.x -= (mn.x + mx.x) / 2.0
    body.location.y -= (mn.y + mx.y) / 2.0
    body.location.z -= mn.z
    bpy.ops.object.transform_apply(location=True, rotation=False, scale=False)
    return body


def geom_stats(body):
    mn, mx = sr.bbox(body)
    verts = sr.world_verts(body)
    step = round(max(mx.x - mn.x, mx.y - mn.y, mx.z - mn.z) / 20.0, 4) or 0.05
    return {
        "bbox_min": [round(c, 4) for c in mn],
        "bbox_max": [round(c, 4) for c in mx],
        "extent": [round(mx[i] - mn[i], 4) for i in range(3)],
        "n_vertices": len(body.data.vertices),
        "n_faces": len(body.data.polygons),
        "loose_parts": sr.loose_part_count(body),
        "hist_step": step,
        "hist_x": sr.hist(verts, "x", step=step),
        "hist_y": sr.hist(verts, "y", step=step),
        "hist_z": sr.hist(verts, "z", step=step),
    }


def do_inspect():
    sr.reset()
    sr.import_glb(GLB)
    body = normalize()
    stats = geom_stats(body)
    sr.export_glb([body], f"{OUTDIR}/normalized.glb")
    sr.studio()
    sr.render_orientation(OUTDIR, "raw")
    with open(f"{OUTDIR}/geom_stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    print("INSPECT_OK " + json.dumps({"stats": f"{OUTDIR}/geom_stats.json"}))


def _make_pred(expr):
    code = compile(expr, "<pred>", "eval")

    def pred(c):
        # bind several aliases so the LLM can call the centroid c / center / p,
        # and access via .x/.y/.z or [0]/[1]/[2] (mathutils.Vector supports both).
        env = {"c": c, "center": c, "p": c, "v": c,
               "x": c.x, "y": c.y, "z": c.z, "math": math}
        return bool(eval(code, {"__builtins__": SAFE_BUILTINS}, env))

    return pred


def do_segment():
    plan = json.load(open(PLAN))
    sr.reset()
    sr.import_glb(GLB)
    body = normalize()
    parts = [body]
    measured = []
    warnings = []
    art_list = []  # joint spec per successfully-separated movable part
    for spec in plan.get("parts", []):
        if spec.get("role") != "movable":
            continue
        try:
            pred = _make_pred(spec["predicate"])
            part = sr.separate_by_predicate(body, pred, spec["name"])
        except Exception as e:  # bad expr, 0 faces, etc. -> report, keep going
            msg = f"part {spec['name']!r}: {type(e).__name__}: {e}"
            print(f"SEG_WARN {msg}")
            warnings.append(msg)
            continue
        sr.origin_to_geometry(part)
        parts.append(part)
        art_list.append({
            "part": spec["name"],
            "joint": spec.get("joint", "fixed"),
            "axis": spec.get("axis", [0, 0, 1]),
            "range": spec.get("range", [0, 0]),
            "range_units": spec.get("range_units"),
            "hinge_origin": spec.get("hinge_origin"),
            "state_in_mesh": spec.get("state_in_mesh"),
            "motion": spec.get("motion"),
        })
    sr.origin_to_geometry(body)
    # measure each part bbox in normalized coords
    for p in parts:
        mn, mx = sr.bbox(p)
        measured.append({
            "name": p.name,
            "bbox_min": [round(c, 4) for c in mn],
            "bbox_max": [round(c, 4) for c in mx],
            "n_faces": len(p.data.polygons),
        })
    # export BEFORE recoloring (keep original Hunyuan texture). GLB is self-contained
    # (embeds the texture); stage4 converts these to textured OBJ via trimesh for URDF.
    sr.export_glb(parts, f"{OUTDIR}/segmented.glb")
    for p in parts:
        sr.export_glb([p], f"{OUTDIR}/part_{p.name}.glb")
    articulation = {
        "up_axis": plan.get("up_axis", "z"),
        "front_axis": plan.get("front_axis", "-y"),
        "parts": measured,
        "articulation": art_list,
    }
    with open(f"{OUTDIR}/articulation.json", "w") as f:
        json.dump(articulation, f, indent=2)
    # color-coded seg-check render
    sr.color_parts(parts)
    sr.studio()
    sr.render_orientation(OUTDIR, "seg")
    print("SEGMENT_OK " + json.dumps(
        {"parts": [p.name for p in parts], "measured": measured, "warnings": warnings}))


if __name__ == "__main__":
    if ACTION == "inspect":
        do_inspect()
    elif ACTION == "segment":
        do_segment()
    else:
        raise SystemExit(f"unknown action {ACTION}")
