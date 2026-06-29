"""Motion-demo driver — animate the articulated parts to verify the joints.

Run: blender -b -P demo_driver.py -- <segmented_glb> <articulation_json> <outdir> <libdir>

Loads the named parts, keyframes each movable part along its joint (prismatic =>
translate along axis between closed/open; revolute => rotate about hinge), renders
an MP4 plus three still frames (closed / mid / open). Best-effort: any failure is
reported but does not raise.
"""
import sys, os, json, math
import bpy

ARGV = sys.argv[sys.argv.index("--") + 1:]
GLB, ART, OUTDIR, LIBDIR = ARGV[0], ARGV[1], ARGV[2], ARGV[3]
sys.path.insert(0, LIBDIR)
import simready as sr  # noqa: E402

os.makedirs(OUTDIR, exist_ok=True)


def _obj(name):
    return bpy.data.objects.get(name)


def main():
    art = json.load(open(ART))
    sr.reset()
    sr.import_glb(GLB)
    arts = art.get("articulation", [])
    F0, F1, F2 = 1, 40, 80  # closed -> open -> closed
    bpy.context.scene.frame_start = F0
    bpy.context.scene.frame_end = F2
    animated = []
    for a in arts:
        o = _obj(a["part"])
        if o is None:
            continue
        axis = a.get("axis", [0, 0, 1])
        rng = a.get("range", [0, 0])
        joint = a.get("joint", "fixed")
        # mesh state is "open" (parts modeled actuated); animate open->closed->open
        if joint == "prismatic":
            ai = max(range(3), key=lambda i: abs(axis[i]))
            sign = 1.0 if axis[ai] >= 0 else -1.0
            # geometric travel = protrusion of this part past the body footprint
            bod = _obj("body")
            base = o.location[ai]
            travel = 0.0
            if bod is not None:
                mnb, mxb = sr.bbox(bod)
                mnp, mxp = sr.bbox(o)
                travel = max(mnb[ai] - mnp[ai], 0.0) if sign < 0 else max(mxp[ai] - mxb[ai], 0.0)
            if travel <= 1e-4:
                travel = 0.15 * (mxp[ai] - mnp[ai])
            # slide OUTWARD (along the opening axis) and back — clean, no body clip
            ext = base + sign * travel
            for fr, val in [(F0, base), (F1, ext), (F2, base)]:
                o.location[ai] = val
                o.keyframe_insert("location", index=ai, frame=fr)
            o.location[ai] = base
            animated.append(a["part"])
        elif joint in ("revolute", "hinge", "continuous"):
            ang = math.radians(max(abs(min(rng)), abs(max(rng))) or 60.0)
            ai = max(range(3), key=lambda i: abs(axis[i]))
            base = o.rotation_euler[ai]
            for fr, val in [(F0, base - ang), (F1, base), (F2, base - ang)]:
                o.rotation_euler[ai] = val
                o.keyframe_insert("rotation_euler", index=ai, frame=fr)
            o.rotation_euler[ai] = base
            animated.append(a["part"])
        if o.animation_data and o.animation_data.action:
            for fc in o.animation_data.action.fcurves:
                for kp in fc.keyframe_points:
                    kp.interpolation = "BEZIER"

    sr.studio()
    mn, mx = sr.bbox([o for o in bpy.data.objects if o.type == "MESH" and o.name != "ground"])
    c = (mn + mx) / 2
    md = max(mx - mn)
    sr.camera(c + sr.V((1.5, -1.7, 1.0)) * md, c, lens=50)
    sr.render_setup(samples=20, res=640)
    # still frames
    for fr, tag in [(F0, "closed"), (F1, "open"), (int((F0 + F1) / 2), "mid")]:
        bpy.context.scene.frame_set(fr)
        sr.render_still(f"{OUTDIR}/demo_{tag}.png")
    # mp4
    try:
        path = sr.render_mp4(f"{OUTDIR}/demo_", F0, F2, fps=24)
        if path and os.path.exists(path):
            os.replace(path, f"{OUTDIR}/demo.mp4")
    except Exception as e:
        print(f"DEMO_WARN mp4: {e}")
    print("DEMO_OK " + json.dumps({"animated": animated}))


if __name__ == "__main__":
    main()
