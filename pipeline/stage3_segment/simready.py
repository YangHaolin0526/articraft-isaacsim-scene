"""
simready.py — reusable Blender helpers for cutting GLB assets into sim-ready
articulated parts (headless / Cycles-CPU).

Run inside Blender:  ./bcli run driver.py -- <args>
In the driver:       import sys; sys.path.insert(0, "<skill>/lib"); import simready as sr

All geometry queries/predicates use WORLD coordinates. No GPU on the host, so
rendering is forced to Cycles CPU (EEVEE Next needs a GL context and fails headless).
"""
import bpy, bmesh, math, json, os, collections, mathutils

V = mathutils.Vector

# ----------------------------------------------------------------------------- scene
def reset():
    """Empty factory scene (no cube/camera/light)."""
    bpy.ops.wm.read_factory_settings(use_empty=True)

def import_glb(path):
    """Import a .glb; return list of imported mesh objects."""
    bpy.ops.import_scene.gltf(filepath=path)
    return [o for o in bpy.data.objects if o.type == 'MESH']

def open_blend(path):
    bpy.ops.wm.open_mainfile(filepath=path)

def save_blend(path):
    bpy.ops.object.select_all(action='DESELECT')
    bpy.ops.wm.save_as_mainfile(filepath=path)

# ----------------------------------------------------------------------------- geometry
def world_verts(obj):
    M = obj.matrix_world
    return [M @ v.co for v in obj.data.vertices]

def bbox(objs):
    """World-space (min, max) Vectors over one object or a list."""
    if not isinstance(objs, (list, tuple)):
        objs = [objs]
    mn = V((1e9,) * 3); mx = V((-1e9,) * 3)
    for o in objs:
        for c in o.bound_box:
            w = o.matrix_world @ V(c)
            mn = V((min(mn.x, w.x), min(mn.y, w.y), min(mn.z, w.z)))
            mx = V((max(mx.x, w.x), max(mx.y, w.y), max(mx.z, w.z)))
    return mn, mx

def bbox_list(objs):
    mn, mx = bbox(objs)
    return [round(c, 4) for c in (*mn, *mx)]

def hist(verts, axis, step=0.1, region=None):
    """Histogram of vertex counts along an axis ('x'/'y'/'z').
    region: optional (lo, hi, lo, hi, lo, hi) world AABB filter."""
    i = {'x': 0, 'y': 1, 'z': 2}[axis]
    if region:
        x0, y0, z0, x1, y1, z1 = region
        verts = [v for v in verts if x0 <= v.x <= x1 and y0 <= v.y <= y1 and z0 <= v.z <= z1]
    h = collections.Counter(round(round(v[i] / step) * step, 4) for v in verts)
    return {str(k): h[k] for k in sorted(h)}

def loose_part_count(obj):
    """How many topologically-disconnected islands? (sanity check before
    trusting separate-by-loose; high-poly scans shatter into thousands).
    Union-find over edges — fast even at ~500k edges."""
    me = obj.data
    n = len(me.vertices)
    parent = list(range(n))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for e in me.edges:
        a, b = e.vertices
        ra, rb = find(a), find(b)
        if ra != rb: parent[ra] = rb
    return len({find(i) for i in range(n)})

# ----------------------------------------------------------------------------- segmentation
def separate_by_predicate(obj, pred, new_name):
    """Move every face whose WORLD centroid satisfies pred(co)->bool into a new
    object named new_name. Returns the new (separated) object; `obj` keeps the rest."""
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    M = obj.matrix_world.copy()
    before = set(bpy.data.objects)
    bpy.ops.object.mode_set(mode='EDIT')
    bm = bmesh.from_edit_mesh(obj.data); bm.faces.ensure_lookup_table()
    for f in bm.faces:
        f.select = bool(pred(M @ f.calc_center_median()))
    bmesh.update_edit_mesh(obj.data)
    n = sum(1 for f in bm.faces if f.select)
    if n == 0:
        bpy.ops.object.mode_set(mode='OBJECT')
        raise ValueError("predicate selected 0 faces")
    bpy.ops.mesh.separate(type='SELECTED')
    bpy.ops.object.mode_set(mode='OBJECT')
    new = [o for o in bpy.data.objects if o not in before]
    part = new[0]; part.name = new_name
    return part

def origin_to_geometry(obj):
    bpy.ops.object.select_all(action='DESELECT')
    bpy.context.view_layer.objects.active = obj; obj.select_set(True)
    bpy.ops.object.origin_set(type='ORIGIN_GEOMETRY')
    obj.select_set(False)

# ----------------------------------------------------------------------------- materials
def set_color(obj, rgba, rough=0.55):
    m = bpy.data.materials.new(obj.name + "_mat"); m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = rgba
    b.inputs["Roughness"].default_value = rough
    obj.data.materials.clear(); obj.data.materials.append(m)

# distinct debug palette
PALETTE = [(0.85,0.21,0.16,1),(0.20,0.45,0.85,1),(0.25,0.70,0.30,1),
           (0.95,0.75,0.15,1),(0.65,0.30,0.75,1),(0.20,0.75,0.75,1)]

def color_parts(parts, base=(0.82,0.68,0.45,1)):
    """First part = base (e.g. body), the rest get palette colors."""
    for i, p in enumerate(parts):
        set_color(p, base if i == 0 else PALETTE[(i-1) % len(PALETTE)])

# ----------------------------------------------------------------------------- studio
def studio(ground=True, ground_z=None, bg=(0.7,0.72,0.75), bg_strength=0.9,
           key=4.0, fill=1.2):
    """World + key/fill sun lamps + optional ground plane. ground_z auto if None."""
    w = bpy.data.worlds.new("W"); bpy.context.scene.world = w; w.use_nodes = True
    n = w.node_tree.nodes["Background"]
    n.inputs[0].default_value = (*bg, 1); n.inputs[1].default_value = bg_strength
    kd = bpy.data.lights.new("Key", 'SUN'); kd.energy = key
    k = bpy.data.objects.new("Key", kd); bpy.context.collection.objects.link(k)
    k.rotation_euler = (math.radians(48), math.radians(12), math.radians(40))
    fd = bpy.data.lights.new("Fill", 'SUN'); fd.energy = fill
    fo = bpy.data.objects.new("Fill", fd); bpy.context.collection.objects.link(fo)
    fo.rotation_euler = (math.radians(60), 0, math.radians(-120))
    if ground:
        if ground_z is None:
            mn, _ = bbox([o for o in bpy.data.objects if o.type == 'MESH'])
            ground_z = mn.z - 0.001
        g = bpy.data.meshes.new("g"); pl = bpy.data.objects.new("ground", g)
        bpy.context.collection.objects.link(pl)
        bm = bmesh.new(); bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=12)
        bm.to_mesh(g); bm.free(); pl.location.z = ground_z
        set_color(pl, (0.55, 0.55, 0.57, 1), rough=0.9)

def camera(loc, target=(0, 0, 0), lens=55, ortho=None):
    cd = bpy.data.cameras.new("C"); cam = bpy.data.objects.new("C", cd)
    bpy.context.collection.objects.link(cam); bpy.context.scene.camera = cam
    if ortho:
        cd.type = 'ORTHO'; cd.ortho_scale = ortho
    else:
        cd.type = 'PERSP'; cd.lens = lens
    loc = V(loc); t = V(target)
    cam.location = loc
    cam.rotation_euler = (t - loc).to_track_quat('-Z', 'Y').to_euler()
    return cam

def render_setup(samples=24, res=720, denoise=True, filmic=True):
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'; sc.cycles.device = 'CPU'; sc.cycles.samples = samples
    if denoise:
        sc.cycles.use_denoising = True; sc.cycles.denoiser = 'OPENIMAGEDENOISE'
    sc.render.resolution_x = res; sc.render.resolution_y = res
    if filmic:
        sc.view_settings.view_transform = 'Filmic'

def render_still(path):
    bpy.context.scene.render.image_settings.file_format = 'PNG'
    bpy.context.scene.render.filepath = path
    bpy.ops.render.render(write_still=True)
    return path

def render_orientation(outdir, prefix, target=None, maxdim=None, samples=16):
    """4 canonical views (persp/front/side/top) — for understanding a new asset
    or visually verifying a segmentation."""
    meshes = [o for o in bpy.data.objects if o.type == 'MESH' and o.name != 'ground']
    mn, mx = bbox(meshes)
    c = (mn + mx) / 2 if target is None else V(target)
    md = max(mx - mn) if maxdim is None else maxdim
    render_setup(samples=samples, res=720)
    views = {"persp": (c + V((1.4,-1.6,1.0)) * md, None),
             "front": (c + V((0,-1,0.05)) * md * 2, md * 1.1),
             "side":  (c + V((1,0,0.05)) * md * 2, md * 1.1),
             "top":   (c + V((0,-0.001,1)) * md * 2, md * 1.1)}
    for name, (loc, ortho) in views.items():
        for o in list(bpy.data.objects):
            if o.type == 'CAMERA':
                bpy.data.objects.remove(o, do_unlink=True)
        camera(loc, c, lens=55, ortho=ortho)
        render_still(f"{outdir}/{prefix}_{name}.png")

# ----------------------------------------------------------------------------- export
def export_glb(objs, path):
    bpy.ops.object.select_all(action='DESELECT')
    for o in objs: o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.export_scene.gltf(filepath=path, use_selection=True, export_format='GLB')
    bpy.ops.object.select_all(action='DESELECT')

def write_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)

# ----------------------------------------------------------------------------- animation
def keyframe_loc(obj, axis_index, keys):
    """keys = [(frame, value), ...] for obj.location[axis_index], bezier eased."""
    for frame, val in keys:
        obj.location[axis_index] = val
        obj.keyframe_insert("location", index=axis_index, frame=frame)
    for fc in obj.animation_data.action.fcurves:
        for kp in fc.keyframe_points:
            kp.interpolation = 'BEZIER'

def render_mp4(outpath_base, start, end, fps=30, crf='HIGH'):
    """Render current scene animation to H.264 MP4. Returns the produced file path."""
    sc = bpy.context.scene
    sc.frame_start = start; sc.frame_end = end; sc.render.fps = fps
    sc.render.image_settings.file_format = 'FFMPEG'
    sc.render.ffmpeg.format = 'MPEG4'; sc.render.ffmpeg.codec = 'H264'
    sc.render.ffmpeg.constant_rate_factor = crf; sc.render.ffmpeg.ffmpeg_preset = 'GOOD'
    sc.render.filepath = outpath_base          # Blender appends NNNN-NNNN.mp4
    bpy.ops.render.render(animation=True)
    d = os.path.dirname(outpath_base); base = os.path.basename(outpath_base)
    cand = [f for f in os.listdir(d) if f.startswith(base) and f.endswith(".mp4")]
    return os.path.join(d, sorted(cand)[-1]) if cand else None
