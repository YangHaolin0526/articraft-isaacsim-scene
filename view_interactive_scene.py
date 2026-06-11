"""Open assembled textured scene in Blender for interactive viewing.

Imports all 3 assets (desk_lamp, sofa, coffee_table) fully assembled with
textured PBR materials into Blender's viewport for free camera navigation.

Usage (GUI mode — opens Blender window):
    CUDA_VISIBLE_DEVICES=0 /disk5/kmwu/blender-4.1.1-linux-x64/blender \
        --python experiments/appearance_pipeline/view_interactive_scene.py

Usage (headless render — produces a snapshot PNG):
    CUDA_VISIBLE_DEVICES=2 /disk5/kmwu/blender-4.1.1-linux-x64/blender \
        --background --python experiments/appearance_pipeline/view_interactive_scene.py

Navigation (in GUI):
    Middle-mouse drag  → orbit
    Scroll wheel       → zoom
    Shift + middle     → pan
    Numpad 0           → camera view
    Z                  → shading pie menu
"""

import bpy
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

PIPELINE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PIPELINE_DIR / "output"
BARE_MESH_DIR = PIPELINE_DIR / "models" / "assets" / "meshes"
TEXTURED_MESH_DIR = OUTPUT_DIR / "textured_meshes"
RENDER_OUTPUT_DIR = OUTPUT_DIR / "isaacsim"

ASSETS = ["desk_lamp", "sofa", "coffee_table"]

# Same room layout as build_interactive_scene.py
ROOM_LAYOUT = {
    "sofa": ((0.0, 1.2, 0.14), 0.0),
    "coffee_table": ((0.0, 0.3, 0.4), 0.0),
    "desk_lamp": ((1.0, 0.8, 0.0), 0.0),
}


def clear_scene():
    """Remove all objects from the scene."""
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    for mesh in bpy.data.meshes:
        bpy.data.meshes.remove(mesh)
    for mat in bpy.data.materials:
        bpy.data.materials.remove(mat)
    for img in bpy.data.images:
        bpy.data.images.remove(img)


def setup_viewport():
    """Configure Cycles with CUDA and set viewport to Material Preview."""
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "GPU"
    scene.cycles.samples = 128
    scene.cycles.preview_samples = 32
    scene.cycles.use_denoising = True
    scene.render.resolution_x = 1920
    scene.render.resolution_y = 1080
    scene.render.image_settings.file_format = "PNG"

    # Enable CUDA devices
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "CUDA"
    prefs.get_devices()
    for device in prefs.devices:
        device.use = True

    # World background — warm neutral studio
    world = scene.world
    if world is None:
        world = bpy.data.worlds.new("World")
        scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0.12, 0.12, 0.14, 1.0)
    bg.inputs["Strength"].default_value = 0.4

    # Set viewport shading to Material Preview for all 3D viewports
    for area in bpy.context.screen.areas:
        if area.type == "VIEW_3D":
            for space in area.spaces:
                if space.type == "VIEW_3D":
                    space.shading.type = "MATERIAL"
                    space.shading.use_scene_lights = True
                    space.shading.use_scene_world = False
                    space.shading.studio_light = "studio.exr"


def parse_urdf(asset_name):
    """Parse appearance URDF and return link info with world positions."""
    urdf_path = OUTPUT_DIR / asset_name / f"{asset_name}_appearance.urdf"
    root = ET.parse(urdf_path).getroot()

    links = {}
    for link in root.findall("link"):
        link_name = link.attrib["name"]
        visual = link.find("visual")
        if visual is None:
            links[link_name] = {"mesh": None, "xyz": (0, 0, 0), "rgba": (0.5, 0.5, 0.5, 1)}
            continue
        origin = visual.find("origin")
        xyz = (
            tuple(float(v) for v in origin.attrib.get("xyz", "0 0 0").split())
            if origin is not None
            else (0, 0, 0)
        )
        mesh_node = visual.find("geometry/mesh")
        mesh_file = mesh_node.attrib["filename"] if mesh_node is not None else None
        mat_node = visual.find("material/color")
        rgba = (
            tuple(float(v) for v in mat_node.attrib["rgba"].split())
            if mat_node is not None
            else (0.5, 0.5, 0.5, 1)
        )
        links[link_name] = {"mesh": mesh_file, "xyz": xyz, "rgba": rgba}

    # Parse joints and compute kinematic positions
    joints = []
    children = set()
    for joint in root.findall("joint"):
        parent = joint.find("parent").attrib["link"]
        child = joint.find("child").attrib["link"]
        origin = joint.find("origin")
        xyz = (
            tuple(float(v) for v in origin.attrib.get("xyz", "0 0 0").split())
            if origin is not None
            else (0, 0, 0)
        )
        joints.append({"parent": parent, "child": child, "xyz": xyz})
        children.add(child)

    # Forward kinematics
    root_links = [n for n in links if n not in children]
    root_link = root_links[0] if root_links else list(links.keys())[0]
    positions = {root_link: (0, 0, 0)}

    children_map = {}
    for j in joints:
        children_map.setdefault(j["parent"], []).append(j)

    pending = [root_link]
    while pending:
        parent = pending.pop()
        px, py, pz = positions[parent]
        for j in children_map.get(parent, []):
            cx, cy, cz = j["xyz"]
            positions[j["child"]] = (px + cx, py + cy, pz + cz)
            pending.append(j["child"])

    for link_name in links:
        positions.setdefault(link_name, (0, 0, 0))

    return links, positions


def create_textured_material(name, texture_path, rgba):
    """Create a Principled BSDF material with an image texture."""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links

    bsdf = nodes["Principled BSDF"]
    bsdf.inputs["Roughness"].default_value = 0.5
    bsdf.inputs["Metallic"].default_value = 0.05

    if texture_path and texture_path.exists():
        tex_node = nodes.new("ShaderNodeTexImage")
        tex_node.image = bpy.data.images.load(str(texture_path))
        links.new(tex_node.outputs["Color"], bsdf.inputs["Base Color"])
    else:
        bsdf.inputs["Base Color"].default_value = (rgba[0], rgba[1], rgba[2], 1.0)

    return mat


def import_assembled_asset(asset_name, world_position, rotation_z=0.0):
    """Import all textured parts of an asset, assembled at world_position."""
    links, positions = parse_urdf(asset_name)

    # Create parent empty for the asset
    bpy.ops.object.empty_add(type="PLAIN_AXES", location=world_position)
    parent_empty = bpy.context.object
    parent_empty.name = asset_name
    parent_empty.rotation_euler = (0, 0, math.radians(rotation_z))
    parent_empty.empty_display_size = 0.05

    imported_objects = []

    for link_name, info in links.items():
        if info["mesh"] is None:
            continue

        # Compute local position within the asset
        base_pos = positions[link_name]
        visual_xyz = info["xyz"]
        local_pos = (
            base_pos[0] + visual_xyz[0],
            base_pos[1] + visual_xyz[1],
            base_pos[2] + visual_xyz[2],
        )

        # Resolve textured mesh
        tex_mesh = TEXTURED_MESH_DIR / asset_name / f"{asset_name}_{link_name}.obj"
        tex_png = TEXTURED_MESH_DIR / asset_name / f"{asset_name}_{link_name}_tex.png"

        if not tex_mesh.exists():
            # Fall back to bare mesh
            mesh_filename = Path(info["mesh"]).name
            tex_mesh = BARE_MESH_DIR / mesh_filename
            tex_png = None

        if not tex_mesh.exists():
            print(f"  [WARN] Missing mesh for {asset_name}/{link_name}")
            continue

        # Import OBJ
        bpy.ops.wm.obj_import(
            filepath=str(tex_mesh),
            forward_axis="NEGATIVE_Y",
            up_axis="Z",
        )
        obj = bpy.context.selected_objects[0]
        obj.name = f"{asset_name}_{link_name}"
        obj.location = local_pos

        # Create and assign textured material
        mat = create_textured_material(
            f"mat_{asset_name}_{link_name}", tex_png, info["rgba"]
        )
        obj.data.materials.clear()
        obj.data.materials.append(mat)

        # Parent to asset empty (keep transform)
        obj.parent = parent_empty
        obj.matrix_parent_inverse = parent_empty.matrix_world.inverted()

        imported_objects.append(obj)

    print(f"  Assembled: {asset_name} ({len(imported_objects)} parts)")
    return parent_empty


def add_ground_plane():
    """Add a room-sized ground plane."""
    bpy.ops.mesh.primitive_plane_add(size=6, location=(0, 0, -0.002))
    plane = bpy.context.object
    plane.name = "Ground"
    mat = bpy.data.materials.new(name="GroundMat")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.35, 0.33, 0.30, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.9
    plane.data.materials.append(mat)


def add_studio_lighting():
    """3-point lighting for the room scene."""
    # Key light — warm, high
    bpy.ops.object.light_add(type="AREA", location=(2.5, -1.5, 3.0))
    key = bpy.context.object
    key.name = "KeyLight"
    key.data.energy = 250
    key.data.size = 2.0
    key.data.color = (1.0, 0.95, 0.9)
    key.rotation_euler = (math.radians(55), 0, math.radians(30))

    # Fill light — cool, soft
    bpy.ops.object.light_add(type="AREA", location=(-2.0, 1.0, 2.5))
    fill = bpy.context.object
    fill.name = "FillLight"
    fill.data.energy = 100
    fill.data.size = 3.0
    fill.data.color = (0.9, 0.93, 1.0)
    fill.rotation_euler = (math.radians(40), 0, math.radians(-140))

    # Rim/accent light
    bpy.ops.object.light_add(type="AREA", location=(0, 3.0, 2.0))
    rim = bpy.context.object
    rim.name = "RimLight"
    rim.data.energy = 150
    rim.data.size = 1.5
    rim.rotation_euler = (math.radians(65), 0, math.radians(180))


def add_camera():
    """Add overview camera matching the USD scene."""
    import mathutils

    location = (2.2, -1.8, 1.4)
    target = (0.0, 0.5, 0.3)

    bpy.ops.object.camera_add(location=location)
    cam = bpy.context.object
    cam.name = "RoomCamera"
    cam.data.lens = 35
    cam.data.clip_start = 0.01
    cam.data.clip_end = 100
    bpy.context.scene.camera = cam

    # Point camera at target
    direction = mathutils.Vector(
        (target[0] - location[0], target[1] - location[1], target[2] - location[2])
    )
    rot_quat = direction.to_track_quat("-Z", "Y")
    cam.rotation_euler = rot_quat.to_euler()


def main():
    print("\n" + "=" * 60)
    print("  Building interactive scene in Blender")
    print("=" * 60)

    clear_scene()
    setup_viewport()
    add_ground_plane()
    add_studio_lighting()

    # Place assembled assets
    for asset_name, (position, rotation) in ROOM_LAYOUT.items():
        import_assembled_asset(asset_name, position, rotation)

    add_camera()

    # If running in background mode, render a snapshot
    if bpy.app.background:
        RENDER_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        output_path = RENDER_OUTPUT_DIR / "interactive_scene_snapshot.png"
        bpy.context.scene.render.filepath = str(output_path)
        bpy.ops.render.render(write_still=True)
        print(f"\n  Snapshot saved: {output_path}")
    else:
        # In GUI mode, frame all objects in viewport
        for area in bpy.context.screen.areas:
            if area.type == "VIEW_3D":
                with bpy.context.temp_override(area=area):
                    bpy.ops.view3d.view_all()
                break

    print("\n" + "=" * 60)
    print("  Scene ready! Use middle-mouse to orbit, scroll to zoom.")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
