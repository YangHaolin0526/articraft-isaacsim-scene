"""Build an interactive USD scene with assembled textured assets.

Generates a single USD stage containing all 3 assets (desk_lamp, sofa,
coffee_table) fully assembled with textured PBR materials, placed in a
natural room layout.

Usage:
    conda run -n isaacsim_render python \
        experiments/appearance_pipeline/build_interactive_scene.py

Output: output/isaacsim/interactive_scene.usd
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

# Ensure the pipeline directory is importable
sys.path.insert(0, str(Path(__file__).resolve().parent))

from isaacsim_render_comparison import (
    ASSETS,
    BARE_MESH_DIR,
    ISAAC_OUTPUT_DIR,
    OUTPUT_DIR,
    TEXTURED_MESH_DIR,
    _add_ground,
    _add_lighting,
    _add_mesh,
    _compute_link_translations,
    _parse_urdf,
    _safe_name,
)

# Room layout: asset → (x, y, z) world position
# Z offsets compensate for mesh bounding boxes extending below Z=0
ROOM_LAYOUT: dict[str, tuple[float, float, float]] = {
    "sofa": (0.0, 1.2, 0.14),
    "coffee_table": (0.0, 0.3, 0.4),
    "desk_lamp": (1.0, 0.8, 0.0),
}


def _build_assembled_asset(
    stage, asset_name: str, world_position: tuple[float, float, float]
):
    """Build a single fully-assembled textured asset at a world position.

    Creates Xform /World/<asset_name> containing mesh prims for each link,
    all using textured materials with procedural texture PNGs.
    """
    from pxr import Gf, UsdGeom

    links, joints, root_link = _parse_urdf(asset_name)
    link_xyz = _compute_link_translations(links, joints, root_link)

    # Parent Xform for the whole asset
    asset_path = f"/World/{_safe_name(asset_name)}"
    xform = UsdGeom.Xform.Define(stage, asset_path)
    xform.AddTranslateOp().Set(Gf.Vec3d(*world_position))

    for link_name, link in links.items():
        if link.visual is None:
            continue

        # Compute local position within the asset
        base_xyz = link_xyz[link_name]
        visual_xyz = link.visual.xyz
        local_translate = (
            base_xyz[0] + visual_xyz[0],
            base_xyz[1] + visual_xyz[1],
            base_xyz[2] + visual_xyz[2],
        )

        # Resolve textured mesh and texture paths
        textured_mesh = (
            TEXTURED_MESH_DIR / asset_name / f"{asset_name}_{link_name}.obj"
        ).resolve()
        textured_png = (
            TEXTURED_MESH_DIR / asset_name / f"{asset_name}_{link_name}_tex.png"
        ).resolve()

        # Fall back to bare mesh if textured doesn't exist
        if not textured_mesh.exists():
            bare_name = Path(link.visual.mesh).name
            textured_mesh = (BARE_MESH_DIR / bare_name).resolve()
            textured_png = None  # no texture available

        safe_link = _safe_name(link_name)
        prim_path = f"{asset_path}/{safe_link}"

        _add_mesh(
            stage,
            textured_mesh,
            prim_path,
            local_translate,
            link.visual.rgba,
            texture_path=textured_png if textured_png and textured_png.exists() else None,
        )


def _add_room_ground(stage):
    """Add a larger ground plane suitable for a room scene."""
    from pxr import Gf, Sdf, UsdGeom, UsdShade

    plane = UsdGeom.Mesh.Define(stage, "/World/Ground")
    plane.CreatePointsAttr(
        [
            Gf.Vec3f(-3.0, -3.0, -0.002),
            Gf.Vec3f(3.0, -3.0, -0.002),
            Gf.Vec3f(3.0, 3.0, -0.002),
            Gf.Vec3f(-3.0, 3.0, -0.002),
        ]
    )
    plane.CreateFaceVertexCountsAttr([4])
    plane.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    plane.CreateSubdivisionSchemeAttr("none")

    material = UsdShade.Material.Define(stage, "/World/GroundMaterial")
    shader = UsdShade.Shader.Define(stage, "/World/GroundMaterial/PreviewSurface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
        Gf.Vec3f(0.38, 0.36, 0.33)
    )
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.9)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI(plane).Bind(material)


def _add_camera(stage):
    """Add a default overview camera for the room scene."""
    from pxr import Gf, UsdGeom

    cam = UsdGeom.Camera.Define(stage, "/World/RoomCamera")
    cam.CreateFocalLengthAttr(35.0)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 100.0))

    # Position and orient camera
    xform = UsdGeom.Xformable(cam)
    xform.AddTranslateOp().Set(Gf.Vec3d(2.2, -1.8, 1.4))

    # Look-at via rotation: camera faces -Z, we want to look at (0, 0.5, 0.3)
    # Compute rotation angles
    target = Gf.Vec3d(0.0, 0.5, 0.3)
    eye = Gf.Vec3d(2.2, -1.8, 1.4)
    forward = (target - eye).GetNormalized()

    # Yaw (rotation around Z) and Pitch (rotation around X)
    yaw = math.degrees(math.atan2(-forward[0], -forward[1]))
    pitch = math.degrees(math.asin(forward[2]))

    xform.AddRotateXYZOp().Set(Gf.Vec3f(90.0 - pitch, 0.0, yaw))


def build_interactive_scene() -> Path:
    """Main entry: build USD stage with all assets assembled in a room."""
    from pxr import Usd, UsdGeom, UsdPhysics

    ISAAC_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stage_path = ISAAC_OUTPUT_DIR / "interactive_scene.usd"

    stage = Usd.Stage.CreateNew(str(stage_path))
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    # Physics scene for sim-readiness
    UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")

    # Environment
    _add_room_ground(stage)
    _add_lighting(stage)
    _add_camera(stage)

    # Place assembled assets
    for asset_name in ASSETS:
        position = ROOM_LAYOUT[asset_name]
        _build_assembled_asset(stage, asset_name, position)
        print(f"  Assembled: {asset_name} at {position}")

    stage.GetRootLayer().Save()
    print(f"\nUSD stage saved: {stage_path}")
    return stage_path


if __name__ == "__main__":
    build_interactive_scene()
