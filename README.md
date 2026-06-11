# Articraft Isaac Sim Scene

An interactive USD scene containing three procedurally textured articulated assets
assembled in a room layout, ready to open in NVIDIA Isaac Sim or view in Blender.

![Scene snapshot](output/isaacsim/interactive_scene_snapshot.png)

## Assets

| Asset | Parts | Textures |
|---|---|---|
| Desk lamp | 6 links | base, lower arm, hinge bracket, upper arm, shade, bulb |
| Sofa | 8 links | seat cushion, back cushion, left/right arms, 4 legs |
| Coffee table | 8 links | tabletop, front/back trim, lower shelf, 4 legs |

## Repository layout

```
.
├── build_interactive_scene.py      # Rebuild the USD stage from URDFs + textured meshes
├── view_interactive_scene.py       # Open the scene in Blender (GUI or headless render)
├── open_in_isaacsim.sh             # Launch Isaac Sim (GUI or headless)
├── isaacsim_render_comparison.py   # Shared USD / URDF helpers used by the build script
└── output/
    ├── isaacsim/
    │   ├── interactive_scene.usd           # Pre-built USD stage (portable relative paths)
    │   └── interactive_scene_snapshot.png  # Cycles-rendered preview
    └── textured_meshes/
        ├── desk_lamp/   *_tex.png
        ├── sofa/        *_tex.png
        └── coffee_table/ *_tex.png
```

## Opening the scene

### Option A — Isaac Sim (requires driver ≥ 550.90.07)

```bash
./open_in_isaacsim.sh              # GUI mode
./open_in_isaacsim.sh --headless   # Headless mode
./open_in_isaacsim.sh --gpu 2      # Use specific GPU
```

Requires a `conda` environment named `isaacsim_render` with Isaac Sim 6.x installed.

### Option B — Blender (works with driver ≥ 535, tested with Blender 4.1)

```bash
# GUI — interactive viewport
CUDA_VISIBLE_DEVICES=0 /path/to/blender --python view_interactive_scene.py

# Headless — renders output/isaacsim/interactive_scene_snapshot.png
CUDA_VISIBLE_DEVICES=0 /path/to/blender --background --python view_interactive_scene.py
```

## Rebuilding the USD stage

If you want to regenerate `interactive_scene.usd` from scratch (e.g. after modifying
textures or mesh geometry):

```bash
conda run -n isaacsim_render python build_interactive_scene.py
```

The script reads appearance URDFs and textured OBJ/PNG meshes relative to its own
directory, so it works from any clone location as long as the `output/` tree is present.

## Texture paths

All texture references inside `interactive_scene.usd` use portable relative paths
(`../textured_meshes/<asset>/<asset>_<link>_tex.png`) so the stage resolves correctly
from any directory, provided the repo layout above is preserved.
