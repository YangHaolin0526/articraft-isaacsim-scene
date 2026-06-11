# Articraft Isaac Sim Scene

Interactive USD scenes containing three procedurally textured articulated assets
assembled in a room layout or side-by-side comparison, ready to open in NVIDIA
Isaac Sim or Blender.

![All-assets comparison (base left, textured right)](output/isaacsim/all_assets_comparison_cycles.png)

## Assets

| Asset | Parts | Textures |
|---|---|---|
| Desk lamp | 6 links | base, lower arm, hinge bracket, upper arm, shade, bulb |
| Sofa | 8 links | seat cushion, back cushion, left/right arms, 4 legs |
| Coffee table | 8 links | tabletop, front/back trim, lower shelf, 4 legs |

## Repository layout

```
.
├── build_interactive_scene.py       # Rebuild interactive_scene.usd from scratch
├── view_interactive_scene.py        # Open the scene in Blender (GUI or headless)
├── open_in_isaacsim.sh              # Launch interactive_scene.usd in Isaac Sim
├── isaacsim_render_comparison.py    # Shared USD/URDF helpers; builds comparison stages
└── output/
    ├── isaacsim/
    │   ├── interactive_scene.usd              # All 3 assets fully textured, room layout
    │   ├── interactive_scene_snapshot.png
    │   ├── all_assets_comparison.usd          ← OPEN THIS for base vs textured comparison
    │   ├── all_assets_comparison_cycles.png   # Path-traced reference render
    │   ├── desk_lamp_comparison.usd
    │   ├── desk_lamp_comparison_cycles.png
    │   ├── sofa_comparison.usd
    │   ├── sofa_comparison_cycles.png
    │   ├── coffee_table_comparison.usd
    │   └── coffee_table_comparison_cycles.png
    └── textured_meshes/
        ├── desk_lamp/     *_tex.png  (6 textures)
        ├── sofa/          *_tex.png  (8 textures)
        └── coffee_table/  *_tex.png  (8 textures)
```

## Which USD to open

| Goal | File |
|---|---|
| Base vs textured comparison — all 3 assets | `output/isaacsim/all_assets_comparison.usd` |
| Per-asset comparison | `output/isaacsim/<asset>_comparison.usd` |
| Fully textured room scene | `output/isaacsim/interactive_scene.usd` |

The comparison USDs place the **bare/flat-material** version on the left and the
**UV-textured PBR** version on the right at the same scale, position, and physics
hierarchy.

## Opening in Isaac Sim

```bash
# GUI — recommended for comparison viewing
./open_in_isaacsim.sh

# To open a specific USD, edit USD_FILE in open_in_isaacsim.sh, or use:
conda run -n isaacsim_render python -c "
from isaacsim import SimulationApp
app = SimulationApp({'headless': False, 'renderer': 'PathTracing'})
import omni.usd
omni.usd.get_context().open_stage('output/isaacsim/all_assets_comparison.usd')
while app.is_running(): app.update()
app.close()
"
```

Requires:
- NVIDIA driver ≥ 550.90.07 (RTX/PathTracing)
- `conda` environment `isaacsim_render` with Isaac Sim 6.x

**Fallback (driver ≥ 535, Blender 4.1):**

```bash
CUDA_VISIBLE_DEVICES=0 /path/to/blender --python view_interactive_scene.py
```

## Texture paths

All `.usd` files in `output/isaacsim/` use **portable relative paths** for textures:
`../textured_meshes/<asset>/<asset>_<part>_tex.png`

These resolve correctly from any clone location as long as the `output/` directory
structure is preserved.

## Rebuilding from source

```bash
# Rebuild interactive_scene.usd
conda run -n isaacsim_render python build_interactive_scene.py

# Rebuild comparison stages (requires appearance URDFs in output/<asset>/)
conda run -n isaacsim_render python isaacsim_render_comparison.py --no-render
conda run -n isaacsim_render python isaacsim_render_comparison.py --asset desk_lamp --no-render
```
