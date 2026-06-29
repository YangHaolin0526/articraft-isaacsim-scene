"""Convert a textured GLB to OBJ+MTL+PNG preserving the texture (trimesh).

Runs under venv-hy3d (which has trimesh). Blender's OBJ exporter drops the
baked image; trimesh writes the texture as an image with a map_Kd in the MTL.

    python glb_to_obj.py <in.glb> <out.obj>
"""
from __future__ import annotations

import sys
from pathlib import Path

import trimesh


def convert(glb: str, obj: str) -> None:
    out = Path(obj)
    out.parent.mkdir(parents=True, exist_ok=True)
    mesh = trimesh.load(glb, force="mesh", process=False)
    # trimesh writes <stem>.mtl and the texture image alongside the .obj
    mesh.export(out, file_type="obj")
    print(f"OBJ_OK {out}")


if __name__ == "__main__":
    convert(sys.argv[1], sys.argv[2])
