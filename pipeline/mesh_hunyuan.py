"""Hunyuan3D-2.1 worker — runs UNDER venv-hy3d (not the base python).

image -> (rembg) -> Hunyuan3D-2.1 DiT shape -> GLB. Optional texture paint.

Invoked by stage2_mesh.py via subprocess; can also be run directly:
    HF_HOME=/data/haolin/.cache/huggingface \
    /data/haolin/.../.venv-hy3d/bin/python mesh_hunyuan.py \
        --image in.png --out-dir assets/foo --mode shape
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

# Capture the caller's cwd BEFORE we chdir into the Hunyuan tree (so relative
# --image / --out-dir on the CLI still resolve correctly).
_ORIG_CWD = Path.cwd()

# Resolve Hunyuan3D-2.1 code dir from env (set by the orchestrator) or default.
HY21 = Path(os.environ.get("HY21_DIR", "/data/haolin/articraft/experiments/Hunyuan3D-2.1"))
sys.path.insert(0, str(HY21))
sys.path.insert(0, str(HY21 / "hy3dshape"))
sys.path.insert(0, str(HY21 / "hy3dpaint"))
os.chdir(HY21)  # hy3dpaint resolves ckpt/cfg paths relative to CWD

import bpy  # noqa: F401,E402  (import before torch to avoid Embree resolution issues)
import torch  # noqa: E402
import trimesh  # noqa: E402
from PIL import Image  # noqa: E402

try:
    from torchvision_fix import apply_fix  # noqa: E402

    apply_fix()
except Exception as exc:  # pragma: no cover
    print(f"[warn] torchvision_fix failed: {exc}", flush=True)

try:
    import transformers.modeling_utils as _tmu  # noqa: E402
    import transformers.utils.import_utils as _tiu  # noqa: E402

    _tiu.check_torch_load_is_safe = lambda: None
    _tmu.check_torch_load_is_safe = lambda: None
except Exception as exc:  # pragma: no cover
    print(f"[warn] transformers torch.load patch failed: {exc}", flush=True)

from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline  # noqa: E402
from hy3dshape.rembg import BackgroundRemover  # noqa: E402

VIEW_KEYS = ("front", "left", "back", "right")


def _shape_input(pipe, image: Image.Image):
    if type(pipe.image_processor).__name__.startswith("MV"):
        imgs = [image] * 4
        return {k: imgs[i] for i, k in enumerate(VIEW_KEYS)}
    return image


def run(image_path: Path, out_dir: Path, *, mode: str, steps: int, octree: int,
        num_chunks: int, seed: int, target_faces: int) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    shape_path = out_dir / "whole_shape.glb"
    print(f"bpy {bpy.app.version_string} | cuda {torch.cuda.get_device_name(0)}", flush=True)

    rembg = BackgroundRemover()
    image = rembg(Image.open(image_path).convert("RGBA"))

    pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
        "tencent/Hunyuan3D-2.1", subfolder="hunyuan3d-dit-v2-1", variant="fp16"
    )
    t0 = time.time()
    mesh = pipe(
        image=_shape_input(pipe, image),
        num_inference_steps=steps,
        octree_resolution=octree,
        num_chunks=num_chunks,
        generator=torch.Generator(device="cuda").manual_seed(seed),
        output_type="trimesh",
    )[0]
    mesh.export(shape_path)
    dt = round(time.time() - t0, 1)
    print(f"[shape] {len(mesh.vertices)} v / {len(mesh.faces)} f in {dt}s -> {shape_path}", flush=True)
    del pipe
    torch.cuda.empty_cache()

    result = {
        "image": str(image_path),
        "shape_glb": str(shape_path),
        "verts": int(len(mesh.vertices)),
        "faces": int(len(mesh.faces)),
        "seconds": dt,
        "mode": mode,
    }

    if mode == "full":
        result.update(_texture(image_path, shape_path, out_dir, target_faces))

    print("MESH_RESULT " + json.dumps(result), flush=True)
    return result


def _texture(image_path: Path, shape_path: Path, out_dir: Path, target_faces: int) -> dict:
    """Optional texture paint via hy3dpaint (slower). Mirrors haolin stage1."""
    import pymeshlab  # noqa: F401
    from textureGenPipeline import Hunyuan3DPaintConfig, Hunyuan3DPaintPipeline
    from utils.uvwrap_utils import mesh_uv_wrap

    prep_obj = out_dir / "whole_prep.obj"
    textured_obj = out_dir / "whole_textured.obj"
    textured_glb = out_dir / "whole_textured.glb"

    cur = trimesh.load(shape_path, force="mesh")
    if len(cur.faces) > target_faces:
        cur = cur.simplify_quadric_decimation(face_count=target_faces)
    cur = mesh_uv_wrap(cur)
    cur.export(prep_obj)

    conf = Hunyuan3DPaintConfig(max_num_view=6, resolution=512)
    conf.realesrgan_ckpt_path = str(HY21 / "hy3dpaint" / "ckpt" / "RealESRGAN_x4plus.pth")
    conf.multiview_cfg_path = str(HY21 / "hy3dpaint" / "cfgs" / "hunyuan-paint-pbr.yaml")
    conf.custom_pipeline = str(HY21 / "hy3dpaint" / "hunyuanpaintpbr")
    conf.multiview_pretrained_path = "tencent/Hunyuan3D-2.1"
    paint = Hunyuan3DPaintPipeline(conf)
    t1 = time.time()
    paint(mesh_path=str(prep_obj), image_path=[Image.open(image_path)],
          output_mesh_path=str(textured_obj), use_remesh=False, save_glb=True)
    print(f"[texture] done in {round(time.time()-t1,1)}s -> {textured_glb}", flush=True)
    return {"textured_glb": str(textured_glb)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--mode", choices=("shape", "full"), default="shape")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--octree", type=int, default=384)
    ap.add_argument("--num-chunks", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=20260628)
    ap.add_argument("--target-faces", type=int, default=120000)
    args = ap.parse_args()
    image = args.image if args.image.is_absolute() else (_ORIG_CWD / args.image)
    out_dir = args.out_dir if args.out_dir.is_absolute() else (_ORIG_CWD / args.out_dir)
    run(image.resolve(), out_dir.resolve(), mode=args.mode, steps=args.steps, octree=args.octree,
        num_chunks=args.num_chunks, seed=args.seed, target_faces=args.target_faces)


if __name__ == "__main__":
    main()
