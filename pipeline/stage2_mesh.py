"""Stage 2 — reference image -> textured/untextured GLB via local Hunyuan3D-2.1.

Runs the heavy mesh_hunyuan.py worker under venv-hy3d in a subprocess, with the
right HF cache + Hunyuan code dir + a chosen GPU. Falls back nowhere — if local
Hunyuan fails, the error is surfaced (Hyper3D ARK can be added as a fallback).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

from config import ASSETS_DIR, HF_HOME, HY_21_DIR, HY_VENV_PYTHON

WORKER = Path(__file__).resolve().parent / "mesh_hunyuan.py"


def run(image: Path, out_dir: Path, *, mode: str = "shape", gpu: int = 0,
        steps: int = 40, octree: int = 384) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    shape_glb = out_dir / "whole_shape.glb"
    expected = out_dir / ("whole_textured.glb" if mode == "full" else "whole_shape.glb")
    log = out_dir / "mesh_log.txt"
    env = dict(os.environ)
    env.update(
        HF_HOME=HF_HOME,
        HY21_DIR=str(HY_21_DIR),
        CUDA_VISIBLE_DEVICES=str(gpu),
    )
    cmd = [
        str(HY_VENV_PYTHON), str(WORKER),
        "--image", str(image.resolve()),
        "--out-dir", str(out_dir.resolve()),
        "--mode", mode, "--steps", str(steps), "--octree", str(octree),
    ]
    with open(log, "w") as lf:
        proc = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
    text = log.read_text()
    result = {}
    for line in text.splitlines():
        if line.startswith("MESH_RESULT "):
            result = json.loads(line[len("MESH_RESULT "):])
    # The worker can SIGSEGV during torch/bpy interpreter teardown AFTER writing all
    # outputs — treat as success if the artifact + MESH_RESULT are present.
    succeeded = expected.exists() and "MESH_RESULT " in text
    if not succeeded:
        tail = "\n".join(text.splitlines()[-15:])
        raise RuntimeError(f"mesh gen failed (rc={proc.returncode}). log tail:\n{tail}")
    if proc.returncode != 0:
        print(f"[stage2] worker exited rc={proc.returncode} but outputs OK (teardown segfault)")
    result.setdefault("shape_glb", str(shape_glb))
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("slug")
    ap.add_argument("--mode", choices=("shape", "full"), default="shape")
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()
    asset_dir = ASSETS_DIR / args.slug
    image = asset_dir / "input.png"
    if not image.exists():
        raise SystemExit(f"no input image at {image}; run stage1 first")
    res = run(image, asset_dir, mode=args.mode, gpu=args.gpu)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
