"""Central configuration for the Animis sim-ready asset pipeline.

Single source of truth for: the OpenAI-compatible gateway, model ids, local
Hunyuan3D install + venv, Blender, and workspace paths.

Endpoints/keys are taken from the environment when present, otherwise fall back
to the values the user pointed us at (the shared internal gateway).
"""
from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------- paths
WORKSPACE = Path(__file__).resolve().parents[1]
ASSETS_DIR = WORKSPACE / "assets"
CATALOG_DIR = WORKSPACE / "catalog"
REGISTRY_PATH = CATALOG_DIR / "registry.json"
BIN_DIR = WORKSPACE / "bin"
BLENDER = BIN_DIR / "blender"
BCLI = BIN_DIR / "bcli"
SIMREADY_LIB = WORKSPACE / "pipeline" / "stage3_segment"  # dir containing simready.py

# --------------------------------------------------------------------------- gateway
# Unified OpenAI/Anthropic-compatible gateway the user provided.
GATEWAY_BASE_URL = os.environ.get("OPENAI_BASE_URL", "http://115.120.58.214:8082/v1").rstrip("/")
GATEWAY_API_KEY = os.environ.get(
    "OPENAI_API_KEY", "sk-hk441ASll6MSlZnrXeXAw6CBr3uhoGzOzyvsEbNQtgPIiVbl"
)

# Model roster (verified present on the gateway 2026-06-27).
# Strongest models across the board (verified available + fast on 512px renders).
LLM_PLANNER = os.environ.get("ANIMIS_LLM_PLANNER", "gpt-5.5")          # text: catalog/physics reasoning
LLM_VISION = os.environ.get("ANIMIS_LLM_VISION", "claude-opus-4-8")    # strongest vision (3.9s/512px)
LLM_VISION_ALT = os.environ.get("ANIMIS_LLM_VISION_ALT", "gpt-5.5")    # strong cross-check / fallback
VISION_MAX_PX = int(os.environ.get("ANIMIS_VISION_MAX_PX", "640"))     # downscale renders for vision
IMAGE_MODEL = os.environ.get("ANIMIS_IMAGE_MODEL", "qwen-image-2.0")   # text -> reference image
IMAGE_MODEL_ALT = os.environ.get("ANIMIS_IMAGE_MODEL_ALT", "doubao-seedream-5-0-260128")
# Per-model native size (gateway enforces minimums, e.g. seedream needs >=1920x1920).
IMAGE_SIZE_BY_MODEL = {
    "qwen-image-2.0": "1024x1024",
    "qwen-image-2.0-pro": "1024x1024",
    "gpt-image-2": "1024x1024",
    "doubao-seedream-5-0-260128": "2048x2048",
    "doubao-seedream-4-5-251128": "2048x2048",
}


def image_size_for(model: str) -> str:
    return IMAGE_SIZE_BY_MODEL.get(model, "1024x1024")

# --------------------------------------------------------------------------- mesh gen (local Hunyuan3D)
HY_EXPERIMENTS = Path("/data/haolin/articraft/experiments")
HY_VENV_PYTHON = HY_EXPERIMENTS / "Hunyuan3D-2" / ".venv-hy3d" / "bin" / "python"
HY_21_DIR = HY_EXPERIMENTS / "Hunyuan3D-2.1"   # has hy3dshape / hy3dpaint + cached weights
HY_MODEL_REPO = "tencent/Hunyuan3D-2.1"
HY_DIT_SUBFOLDER = "hunyuan3d-dit-v2-1"
# HF cache where the weights already live (haolin's home).
HF_HOME = os.environ.get("HF_HOME", "/data/haolin/.cache/huggingface")

# Hyper3D (ARK) fallback for mesh gen.
ARK_API_KEY = os.environ.get("ARK_API_KEY", "ark-7f5cd931-4525-41c2-95ca-c9cd9b779561-18bc6")

# --------------------------------------------------------------------------- knobs
TARGET_HEIGHT_M = 1.0          # normalize assets to ~1 m tall for sim
SEG_MAX_ITERS = 6              # vision-LLM segmentation refinement budget
RENDER_SAMPLES = 20
RENDER_RES = 768
