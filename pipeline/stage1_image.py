"""Stage 1 — catalog entry -> single reference image for mesh reconstruction.

Product-mockup style on a plain white background, one object, with moving parts
slightly actuated so the downstream segmenter can see the seams.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import llm
from catalog import load_catalog
from config import ASSETS_DIR, IMAGE_MODEL, IMAGE_MODEL_ALT, image_size_for

PROMPT = """Use case: product-mockup reference image for single-image 3D reconstruction.
Primary subject: {subject}
Materials/textures: {materials}
Scene: plain matte light-gray studio background, no floor plane, soft even studio lighting,
crisp silhouette, the whole object centered with generous padding.
Pose: {pose_note}
Constraints: show exactly ONE object; physically plausible proportions; no text, logo,
watermark, hands, people, packaging, room context, harsh cast shadow, or extra props."""


def _pose_note(entry: dict) -> str:
    movers = [p for p in entry.get("parts", []) if p.get("role") == "movable"]
    if not movers:
        return "a clean three-quarter elevated view showing overall shape and thickness."
    phrases = "; ".join(f"{p['name']} {p.get('motion','actuated')}" for p in movers)
    return (
        "three-quarter elevated view; each moving part is slightly actuated so its seam is "
        f"clearly visible ({phrases}). The articulation must read clearly in the silhouette."
    )


def build_prompt(entry: dict) -> str:
    return PROMPT.format(
        subject=entry["image_subject"],
        materials=entry.get("materials", "realistic materials"),
        pose_note=_pose_note(entry),
    )


def run(entry: dict, *, force: bool = False, model: str = IMAGE_MODEL) -> Path:
    asset_dir = ASSETS_DIR / entry["slug"]
    asset_dir.mkdir(parents=True, exist_ok=True)
    out = asset_dir / "input.png"
    if out.exists() and not force:
        print(f"[stage1] cached {out}")
        return out
    prompt = build_prompt(entry)
    (asset_dir / "stage1_prompt.txt").write_text(prompt)
    try:
        llm.gen_image(prompt, out, model=model, size=image_size_for(model))
    except Exception as e:  # noqa: BLE001
        print(f"[stage1] {model} failed ({e}); retrying with {IMAGE_MODEL_ALT}")
        llm.gen_image(prompt, out, model=IMAGE_MODEL_ALT, size=image_size_for(IMAGE_MODEL_ALT))
    print(f"[stage1] wrote {out} ({out.stat().st_size} bytes)")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("slug")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--model", default=IMAGE_MODEL)
    args = ap.parse_args()
    entry = next((e for e in load_catalog() if e["slug"] == args.slug), None)
    if entry is None:
        raise SystemExit(f"slug {args.slug!r} not in catalog")
    path = run(entry, force=args.force, model=args.model)
    print(json.dumps({"slug": args.slug, "image": str(path)}))


if __name__ == "__main__":
    main()
