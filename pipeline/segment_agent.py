"""Stage 3 — automated vision-LLM segmentation agent.

This automates the human-in-the-loop Blender workflow from
`/data/ruanshouwei/bins_work/.claude/skills/sim-ready-segment`:

  inspect (render + geometry stats)
    -> vision-LLM proposes an affordance plan + one world-coord predicate per
       movable part
    -> Blender separates the parts and renders a color-coded seg-check
    -> vision-LLM inspects the check renders for leakage / missed geometry and
       refines the predicates
    -> repeat until clean (or the iteration budget runs out)
    -> export segmented + per-part GLBs + measured articulation.json

The model reasons in the NORMALIZED mesh frame (Z up, base at z=0, centered XY,
largest dim ~1.0), exactly as the skill does in "the model's own coords".
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import llm
from catalog import load_catalog
from config import (
    ASSETS_DIR,
    BLENDER,
    LLM_VISION,
    LLM_VISION_ALT,
    SEG_MAX_ITERS,
    SIMREADY_LIB,
)

SEG_DRIVER = Path(__file__).resolve().parent / "stage3_segment" / "seg_driver.py"

CONVENTION = """COORDINATE CONVENTION (read carefully):
The mesh is normalized. Z is UP (height); the asset base sits at z=0; it is centered
in X and Y; uniformly scaled so the largest dimension is ~1.0.
Render views: 'front' = camera on the -Y side looking toward +Y (you see the -Y face);
'side' = camera on the +X side; 'top' = bird's-eye looking straight down. 'persp' is a
front-right-above 3/4 view.
A movable part's predicate is a Python boolean expression over a single face centroid
`c` (use c.x, c.y, c.z in these normalized coords; abs/min/max/round and `math` allowed).
Parts intermingle with the body where they seat, so a single axis-aligned box is usually
NOT enough — use conditional logic (e.g. a drawer is the full width where it protrudes
past the body's front face, but only the central X band where it sits inside, to avoid
grabbing the static side panels)."""

PLAN_SYSTEM = (
    "You are a precise 3D technical artist segmenting a single mesh into "
    "simulation-ready articulated parts for a URDF. You output ONLY strict JSON."
)

PLAN_PROMPT = """Object: {name} (category: {category}).
Expected articulation from the design spec:
{spec_parts}

{convention}

Geometry evidence (normalized world coords):
  bbox_min = {bbox_min}
  bbox_max = {bbox_max}
  extent (x,y,z) = {extent}
  faces = {faces}, loose_parts = {loose}
  vertex histogram along X (step {step}): {hist_x}
  vertex histogram along Y (step {step}): {hist_y}
  vertex histogram along Z (step {step}): {hist_z}

Images attached, in order: [0] the real reference photo, then the four renders of the
normalized mesh: [1] persp, [2] front (-Y face), [3] side (+X face), [4] top.

Produce a JSON object EXACTLY of this shape:
{{
  "up_axis": "z",
  "front_axis": "-y",
  "parts": [
    {{"name": "<snake_case>", "role": "movable",
      "predicate": "<python bool expr over c>",
      "joint": "revolute|prismatic|continuous",
      "axis": [ax, ay, az],
      "state_in_mesh": "open|closed|partially_open",
      "motion": "<one phrase>",
      "range": [lo, hi],
      "range_units": "meters|radians"}}
  ],
  "body_name": "body"
}}
Rules:
- The leftover after removing all movable parts is the static body; do NOT write a
  predicate for it.
- `axis` is the joint motion axis in normalized coords: a prismatic drawer that pulls
  out toward -Y has axis [0,-1,0]; a door hinged on its +X edge swinging open has axis
  [0,0,1]. For revolute also include "hinge_origin": [x,y,z] (a point on the hinge line).
- `range` for prismatic = [closed_offset, open_offset] in normalized length along axis;
  for revolute = [min_deg, max_deg] you intend the joint to reach. Estimate travel from
  geometry (how far the part protrudes past where it seats).
- Make predicates tight; you will see a color-coded check and can refine.
Return ONLY the JSON."""

CRITIQUE_PROMPT = """Here is the color-coded segmentation check for {name}.
Body is tan/base color; movable parts use distinct colors (part order: {order}).
Images attached: [0] reference photo, then seg renders [1] persp, [2] front, [3] side, [4] top.
Driver warnings (if any): {warnings}

Look for TWO failure modes per part:
- LEAKAGE: static body geometry wrongly painted in a part color (predicate too greedy).
- MISSED: part geometry left in the body/tan color (predicate too tight).

If every part is clean, return {{"status": "clean"}}.
Otherwise return the FULL corrected plan again, same JSON schema as before, with refined
predicates (adjust bounds by small amounts; keep the conditional structure). Shape:
{{"status": "refine", "reason": "<short>", "up_axis": "...", "front_axis": "...",
  "parts": [ ...same schema... ], "body_name": "body"}}
Return ONLY the JSON."""


def _run_driver(action: str, glb: Path, outdir: Path, plan: Path | None = None,
                timeout: int = 600) -> str:
    cmd = [str(BLENDER), "-b", "-P", str(SEG_DRIVER), "--",
           action, str(glb), str(outdir), str(SIMREADY_LIB)]
    if plan:
        cmd.append(str(plan))
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return proc.stdout + "\n" + proc.stderr


def _views(outdir: Path, prefix: str) -> list[Path]:
    return [outdir / f"{prefix}_{v}.png" for v in ("persp", "front", "side", "top")]


def _spec_parts(entry: dict) -> str:
    lines = []
    for p in entry.get("parts", []):
        if p.get("role") == "movable":
            lines.append(f"  - {p['name']}: {p.get('joint','?')} joint, {p.get('motion','')}")
        else:
            lines.append(f"  - {p['name']}: static")
    return "\n".join(lines) or "  (rigid object, no movable parts)"


def _vision(prompt: str, images: list[Path], model: str) -> dict:
    imgs = [p for p in images if p.exists()]
    try:
        reply = llm.chat_vision(prompt, imgs, model=model, system=PLAN_SYSTEM)
        return llm.extract_json(reply)
    except Exception as e:  # noqa: BLE001
        print(f"[seg] vision model {model} failed ({str(e)[:120]}); trying {LLM_VISION_ALT}")
        reply = llm.chat_vision(prompt, imgs, model=LLM_VISION_ALT, system=PLAN_SYSTEM)
        return llm.extract_json(reply)


def run(slug: str, *, max_iters: int = SEG_MAX_ITERS, model: str = LLM_VISION) -> dict:
    entry = next((e for e in load_catalog() if e["slug"] == slug), None)
    if entry is None:
        raise SystemExit(f"slug {slug!r} not in catalog")
    asset_dir = ASSETS_DIR / slug
    # prefer the textured mesh for high visual fidelity; fall back to shape-only
    glb = asset_dir / "whole_textured.glb"
    if not glb.exists():
        glb = asset_dir / "whole_shape.glb"
    segdir = asset_dir / "seg"
    segdir.mkdir(parents=True, exist_ok=True)
    ref = asset_dir / "input.png"

    # 1) inspect
    out = _run_driver("inspect", glb, segdir)
    if "INSPECT_OK" not in out:
        raise RuntimeError(f"inspect failed:\n{out[-800:]}")
    stats = json.loads((segdir / "geom_stats.json").read_text())

    movers = [p for p in entry.get("parts", []) if p.get("role") == "movable"]
    if not movers:
        # rigid: no segmentation, the whole normalized mesh is the single body
        plan = {"up_axis": "z", "front_axis": "-y", "parts": [], "body_name": "body",
                "articulation": []}
        (segdir / "plan.json").write_text(json.dumps(plan, indent=2))
        out = _run_driver("segment", glb, segdir, segdir / "plan.json")
        return {"slug": slug, "rigid": True, "iters": 0, "driver": out.strip().splitlines()[-1:]}

    # 2) plan
    plan_prompt = PLAN_PROMPT.format(
        name=entry["name"], category=entry.get("category", "?"),
        spec_parts=_spec_parts(entry), convention=CONVENTION,
        bbox_min=stats["bbox_min"], bbox_max=stats["bbox_max"], extent=stats["extent"],
        faces=stats["n_faces"], loose=stats["loose_parts"], step=stats["hist_step"],
        hist_x=stats["hist_x"], hist_y=stats["hist_y"], hist_z=stats["hist_z"],
    )
    plan = _vision(plan_prompt, [ref, *_views(segdir, "raw")], model)
    (segdir / "plan.json").write_text(json.dumps(plan, indent=2))

    # 3) iterate segment + critique. Keep the BEST plan (most movable parts cleanly
    # separated); accept partial success; only the 0-parts case forces more tries.
    history = []
    n_expected = len(movers)
    best = {"count": -1, "plan": plan, "clean": False}
    for it in range(1, max_iters + 1):
        out = _run_driver("segment", glb, segdir, segdir / "plan.json")
        seg_line = next((ln for ln in out.splitlines() if ln.startswith("SEGMENT_OK")), "")
        warns, sep_parts = [], []
        if seg_line:
            info = json.loads(seg_line[len("SEGMENT_OK "):])
            warns = info.get("warnings", [])
            sep_parts = [p for p in info.get("parts", []) if p != "body"]
        attempt = segdir / f"attempt_{it:02d}"
        attempt.mkdir(exist_ok=True)
        for v in _views(segdir, "seg"):
            if v.exists():
                (attempt / v.name).write_bytes(v.read_bytes())
        order = [p["name"] for p in plan.get("parts", []) if p.get("role") == "movable"]
        verdict = _vision(CRITIQUE_PROMPT.format(
            name=entry["name"], order=["body", *order], warnings=warns or "none"),
            [ref, *_views(segdir, "seg")], model)
        clean = verdict.get("status") == "clean"
        if len(sep_parts) > best["count"]:
            best = {"count": len(sep_parts), "plan": plan, "clean": clean}
        history.append({"iter": it, "status": verdict.get("status"),
                        "reason": verdict.get("reason", "")[:200], "warnings": warns,
                        "separated": sep_parts})
        print(f"[seg] iter {it}: {verdict.get('status')} sep={len(sep_parts)}/{n_expected} "
              f"{verdict.get('reason','')[:60]}")
        # done when the critique is clean AND we got every expected part
        if clean and len(sep_parts) >= n_expected:
            break
        # build next plan: prefer the model's refined parts; force a rewrite on 0 parts
        if len(sep_parts) == 0:
            plan = {**plan, "parts": verdict.get("parts") or plan.get("parts", [])}
            plan["_hint"] = ("ALL predicates selected 0 faces. Use the centroid variable `c` "
                             "(c.x, c.y, c.z) ONLY. Loosen bounds drastically toward the part's "
                             "histogram band. A part that is flush/tiny may not be separable — "
                             "if so, drop it.")
        elif verdict.get("parts"):
            plan = verdict
        (segdir / "plan.json").write_text(json.dumps(plan, indent=2))

    # materialize the BEST plan (it may not be the last one tried)
    (segdir / "plan.json").write_text(json.dumps(best["plan"], indent=2))
    _run_driver("segment", glb, segdir, segdir / "plan.json")
    (segdir / "seg_history.json").write_text(json.dumps(history, indent=2))
    art = json.loads((segdir / "articulation.json").read_text())
    return {"slug": slug, "rigid": False, "iters": len(history),
            "final_status": history[-1]["status"] if history else "n/a",
            "parts": [m["name"] for m in art["parts"]]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("slug")
    ap.add_argument("--max-iters", type=int, default=SEG_MAX_ITERS)
    ap.add_argument("--model", default=LLM_VISION)
    args = ap.parse_args()
    res = run(args.slug, max_iters=args.max_iters, model=args.model)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
