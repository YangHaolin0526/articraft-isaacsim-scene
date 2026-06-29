"""End-to-end orchestration for a single asset (resumable per stage).

stage1 image -> stage2 mesh -> stage3 vision segmentation -> stage4 URDF/physics
-> motion demo -> per-asset report.md + status.json.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
import traceback
from pathlib import Path

import segment_agent
import stage1_image
import stage2_mesh
import stage4_physics
from catalog import load_catalog
from config import ASSETS_DIR, BLENDER, SIMREADY_LIB

DEMO_DRIVER = Path(__file__).resolve().parent / "stage3_segment" / "demo_driver.py"


def _entry(slug: str) -> dict:
    e = next((e for e in load_catalog() if e["slug"] == slug), None)
    if e is None:
        raise SystemExit(f"slug {slug!r} not in catalog")
    return e


def _demo(asset_dir: Path) -> dict:
    seg = asset_dir / "seg"
    glb = seg / "segmented.glb"
    art = seg / "articulation.json"
    if not glb.exists() or not art.exists():
        return {"ok": False, "reason": "no segmented assets"}
    out = subprocess.run(
        [str(BLENDER), "-b", "-P", str(DEMO_DRIVER), "--",
         str(glb), str(art), str(asset_dir / "demo"), str(SIMREADY_LIB)],
        capture_output=True, text=True, timeout=900)
    ok = "DEMO_OK" in out.stdout
    return {"ok": ok, "tail": (out.stdout + out.stderr)[-300:] if not ok else ""}


def run(slug: str, *, gpu: int = 0, mode: str = "full", force: bool = False,
        max_iters: int = 4) -> dict:
    entry = _entry(slug)
    asset_dir = ASSETS_DIR / slug
    asset_dir.mkdir(parents=True, exist_ok=True)
    status = {"slug": slug, "stages": {}, "t_start": time.time()}

    def _stage(name, fn, done_check):
        if done_check() and not force:
            status["stages"][name] = "cached"
            return True
        try:
            t = time.time()
            fn()
            status["stages"][name] = f"ok {round(time.time()-t,1)}s"
            return True
        except Exception as e:  # noqa: BLE001
            status["stages"][name] = f"FAIL {type(e).__name__}: {e}"
            status["error"] = traceback.format_exc()[-1500:]
            return False

    ok = _stage("image", lambda: stage1_image.run(entry, force=force),
                lambda: (asset_dir / "input.png").exists())
    if ok:
        mesh_done = (asset_dir / ("whole_textured.glb" if mode == "full" else "whole_shape.glb")).exists()
        ok = _stage("mesh",
                    lambda: stage2_mesh.run(asset_dir / "input.png", asset_dir, mode=mode, gpu=gpu),
                    lambda: mesh_done)
    if ok:
        ok = _stage("segment", lambda: segment_agent.run(slug, max_iters=max_iters),
                    lambda: (asset_dir / "seg" / "articulation.json").exists())
    if ok:
        ok = _stage("physics", lambda: stage4_physics.build(slug),
                    lambda: (asset_dir / "asset.urdf").exists())
    if ok:
        _stage("demo", lambda: _demo(asset_dir),
               lambda: (asset_dir / "demo" / "demo_open.png").exists())

    status["t_total"] = round(time.time() - status["t_start"], 1)
    status["done"] = ok
    (asset_dir / "status.json").write_text(json.dumps(status, indent=2, ensure_ascii=False))
    _write_report(slug, entry, asset_dir, status)
    return status


def _write_report(slug, entry, asset_dir, status):
    art = {}
    af = asset_dir / "seg" / "articulation.json"
    if af.exists():
        art = json.loads(af.read_text())
    phys = {}
    pf = asset_dir / "physics.json"
    if pf.exists():
        phys = json.loads(pf.read_text())
    lines = [f"# {entry['name']} (`{slug}`)", "",
             f"- category: {entry.get('category')}", f"- materials: {entry.get('materials')}",
             f"- pipeline: " + ", ".join(f"{k}={v}" for k, v in status["stages"].items()),
             f"- total time: {status.get('t_total')}s", ""]
    if art:
        lines.append("## Parts & joints")
        for p in art.get("parts", []):
            lines.append(f"- **{p['name']}**: {p['n_faces']} faces")
        for a in art.get("articulation", []):
            lines.append(f"  - joint `{a['part']}`: {a['joint']} axis {a['axis']} "
                         f"range {a.get('range')} ({a.get('motion','')})")
    if phys:
        lines += ["", "## Physics (Isaac PhysX)", f"- scale_to_meters: {phys.get('scale_to_meters')}"]
        for k, v in phys.get("links", {}).items():
            lines.append(f"- `{k}`: {v['mass_kg']}kg, μs={v['friction_static']}, mat={v['material']}")
    (asset_dir / "report.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("slug")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--mode", choices=("shape", "full"), default="full")
    ap.add_argument("--max-iters", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    res = run(args.slug, gpu=args.gpu, mode=args.mode, force=args.force, max_iters=args.max_iters)
    print(json.dumps({"slug": res["slug"], "done": res["done"],
                      "stages": res["stages"], "t_total": res["t_total"]}, indent=2))


if __name__ == "__main__":
    main()
