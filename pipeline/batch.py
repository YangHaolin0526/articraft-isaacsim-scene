"""Resumable, multi-GPU batch runner over the asset catalog.

Runs orchestrate.py as a subprocess per asset, N at a time, each pinned to a GPU
(round-robin). Skips assets already finished (status.json done=true) so it is
fully resumable and never duplicates work.

    python batch.py --limit 8 --concurrency 3 --gpus 0,3
    python batch.py --kind deformable
    python batch.py --slugs ceramic_coffee_mug,plush_teddy_bear
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

from catalog import load_catalog
from config import ASSETS_DIR

ORCH = Path(__file__).resolve().parent / "orchestrate.py"


def _done(slug: str) -> bool:
    sf = ASSETS_DIR / slug / "status.json"
    if not sf.exists():
        return False
    try:
        return bool(json.loads(sf.read_text()).get("done"))
    except Exception:  # noqa: BLE001
        return False


def _select(args) -> list[str]:
    cat = load_catalog()
    if args.slugs:
        want = set(args.slugs.split(","))
        slugs = [e["slug"] for e in cat if e["slug"] in want]
    else:
        slugs = [e["slug"] for e in cat
                 if not args.kind or e.get("kind", "articulated") == args.kind]
    if not args.force:
        slugs = [s for s in slugs if not _done(s)]
    if args.limit:
        slugs = slugs[: args.limit]
    return slugs


def run(slugs: list[str], gpus: list[int], concurrency: int, mode: str, max_iters: int,
        force: bool) -> dict:
    logdir = ASSETS_DIR.parent / "logs"
    logdir.mkdir(exist_ok=True)
    pending = list(slugs)
    running: list[tuple] = []  # (slug, Popen, logfile, gpu)
    results = {}
    gi = 0
    t0 = time.time()

    def launch(slug):
        nonlocal gi
        gpu = gpus[gi % len(gpus)]
        gi += 1
        lf = open(logdir / f"{slug}.log", "w")
        cmd = ["python3", str(ORCH), slug, "--gpu", str(gpu), "--mode", mode,
               "--max-iters", str(max_iters)]
        if force:
            cmd.append("--force")
        p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=str(ORCH.parent),
                             env=dict(os.environ, PYTHONPATH=str(ORCH.parent)))
        print(f"[batch] launch {slug} on gpu{gpu} (pid {p.pid})")
        return (slug, p, lf, gpu)

    while pending or running:
        while pending and len(running) < concurrency:
            running.append(launch(pending.pop(0)))
        time.sleep(3)
        still = []
        for slug, p, lf, gpu in running:
            if p.poll() is None:
                still.append((slug, p, lf, gpu))
                continue
            lf.close()
            done = _done(slug)
            results[slug] = "done" if done else f"failed(rc={p.returncode})"
            print(f"[batch] finished {slug}: {results[slug]}")
        running = still

    summary = {"total": len(slugs), "ok": sum(v == "done" for v in results.values()),
               "results": results, "minutes": round((time.time() - t0) / 60, 1)}
    (ASSETS_DIR.parent / "batch_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=("articulated", "rigid", "deformable"))
    ap.add_argument("--slugs", help="comma-separated explicit slugs")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--concurrency", type=int, default=3)
    ap.add_argument("--gpus", default="0,3")
    ap.add_argument("--mode", choices=("shape", "full"), default="full")
    ap.add_argument("--max-iters", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    slugs = _select(args)
    print(f"[batch] {len(slugs)} assets: {slugs}")
    gpus = [int(x) for x in args.gpus.split(",")]
    summary = run(slugs, gpus, args.concurrency, args.mode, args.max_iters, args.force)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
