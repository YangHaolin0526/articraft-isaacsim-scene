"""Asset catalog generation with global de-duplication.

The catalog is a list of diverse *articulated / sim-ready* assets. Each entry
carries enough structure to drive image gen, mesh gen, segmentation and
articulation. A persistent registry.json records every slug we have ever
emitted so re-runs never produce duplicates ("资产不能重复").

Usage:
    python catalog.py generate --n 12
    python catalog.py list
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import llm
from config import CATALOG_DIR, LLM_PLANNER, REGISTRY_PATH

CATALOG_PATH = CATALOG_DIR / "catalog.json"

SYSTEM = """You design a dataset of *simulation-ready articulated 3D objects*.
Each object will be: generated as a single textured mesh from one reference image,
then spatially segmented into named parts, then rigged with joints into a URDF.

Favor everyday objects whose articulation is visually obvious and segmentable from
geometry: appliances, furniture, containers, tools, toys, fixtures. Span joint types:
- revolute  : doors, lids, laptop screens, toilet seats, hinged boxes, trash-can lids
- prismatic : drawers, sliding trays, telescoping parts, push-pull mechanisms
- continuous: wheels, knobs, spinning parts
- multi-part: 2-4 moving parts (e.g. nightstand with 2 drawers, cabinet with 2 doors)
- a few rigid objects (no moving part) for balance

Diversity is mandatory: vary category, size, material, and joint type."""

PROMPT_TMPL = """Propose {n} NEW distinct sim-ready objects as a JSON array.
Do NOT repeat or trivially rename any of these already-used objects:
{used}

Each array item must be an object with EXACTLY these keys:
- "slug": unique snake_case id, concise (e.g. "two_drawer_nightstand")
- "category": one of appliance|furniture|container|tool|toy|fixture|electronics|other
- "name": short human name
- "image_subject": one vivid sentence describing ONE such object for a product photo,
  posed so every moving part is visible and slightly actuated (door ajar, drawer pulled
  out a little, lid open ~30deg) so segmentation can find the seams
- "materials": short material description
- "articulated": true/false
- "parts": array of {{"name","role"}} where role is "static" or "movable";
  movable parts also have "joint" (revolute|prismatic|continuous|fixed) and
  "motion" (one phrase, e.g. "swings open on left hinge", "slides out toward viewer")
- "scale_hint_m": approximate real height in meters (number)

Return ONLY the JSON array."""


def load_registry() -> dict:
    if REGISTRY_PATH.exists():
        return json.loads(REGISTRY_PATH.read_text())
    return {"slugs": [], "names": []}


def save_registry(reg: dict) -> None:
    REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
    REGISTRY_PATH.write_text(json.dumps(reg, indent=2, ensure_ascii=False))


def load_catalog() -> list[dict]:
    if CATALOG_PATH.exists():
        return json.loads(CATALOG_PATH.read_text())
    return []


def save_catalog(items: list[dict]) -> None:
    CATALOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    CATALOG_PATH.write_text(json.dumps(items, indent=2, ensure_ascii=False))


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


KIND_GUIDE = {
    "articulated": "",
    "rigid": "\nIMPORTANT: every object this round must be RIGID with NO moving part "
             '("articulated": false, a single static "body" part). Pick sturdy everyday '
             "objects: mugs, hammers, books, bottles, helmets, bricks, dumbbells, vases.",
    "deformable": "\nIMPORTANT: every object this round is a SOFT / DEFORMABLE body simulated "
                  'as FEM in Isaac (add "deformable": true, "articulated": false, single '
                  '"body" part). Pick squishy objects: pillow, plush toy, sponge, rubber duck, '
                  "stress ball, cushion, towel, foam roller, bean bag.",
}


def generate(n: int, model: str = LLM_PLANNER, kind: str = "articulated") -> list[dict]:
    reg = load_registry()
    used = reg["slugs"] + reg["names"]
    used_str = ", ".join(used) if used else "(none yet)"
    reply = llm.chat(
        [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": PROMPT_TMPL.format(n=n + 4, used=used_str)
             + KIND_GUIDE.get(kind, "")},
        ],
        model=model,
        temperature=1.0,
        max_tokens=8000,
    )
    proposed = llm.extract_json(reply)
    if not isinstance(proposed, list):
        raise ValueError("catalog reply was not a JSON array")

    catalog = load_catalog()
    existing_slugs = {e["slug"] for e in catalog} | set(reg["slugs"])
    added: list[dict] = []
    for item in proposed:
        slug = _norm(item.get("slug", ""))
        if not slug or slug in existing_slugs:
            continue
        item["slug"] = slug
        item.setdefault("kind", kind)
        if kind == "deformable":
            item["deformable"] = True
        catalog.append(item)
        added.append(item)
        existing_slugs.add(slug)
        reg["slugs"].append(slug)
        reg["names"].append(item.get("name", slug))
        if len(added) >= n:
            break

    save_catalog(catalog)
    save_registry(reg)
    return added


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--n", type=int, default=12)
    g.add_argument("--model", default=LLM_PLANNER)
    g.add_argument("--kind", choices=("articulated", "rigid", "deformable"), default="articulated")
    sub.add_parser("list")
    args = ap.parse_args()

    if args.cmd == "generate":
        added = generate(args.n, model=args.model, kind=args.kind)
        print(f"added {len(added)} new assets:")
        for a in added:
            joints = ",".join(
                p.get("joint", "?") for p in a.get("parts", []) if p.get("role") == "movable"
            ) or "rigid"
            print(f"  - {a['slug']:30s} [{a['category']:11s}] joints={joints}")
        print(f"catalog now has {len(load_catalog())} assets -> {CATALOG_PATH}")
    elif args.cmd == "list":
        for a in load_catalog():
            print(f"  {a['slug']:30s} [{a.get('category','?')}] {a.get('name','')}")


if __name__ == "__main__":
    main()
