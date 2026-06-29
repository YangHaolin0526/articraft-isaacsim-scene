"""Build a review index (index.md + index.html) over all generated assets.

Scans assets/<slug>/, pulls status.json / articulation.json / physics.json, and
emits a compact gallery with the textured demo thumbnail, joints, and physics so
the whole batch can be eyeballed at once.
"""
from __future__ import annotations

import json
from pathlib import Path

from config import ASSETS_DIR


def _load(p: Path):
    try:
        return json.loads(p.read_text())
    except Exception:  # noqa: BLE001
        return {}


def collect() -> list[dict]:
    rows = []
    for d in sorted(ASSETS_DIR.iterdir()):
        if not d.is_dir():
            continue
        status = _load(d / "status.json")
        art = _load(d / "seg" / "articulation.json")
        phys = _load(d / "physics.json")
        thumb = None
        for cand in ("demo/demo_open.png", "seg/segmented_textured.png",
                     "demo/demo_mid.png", "seg/seg_persp.png"):
            if (d / cand).exists():
                thumb = cand
                break
        rows.append({
            "slug": d.name, "done": status.get("done"),
            "stages": status.get("stages", {}), "thumb": thumb,
            "links": list(phys.get("links", {})),
            "joints": {k: v.get("type") for k, v in phys.get("joints", {}).items()},
            "deformable": "deformable" in phys,
            "masses": {k: v.get("mass_kg") for k, v in phys.get("links", {}).items()},
            "urdf": (d / "asset.urdf").exists(),
        })
    return rows


def write(rows: list[dict]) -> None:
    md = ["# Animis Asset Gallery", "",
          f"{sum(r['done'] is True for r in rows)} / {len(rows)} fully done", ""]
    html = ["<html><head><meta charset='utf-8'><style>",
            "body{font-family:sans-serif;background:#1a1a1a;color:#eee;margin:20px}",
            ".grid{display:flex;flex-wrap:wrap;gap:14px}",
            ".card{background:#262626;border-radius:10px;padding:10px;width:280px}",
            ".card img{width:260px;height:260px;object-fit:cover;border-radius:6px;background:#333}",
            ".ok{color:#6c6}.bad{color:#e66}code{color:#9cf}</style></head><body>",
            f"<h1>Animis Asset Gallery — {sum(r['done'] is True for r in rows)}/{len(rows)} done</h1><div class='grid'>"]
    for r in rows:
        joints = ", ".join(f"{k}:{v}" for k, v in r["joints"].items()) or "—"
        kind = "deformable" if r["deformable"] else ("articulated" if r["joints"] else "rigid")
        status = "✅" if r["done"] else "⚠️"
        md.append(f"- {status} **{r['slug']}** [{kind}] links={r['links']} joints={joints} "
                  f"masses={r['masses']}")
        img = f"<img src='assets/{r['slug']}/{r['thumb']}'>" if r["thumb"] else "<img>"
        cls = "ok" if r["done"] else "bad"
        html.append(
            f"<div class='card'>{img}<div><b class='{cls}'>{status} {r['slug']}</b><br>"
            f"<small>[{kind}] links: {', '.join(r['links']) or '—'}<br>"
            f"joints: {joints}<br>masses: {r['masses']}</small></div></div>")
    html.append("</div></body></html>")
    (ASSETS_DIR.parent / "index.md").write_text("\n".join(md) + "\n")
    (ASSETS_DIR.parent / "index.html").write_text("\n".join(html))
    print(f"wrote index.md / index.html ({len(rows)} assets)")


if __name__ == "__main__":
    write(collect())
