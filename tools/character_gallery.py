#!/usr/bin/env python3
"""
Build a character's gallery page from its character.json (shared/characters/README.md).

  .venv/bin/python tools/character_gallery.py shared/characters/<id>

Writes <character>/gallery/index.html with phone-sized copies of every picture in the gallery list, grouped,
each with its title and note. Serve it with tools/phone_page.py.
"""
from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

from PIL import Image

CSS = """:root{color-scheme:dark}*{box-sizing:border-box}
body{margin:0;background:#101012;color:#ececea;font:16px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif}
header{padding:20px 16px 8px}h1{font-size:22px;margin:0 0 6px}h2{font-size:19px;margin:28px 16px 4px}
h3{font-size:17px;margin:0 0 2px}p{margin:6px 0}.lead{color:#b9b9b4;padding:0 16px}
nav{position:sticky;top:0;background:#101012ee;backdrop-filter:blur(6px);padding:10px 16px;display:flex;gap:16px;
overflow-x:auto;white-space:nowrap;border-bottom:1px solid #2a2a2e;z-index:2}nav a{color:#ececea;text-decoration:none;font-weight:600}
.card{margin:14px 0 22px}.card img{width:100%;display:block}.txt{padding:10px 16px 0}
dl{margin:8px 16px}dt{color:#8fb4ff;font-size:14px;margin-top:10px}dd{margin:0}
ul{margin:6px 16px;padding-left:18px}
@media(min-width:820px){body{max-width:760px;margin:0 auto}}"""


def small(src: Path, out: Path, width: int, quality: int) -> None:
    im = Image.open(src).convert("RGB")
    if im.width > width:
        im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
    im.save(out, quality=quality)


def main() -> int:
    ap = argparse.ArgumentParser(description="Build a character's gallery page")
    ap.add_argument("character", type=Path)
    args = ap.parse_args()
    root = args.character.resolve()
    c = json.loads((root / "character.json").read_text(encoding="utf-8"))
    gallery = root / "gallery"
    groups: dict[str, list[str]] = {}
    shown = 0
    for item in c.get("gallery", []):
        src = gallery / item["file"]
        if not src.exists():
            continue
        stem = src.stem
        small(src, gallery / f"{stem}_s.jpg", 1100, 84)
        small(src, gallery / f"{stem}_l.jpg", 1700, 90)
        groups.setdefault(item.get("group", ""), []).append(
            f'<section class="card"><a href="{stem}_l.jpg"><img src="{stem}_s.jpg" alt="" loading="lazy"></a>'
            f'<div class="txt"><h3>{html.escape(item.get("title", stem))}</h3><p>{html.escape(item.get("note", ""))}</p></div></section>')
        shown += 1
    ids = {g: f"g{i}" for i, g in enumerate(groups)}
    nav = "".join(f'<a href="#{ids[g]}">{html.escape(g)}</a>' for g in groups)
    body = "".join(f'<h2 id="{ids[g]}">{html.escape(g)}</h2>{"".join(cards)}' for g, cards in groups.items())
    locked = "".join(f"<dt>{html.escape(k)}</dt><dd>{html.escape(v)}</dd>" for k, v in (c.get("locked") or {}).items())
    moves = "".join(f"<dt>{html.escape(m.get('name', ''))}</dt><dd>{html.escape(m.get('what', ''))}</dd>"
                    for m in c.get("moves") or [])
    if moves:
        locked += '</dl><h2>Her moves</h2><dl>' + moves
    lists = "".join(f"<h2>{title}</h2><ul>{''.join(f'<li>{html.escape(x)}</li>' for x in c.get(key) or [])}</ul>"
                    for key, title in (("open", "Still to decide"), ("never", "Never")) if c.get(key))
    page = (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" '
            f'content="width=device-width,initial-scale=1"><title>{html.escape(c.get("name", ""))}</title><style>{CSS}</style></head><body>'
            f'<header><h1>{html.escape(c.get("name", ""))} <small style="font-size:13px;color:#b9b9b4">{html.escape(c.get("status", ""))}</small></h1>'
            f'<p>{html.escape(c.get("summary", ""))}</p></header><nav>{nav}</nav>{body}'
            f'<h2>The description so far</h2><dl>{locked}</dl>{lists}'
            f'<p class="lead" style="margin:24px 0 40px">{html.escape(c.get("origin", ""))}</p></body></html>')
    (gallery / "index.html").write_text(page, encoding="utf-8")
    print(f"built {gallery / 'index.html'} with {shown} pictures")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
