#!/usr/bin/env python3
"""
Link a pipeline project's media into the HyperFrames studio (`studio/assets/`) so HTML/GSAP
compositions can reference the same audio, plates, clips and beatmap as the edit.

Example:
  .venv/bin/python tools/sync_to_hyperframes.py --project projects/<slug>
"""

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from project import ROOT, load_project  # noqa: E402


def ensure_symlink(target: Path, link_path: Path) -> bool:
    """Point `link_path` at `target`. A real file or folder already there is left alone."""
    link_path.parent.mkdir(parents=True, exist_ok=True)
    if link_path.is_symlink():
        if link_path.resolve() == target.resolve():
            return True
        link_path.unlink()
    elif link_path.exists():
        return False
    link_path.symlink_to(os.path.relpath(target.resolve(), link_path.parent.resolve()))
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Link a project's media into the HyperFrames studio")
    parser.add_argument("--project", required=True, help="Pipeline project directory (contains project.json)")
    parser.add_argument("--studio", type=Path, default=ROOT / "studio", help="HyperFrames project dir (default: studio/)")
    args = parser.parse_args()

    proj_dir, cfg, _shots = load_project(args.project)
    assets = args.studio / "assets"
    sources = {
        "plates": proj_dir / "plates",
        "clips": proj_dir / cfg["clips_dir"],
        "shots.json": proj_dir / cfg["shots_meta"],
    }
    if cfg.get("audio"):
        sources["audio"] = (proj_dir / cfg["audio"]).parent
    if cfg.get("beatmap"):
        sources["beatmap.json"] = proj_dir / cfg["beatmap"]

    summary = {"project": cfg.get("name", proj_dir.name), "studio": str(args.studio), "assets_linked": [], "skipped": []}
    for name, src in sources.items():
        if not src.exists():
            continue
        (summary["assets_linked"] if ensure_symlink(src, assets / name) else summary["skipped"]).append(f"assets/{name}")

    beatmap = sources.get("beatmap.json")
    if beatmap is not None and beatmap.exists():
        bm = json.loads(beatmap.read_text(encoding="utf-8"))
        summary.update(words=len(bm.get("words", [])), beats=len(bm.get("beats", [])), bpm=bm.get("bpm"), duration=bm.get("duration"))

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
