#!/usr/bin/env python3
"""
Scaffold a new self-contained project under projects/<slug>/.

  # Music video (Track A): clips are cut to a song
  .venv/bin/python tools/init_project.py my_next_track

  # Directed narrative / commercial (Track B): clips play back to back with their own sound
  .venv/bin/python tools/init_project.py my_short --narrative
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

COMMON_DIRS = ("config", "refs", "plates", "clips_480p", "clips_720p", "thumbnails", "scripts", "renders")
MUSIC_DIRS = ("audio/stems", "mocap_clips", "creative/refs")

BRIEF = """# Brief

Yours to write. Phase 1 (`phases/01_idea.md`) starts from this file and the files in `creative/refs/`.

## The idea
What the song is about, in your own words. Half a thought is enough.

## Clues
Images, phrases, feelings, a scene you already see, a line you already hear.

## References
Songs, films, books, people, events, links. Say what you take from each.

## Fixed points
Anything already decided: language, length, genre, who sings, what it must not be.
"""
NARRATIVE_DIRS = ("voice_refs", "blockouts")


def starter_config(slug: str, narrative: bool) -> dict:
    cfg: dict = {
        "name": slug,
        "output_name": slug,
        "shots_meta": "config/shots.json",
        "clips_dir": "clips_720p",
        "renders_dir": "renders",
        "fps": 24.0,
        "width": 1280,
        "height": 720,
    }
    if not narrative:
        cfg.update({
            "audio": "audio/master.mp3",
            "vocals_stem": "audio/stems/htdemucs/vocals.wav",
            "beatmap": "config/beatmap_clean.json",
            "cut_overrides": {},
            "silent_clips": [],
            "sync_shift_ms": {},
            "subtitles": False,
            "beat_fx": {"default": {"zoom": 0.0, "shake": 0.0, "bloom": 0.0}, "groups": []},
            "flash_frames": {},
            "outro": None,
        })
    return cfg


def starter_shots(narrative: bool) -> list[dict]:
    if narrative:
        return [{"id": "sec01"}]
    return [{
        "plate": "p_s01",
        "time": "0:00.0-0:04.0",
        "audio_mode": "drums",
        "prompt": "Plate (Seedream) prompt for this shot.",
        "video_prompt": "Seedance prompt written against @Image1 and @Audio1. Continuous single shot, zero cuts.",
    }]


def main() -> int:
    ap = argparse.ArgumentParser(description="Create a clean project skeleton under projects/<slug>/")
    ap.add_argument("slug", help="Project folder name (e.g. my_next_track)")
    ap.add_argument("--narrative", action="store_true", help="Directed narrative project (no song): Track B")
    args = ap.parse_args()

    proj = ROOT / "projects" / args.slug
    if proj.exists():
        raise SystemExit(f"Project already exists: {proj}")

    for sub in COMMON_DIRS + (NARRATIVE_DIRS if args.narrative else MUSIC_DIRS):
        (proj / sub).mkdir(parents=True, exist_ok=True)

    (proj / "project.json").write_text(json.dumps(starter_config(args.slug, args.narrative), indent=2) + "\n", encoding="utf-8")
    (proj / "config" / "shots.json").write_text(json.dumps(starter_shots(args.narrative), indent=2) + "\n", encoding="utf-8")
    if not args.narrative:
        (proj / "creative" / "brief.md").write_text(BRIEF, encoding="utf-8")
    kind = "narrative (Track B)" if args.narrative else "music video (Track A)"
    (proj / "README.md").write_text(
        f"# {args.slug}\n\n"
        f"A {kind} project created with `tools/init_project.py`. "
        "See the root `WORKFLOW.md` for the production playbook and the `project.json` / shot-list reference.\n",
        encoding="utf-8",
    )
    print(f"Created {kind} project skeleton at: {proj}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
