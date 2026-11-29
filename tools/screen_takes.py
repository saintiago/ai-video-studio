#!/usr/bin/env python3
"""
Measure song takes before anyone spends time listening: length, tempo, and how much of the lyric is sung.

  .venv/bin/python tools/screen_takes.py --lyrics projects/<slug>/creative/lyrics.json projects/<slug>/audio/takes/*.mp3

Writes <take>.screen.json next to each take and prints one row per take. It hears words, not music:
a take that scores well here can still be a bad song, and the choice is the owner's.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prosody  # noqa: E402
from assemble_project import load_whisper, norm_words, transcribe_clip, word_recall  # noqa: E402
from project import probe_duration_s  # noqa: E402


def estimate_bpm(path: Path) -> float | None:
    try:
        import librosa
        import numpy as np

        y, sr = librosa.load(str(path), sr=22050, mono=True)
        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
        return round(float(np.atleast_1d(tempo)[0]), 1)
    except Exception:
        return None


def screen(take: Path, sections: list[dict], model, language: str) -> dict:
    heard = transcribe_clip(model, take, language) if model else []
    per_section = {}
    for s in sections:
        if s.get("repeat"):
            continue
        want = norm_words(" ".join(s["texts"]))
        per_section[s["id"]] = round(word_recall(want, heard), 2)
    every = norm_words(" ".join(t for s in sections for t in s["texts"]))
    return {
        "file": str(take),
        "duration_s": round(probe_duration_s(take), 1),
        "bpm": estimate_bpm(take),
        "words_heard": round(word_recall(every, heard), 2) if model else None,
        "sections": per_section,
        "words_sung": len(heard),
        "words_written": len(every),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Length, tempo and sung-word recall of song takes")
    ap.add_argument("takes", nargs="+", type=Path)
    ap.add_argument("--lyrics", required=True, type=Path, help="lyrics.json the takes were asked to sing")
    ap.add_argument("--whisper-model", default="medium")
    ap.add_argument("--language", default="en")
    args = ap.parse_args()

    sections = prosody.resolve_sections(json.loads(args.lyrics.read_text(encoding="utf-8")))
    model = load_whisper(args.whisper_model)
    if model is None:
        print("faster-whisper is not installed: words are not checked")
    print(f"{'take':40} {'length':>7} {'bpm':>6} {'words':>6}  weakest sections")
    for take in args.takes:
        r = screen(take, sections, model, args.language)
        take.with_suffix(".screen.json").write_text(json.dumps(r, indent=2) + "\n", encoding="utf-8")
        weak = sorted(r["sections"].items(), key=lambda kv: kv[1])[:3]
        words = "" if r["words_heard"] is None else f"{r['words_heard']:.0%}"
        print(f"{take.name:40} {r['duration_s']:>6}s {str(r['bpm']):>6} {words:>6}  "
              + ", ".join(f"{k} {v:.0%}" for k, v in weak))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
