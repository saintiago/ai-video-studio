#!/usr/bin/env python3
"""
Rebuild a project's beatmap from stems the song came with (Suno and similar tools export them).

  .venv/bin/python tools/beats_from_stems.py --project projects/<slug> \
      --drums "projects/<slug>/audio/suno/stems/2 Drums.wav" \
      --vocals "projects/<slug>/audio/suno/stems/0 Lead Vocals.wav"

Run it after `analyze_audio.py`. A drum stem holds nothing but drums, so the beats are read from it and fitted
to one constant tempo; a lead-vocal stem holds nothing but the voice, so line and word times are read from it.
It replaces `bpm`, `beats`, `downbeats`, `lines` and `words` in the beatmap and adds `drum_gaps`, the stretches
where the drums are silent. The bar start is a guess from kick strength: check it before relying on bars.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import librosa
import numpy as np

from analyze_audio import extract_words, write_timeline_md
from project import load_project

SR, HOP = 22050, 128


def fit_grid(drums: Path) -> dict:
    y, _ = librosa.load(str(drums), sr=SR, mono=True)
    env = librosa.onset.onset_strength(y=y, sr=SR, hop_length=HOP)
    times = librosa.frames_to_time(np.arange(len(env)), sr=SR, hop_length=HOP)
    duration = len(y) / SR
    tempo, _frames = librosa.beat.beat_track(onset_envelope=env, sr=SR, hop_length=HOP)
    rough = 60.0 / float(np.atleast_1d(tempo)[0])

    def score(period: float, phase: float) -> float:
        return float(np.interp(np.arange(phase, duration, period), times, env).sum())

    # the constant period and phase whose grid catches the most drum hits: coarse search, then two refinements
    _, period, phase = max((score(p, ph), p, ph) for p in np.linspace(rough * 0.97, rough * 1.03, 601)
                           for ph in np.linspace(0, p, 60, endpoint=False))
    for _ in range(2):
        _, period, phase = max((score(p, ph), p, ph) for p in np.linspace(period - 0.0005, period + 0.0005, 41)
                               for ph in np.linspace(phase - 0.02, phase + 0.02, 41))
    phase %= period
    beats = np.arange(phase, duration, period)

    onsets = librosa.onset.onset_detect(onset_envelope=env, sr=SR, hop_length=HOP, units="time")
    near = np.array([np.min(np.abs(onsets - b)) for b in beats]) if len(onsets) else np.full(len(beats), 1.0)
    hit = near < 0.03

    low = librosa.onset.onset_strength(y=librosa.effects.preemphasis(y, coef=-0.97), sr=SR, hop_length=HOP)
    kick = np.interp(beats, times, low[:len(times)])
    bar = int(np.argmax([float(kick[k::4].mean()) for k in range(4)]))

    rms = librosa.feature.rms(y=y, hop_length=2048)[0]
    rt = librosa.frames_to_time(np.arange(len(rms)), sr=SR, hop_length=2048)
    gaps, start = [], None
    for t, quiet in zip(rt, rms < 0.02 * rms.max()):
        if quiet and start is None:
            start = float(t)
        if not quiet and start is not None:
            if t - start > 1.5:
                gaps.append([round(start, 2), round(float(t), 2)])
            start = None
    if start is not None and duration - start > 1.5:
        gaps.append([round(start, 2), round(duration, 2)])

    print(f"tempo {60 / period:.2f} BPM, first beat {phase:.3f}s, {len(beats)} beats; "
          f"{int(hit.sum())} have a drum hit within 30 ms"
          + (f" (median offset {np.median(near[hit]) * 1000:.1f} ms)" if hit.any() else ""))
    return {
        "bpm": round(60 / period, 2),
        "beats": [round(float(b), 4) for b in beats],
        "downbeats": [round(float(b), 4) for b in beats[bar::4]],
        "drum_gaps": gaps,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Rebuild the beatmap from a drum stem and a lead-vocal stem")
    ap.add_argument("--project", type=Path, required=True)
    ap.add_argument("--drums", type=Path, required=True)
    ap.add_argument("--vocals", type=Path, default=None, help="Lead-vocal stem; omit to keep the existing lines and words")
    ap.add_argument("--whisper-model", default="medium")
    ap.add_argument("--language", default=None)
    args = ap.parse_args()

    proj_dir, cfg, _shots = load_project(args.project)
    path = proj_dir / cfg["beatmap"]
    beatmap = json.loads(path.read_text(encoding="utf-8"))
    beatmap.update(fit_grid(args.drums))
    beatmap["beat_source"] = f"{args.drums} (constant-tempo grid)"
    if args.vocals:
        lines, words = extract_words(args.vocals, model_size=args.whisper_model, language=args.language)
        beatmap.update({"vocals": str(args.vocals), "lines": lines, "words": words})
    path.write_text(json.dumps(beatmap, indent=2), encoding="utf-8")
    write_timeline_md(beatmap, path.parent / "TIMELINE.md")
    print(f"Done -> {path}; no drums in {beatmap['drum_gaps']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
