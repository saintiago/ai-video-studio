#!/usr/bin/env python3
"""
Build a clean, word-gated vocal stem slice for cinema-grade lip sync.

Why:
  Raw Demucs vocals still carry instrumental bleed that makes lip-sync models flap mouths
  during silences or off-screen singers. This script mutes everything outside the exact
  word timestamps in `beatmap.json` (with smooth 25 ms ramps and held-phrase bridging),
  and verifies RMS energy so a silent/misaligned track never slips through.

Examples:
  # Gate a 5-second singing window (0.0s..5.0s) using beatmap.json word timings
  .venv/bin/python tools/gate_vocals.py \
    --vocals projects/<slug>/audio/stems/htdemucs/vocals.wav \
    --beatmap projects/<slug>/config/beatmap_clean.json \
    --t0 0.0 --duration 5.0 \
    --out projects/<slug>/audio/gated/s01.wav

  # Gate only specific lyric line IDs (e.g. lines 0 and 1)
  .venv/bin/python tools/gate_vocals.py \
    --vocals projects/<slug>/audio/stems/htdemucs/vocals.wav \
    --beatmap projects/<slug>/config/beatmap_clean.json \
    --t0 0.0 --duration 5.0 --lines 0 1 \
    --out projects/<slug>/audio/gated/s01.wav
"""

import argparse
import json
import sys
from pathlib import Path
import numpy as np
import soundfile as sf


def build_gate_mask(
    n_samples: int,
    sr: int,
    t0: float,
    words: list[dict],
    lead_s: float = 0.04,
    tail_s: float = 0.06,
    bridge_gap_s: float = 0.22,
    ramp_s: float = 0.025,
) -> tuple[np.ndarray, list[tuple[float, float]]]:
    t1 = t0 + n_samples / sr
    spans: list[tuple[float, float]] = []
    for w in words:
        ws = max(t0, float(w["t0"]) - lead_s)
        we = min(t1, float(w["t1"]) + tail_s)
        if we > ws:
            spans.append((ws - t0, we - t0))

    # Merge nearby word spans so mouths stay open cleanly across held notes / fast phrases
    spans.sort()
    merged: list[tuple[float, float]] = []
    for s, e in spans:
        if merged and s - merged[-1][1] <= bridge_gap_s:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))

    mask = np.zeros(n_samples, dtype=np.float32)
    ramp_n = max(1, int(ramp_s * sr))
    for s, e in merged:
        i0 = max(0, int(s * sr))
        i1 = min(n_samples, int(e * sr))
        if i1 <= i0:
            continue
        seg = np.ones(i1 - i0, dtype=np.float32)
        r = min(ramp_n, len(seg) // 2)
        if r > 0:
            fade = np.linspace(0.0, 1.0, r, dtype=np.float32)
            seg[:r] *= fade
            seg[-r:] *= fade[::-1]
        mask[i0:i1] = np.maximum(mask[i0:i1], seg)

    return mask, merged


def main() -> int:
    parser = argparse.ArgumentParser(description="Create word-gated vocal tracks for lip-sync models")
    parser.add_argument("--vocals", required=True, type=Path, help="Isolated vocal WAV (the Demucs vocals stem)")
    parser.add_argument("--beatmap", type=Path, required=True, help="Beatmap JSON with word timestamps")
    parser.add_argument("--t0", required=True, type=float, help="Window start in song seconds")
    parser.add_argument("--duration", required=True, type=float, help="Window duration in seconds")
    parser.add_argument("--lines", nargs="*", type=int, default=None, help="Optional filter: only keep these line IDs")
    parser.add_argument("--gain-db", type=float, default=0.0, help="Optional gain boost in dB (e.g. +6 for quiet lines)")
    parser.add_argument("--bridge-gap", type=float, default=0.22, help="Bridge gaps shorter than this (seconds)")
    parser.add_argument("--min-rms", type=float, default=0.005, help="Fail if gated vocal RMS is below this (guards silent tracks)")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    audio, sr = sf.read(str(args.vocals), dtype="float32")
    start_idx = max(0, int(round(args.t0 * sr)))
    n_samples = int(round(args.duration * sr))

    if audio.ndim == 1:
        chunk = np.zeros(n_samples, dtype=np.float32)
        avail = min(n_samples, max(0, len(audio) - start_idx))
        if avail > 0:
            chunk[:avail] = audio[start_idx : start_idx + avail]
    else:
        chunk = np.zeros((n_samples, audio.shape[1]), dtype=np.float32)
        avail = min(n_samples, max(0, len(audio) - start_idx))
        if avail > 0:
            chunk[:avail] = audio[start_idx : start_idx + avail]

    bm = json.loads(args.beatmap.read_text(encoding="utf-8"))
    words = bm.get("words", [])
    if args.lines is not None:
        line_set = set(args.lines)
        words = [w for w in words if w.get("line") in line_set]

    mask, merged = build_gate_mask(n_samples, sr, args.t0, words, bridge_gap_s=args.bridge_gap)
    gated = chunk * (mask[:, None] if chunk.ndim == 2 else mask)

    if args.gain_db != 0.0:
        gated = np.clip(gated * (10.0 ** (args.gain_db / 20.0)), -0.99, 0.99)

    rms = float(np.sqrt(np.mean(gated ** 2)))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(args.out), gated, sr)

    report = {
        "out": str(args.out),
        "t0": args.t0,
        "duration": args.duration,
        "active_spans": [[round(s, 3), round(e, 3)] for s, e in merged],
        "rms": round(rms, 5),
        "energy_ok": rms >= args.min_rms,
    }
    print(json.dumps(report, indent=2))
    if rms < args.min_rms:
        print(f"Warning: gated vocal RMS ({rms:.5f}) < min_rms ({args.min_rms}) — check singer/line timing!", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
