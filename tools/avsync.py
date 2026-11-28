#!/usr/bin/env python3
"""
Measure audio-to-reference synchronization drift between a generated video clip's soundtrack
and a reference vocal/master audio window (inspired by Escape Velocity's tools/avsync.py).

Computes sliding-window mel-spectrogram cosine similarity & cross-correlation lag,
identifying the exact timestamp where sync falls below threshold so an edit can cut
cleanly on the last beat/eighth note before drift.

Example:
  .venv/bin/python tools/avsync.py --clip projects/<slug>/clips_720p/p_s03_raw.mp4 --ref projects/<slug>/audio/stems/htdemucs/vocals.wav --t0 14.4
"""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path
import librosa
import numpy as np


def load_clip_audio(clip_path: Path, sr: int = 16000) -> np.ndarray:
    with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(clip_path), "-ac", "1", "-ar", str(sr), tmp.name],
            check=True,
        )
        y, _ = librosa.load(tmp.name, sr=sr, mono=True)
    return y


def analyze_sync(
    clip_path: Path,
    ref_path: Path,
    ref_t0: float,
    sr: int = 16000,
    window_s: float = 0.75,
    hop_s: float = 0.25,
    sim_threshold: float = 0.72,
    max_lag_ms: float = 450.0,
) -> dict:
    y_clip = load_clip_audio(clip_path, sr=sr)
    dur = len(y_clip) / sr
    y_ref, _ = librosa.load(str(ref_path), sr=sr, mono=True, offset=ref_t0, duration=dur + 0.5)

    n = min(len(y_clip), len(y_ref))
    y_clip = y_clip[:n]
    y_ref = y_ref[:n]

    hop_len = 256
    mel_clip = librosa.feature.melspectrogram(y=y_clip, sr=sr, n_mels=40, hop_length=hop_len)
    mel_ref = librosa.feature.melspectrogram(y=y_ref, sr=sr, n_mels=40, hop_length=hop_len)
    log_clip = librosa.power_to_db(mel_clip + 1e-8)
    log_ref = librosa.power_to_db(mel_ref + 1e-8)

    fps = sr / hop_len
    win_f = max(4, int(window_s * fps))
    hop_f = max(1, int(hop_s * fps))
    max_shift_f = max(1, int((max_lag_ms / 1000.0) * fps))

    timeline = []
    drift_t = None
    for f0 in range(0, log_clip.shape[1] - win_f + 1, hop_f):
        t_center = (f0 + win_f / 2) / fps
        a = log_clip[:, f0 : f0 + win_f]
        a = a - a.mean()
        a_norm = float(np.linalg.norm(a)) + 1e-8

        best_sim = -1.0
        best_shift = 0
        for sh in range(-max_shift_f, max_shift_f + 1):
            r0 = f0 + sh
            if r0 < 0 or r0 + win_f > log_ref.shape[1]:
                continue
            b = log_ref[:, r0 : r0 + win_f]
            b = b - b.mean()
            sim = float(np.sum(a * b) / (a_norm * (float(np.linalg.norm(b)) + 1e-8)))
            if sim > best_sim:
                best_sim = sim
                best_shift = sh

        lag_ms = round((best_shift / fps) * 1000.0, 1)
        ok = best_sim >= sim_threshold and abs(lag_ms) <= max_lag_ms
        if not ok and drift_t is None:
            drift_t = round(t_center, 3)
        timeline.append({
            "t": round(t_center, 3),
            "song_t": round(ref_t0 + t_center, 3),
            "similarity": round(best_sim, 3),
            "lag_ms": lag_ms,
            "in_sync": ok,
        })

    in_sync_ratio = sum(1 for x in timeline if x["in_sync"]) / max(1, len(timeline))
    return {
        "clip": str(clip_path),
        "ref": str(ref_path),
        "ref_t0": ref_t0,
        "duration_s": round(dur, 3),
        "in_sync_ratio": round(in_sync_ratio, 3),
        "first_drift_t": drift_t,
        "first_drift_song_t": round(ref_t0 + drift_t, 3) if drift_t is not None else None,
        "windows": timeline,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify clip-to-vocal audio sync and detect drift")
    parser.add_argument("--clip", required=True, type=Path)
    parser.add_argument("--ref", required=True, type=Path)
    parser.add_argument("--t0", required=True, type=float, help="Start time of clip in reference song (seconds)")
    parser.add_argument("--threshold", type=float, default=0.72)
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON report path")
    args = parser.parse_args()

    report = analyze_sync(args.clip, args.ref, args.t0, sim_threshold=args.threshold)
    txt = json.dumps(report, indent=2)
    if args.out:
        args.out.write_text(txt, encoding="utf-8")
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
