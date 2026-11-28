#!/usr/bin/env python3
"""
Project assembler and pre-flight gate for music videos and narrative shorts.

  # Gate: timeline, clip coverage, lip-sync lag and sung words. Exits 1 on any FAIL.
  .venv/bin/python tools/assemble_project.py --project projects/<slug> --check

  # Render the native master (+ upscaled 1080p). Refuses to render while the gate fails.
  .venv/bin/python tools/assemble_project.py --project projects/<slug> --upscale-1080p

What the gate checks (report: <renders_dir>/check_report.json):
  * every shot has a clip, and the timeline is contiguous from 0
  * no clip is shorter than its window (a short clip would freeze on its last frame)
  * singing shots: 10ms envelope lag between the clip's audio and the master vocal stem.
    A late clip is trimmed at its head, an early clip holds its first frame; what cannot be
    fixed that way FAILs and needs a regenerate or an explicit `sync_shift_ms` decision
  * singing shots: faster-whisper hears the expected lyric words in the clip

Music video vs narrative is decided by `project.json`: see tools/project.py.
The look (beat effects, subtitles, flash frames, outro) is project config, not code:
see `beat_fx`, `subtitles`, `flash_frames` and `outro` in WORKFLOW.md.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from project import (  # noqa: E402
    check_timeline,
    clip_path,
    has_audio_stream,
    is_music_video,
    load_project,
    probe_duration_s,
    shot_id,
    shot_windows,
)

DEFAULT_FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"

SYNC_DEFAULTS = {
    "min_corr": 0.58,           # a lag is trusted only when the best correlation reaches this...
    "min_gain": 0.08,           # ...and beats the unshifted correlation by this much
    "deadband_ms": 40,          # below this the lag is left alone
    "max_trim_ms": 550,         # largest head trim for a late clip
    "max_hold_ms": 300,         # longest first-frame hold for an early clip
    "max_residual_ms": 120,     # trusted lag left after the fix above this FAILs
    "max_tail_freeze_ms": 200,  # a clip may fall short of its window by this much
    "min_word_recall": 0.5,     # share of lyric words Whisper must hear: below WARNs, below half of it FAILs
}


def measure_10ms_lag(clip_mp4: Path, vocals_wav: Path, ref_t0: float, dur: float) -> tuple[float, float, int]:
    """Cross-correlate 10ms RMS envelopes of clip audio vs master vocals over [-650ms, +650ms].
    Returns (corr_at_0ms, best_corr, best_lag_ms). Positive lag => the clip is LATE, negative => EARLY.
    """
    with tempfile.TemporaryDirectory(prefix="lag_") as td:
        tmp_wav = Path(td) / "clip.wav"
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(clip_mp4), "-ac", "1", "-ar", "16000", str(tmp_wav)],
            check=True,
        )
        c, sr = sf.read(str(tmp_wav), dtype="float32")
        if c.ndim == 2:
            c = c.mean(axis=1)
        m_tmp = Path(td) / "master.wav"
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-ss", f"{ref_t0:.4f}", "-t", f"{max(dur, len(c) / sr) + 0.5:.4f}",
                "-i", str(vocals_wav), "-ac", "1", "-ar", str(sr), str(m_tmp),
            ],
            check=True,
        )
        m, _ = sf.read(str(m_tmp), dtype="float32")
    return envelope_lag(m, c, sr, dur)


def envelope_lag(master: np.ndarray, clip: np.ndarray, sr: int, dur: float) -> tuple[float, float, int]:
    hop = sr // 100  # 10ms

    def env(x: np.ndarray) -> np.ndarray:
        n = len(x) // hop
        if n <= 0:
            return np.zeros(1, dtype=np.float32)
        return np.sqrt(np.mean(x[: n * hop].reshape(n, hop) ** 2, axis=1))

    em, ec = env(master), env(clip)
    L = min(len(em), len(ec), int(round(dur * 100)) + 20)
    em, ec = em[:L], ec[:L]
    if L < 50 or np.std(em) < 1e-6 or np.std(ec) < 1e-6:
        return 0.0, 0.0, 0

    best_lag, best_r, r0 = 0, -1.0, 0.0
    for lag in range(-65, 66):
        if lag >= 0:
            a, b = em[: L - lag], ec[lag:]
        else:
            a, b = em[-lag:], ec[: L + lag]
        if len(a) < 40 or np.std(a) < 1e-6 or np.std(b) < 1e-6:
            continue
        r = float(np.corrcoef(a, b)[0, 1])
        if lag == 0:
            r0 = r
        if r > best_r:
            best_r, best_lag = r, lag
    return round(r0, 3), round(best_r, 3), best_lag * 10


def plan_shift(r0: float, rb: float, lag_ms: int, sync: dict, override_ms: int | None = None) -> tuple[int, str, str]:
    """Decide how to move a singing clip. Returns (shift_ms, status, note).

    shift_ms > 0 trims that much off the head of a late clip; shift_ms < 0 holds the first frame
    that long to delay an early clip (the cut stays on the beat either way).
    """
    if override_ms is not None:
        return int(override_ms), "OK", f"shift fixed by sync_shift_ms ({int(override_ms):+d}ms)"
    if abs(lag_ms) < sync["deadband_ms"]:
        return 0, "OK", ""
    trusted = rb >= sync["min_corr"] and rb > r0 + sync["min_gain"]
    if not trusted:
        if abs(lag_ms) > sync["max_residual_ms"]:
            return 0, "WARN", f"possible {lag_ms:+d}ms lag but the correlation is too weak to trust (best={rb:.2f}); check by eye"
        return 0, "OK", ""
    if lag_ms > 0:
        shift = min(lag_ms, sync["max_trim_ms"])
    else:
        shift = -min(-lag_ms, sync["max_hold_ms"])
    residual = lag_ms - shift
    if abs(residual) > sync["max_residual_ms"]:
        side = "late" if lag_ms > 0 else "early"
        return shift, "FAIL", f"clip is {abs(lag_ms)}ms {side}; {abs(residual)}ms would remain after the fix. Regenerate, or set sync_shift_ms"
    return shift, "OK", ("trim head" if shift > 0 else "hold first frame") + f" {abs(shift)}ms"


def norm_words(text: str) -> list[str]:
    """Lowercase word list; spelled-out letters (T-R-A, T.R.A.) collapse to one token."""
    return re.findall(r"[a-z0-9']+", text.lower().replace("-", "").replace(".", ""))


def expected_words(lines: list[dict], t0: float, t1: float) -> list[str]:
    """Lyric words that fall inside [t0, t1).

    Taken from the beatmap `lines` (the lyrics you verified), not from its raw Whisper `words`.
    A line that crosses a cut contributes the share of its words that fits, assuming even spacing.
    """
    out = []
    for ln in lines:
        toks = norm_words(ln["text"])
        if not toks or ln["t1"] <= t0 or ln["t0"] >= t1:
            continue
        step = (ln["t1"] - ln["t0"]) / len(toks)
        out += [tok for i, tok in enumerate(toks) if t0 <= ln["t0"] + (i + 0.5) * step < t1]
    return out


def word_recall(expected: list[str], heard: list[str]) -> float:
    if not expected:
        return 1.0
    want, got = Counter(expected), Counter(heard)
    return sum(min(n, got[w]) for w, n in want.items()) / len(expected)


def load_whisper(model_size: str):
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        return None
    try:
        import torch

        cuda = torch.cuda.is_available()
    except ImportError:
        cuda = False
    try:
        return WhisperModel(model_size, device="cuda" if cuda else "cpu", compute_type="float16" if cuda else "int8")
    except Exception:
        return WhisperModel(model_size, device="cpu", compute_type="int8")


def transcribe_clip(model, clip_mp4: Path, language: str) -> list[str]:
    """Words Whisper hears in a clip. No lyric hint is passed: a hint would make it echo the expected words."""
    raw = subprocess.check_output(
        ["ffmpeg", "-loglevel", "error", "-i", str(clip_mp4), "-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "-"]
    )
    segments, _ = model.transcribe(np.frombuffer(raw, dtype=np.float32), language=language, vad_filter=False)
    return norm_words(" ".join(seg.text for seg in segments))


def audit(proj_dir: Path, cfg: dict, shots: list[dict], check_words: bool, whisper_model: str) -> dict:
    """Run every gate check. Returns the report; report["ok"] is False when any shot FAILs."""
    sync = {**SYNC_DEFAULTS, **cfg.get("sync", {})}
    music = is_music_video(cfg)
    silent = set(cfg.get("silent_clips", []))
    overrides = cfg.get("sync_shift_ms", {})
    report: dict = {"project": cfg.get("name", proj_dir.name), "mode": "music_video" if music else "narrative", "shots": []}

    missing = [s for s in shots if not clip_path(proj_dir, cfg, s).is_file()]
    if missing:
        for s in missing:
            c = clip_path(proj_dir, cfg, s)
            pending = c.with_suffix(".job.json").is_file()
            note = "job still in flight: re-run the generator to resume it" if pending else "clip missing"
            report["shots"].append({"shot": shot_id(s), "status": "FAIL", "notes": [note]})
            print(f"  FAIL {shot_id(s)}: {note} ({c.name})", flush=True)
        report.update(ok=False, timeline_problems=[], duration_s=None)
        return report

    windows = shot_windows(proj_dir, cfg, shots)
    report["timeline_problems"] = check_timeline(shots, windows)
    report["duration_s"] = round(windows[-1][1], 3) if windows else 0.0
    for p in report["timeline_problems"]:
        print(f"  FAIL timeline: {p}", flush=True)

    bm = json.loads((proj_dir / cfg["beatmap"]).read_text(encoding="utf-8")) if music and cfg.get("beatmap") else {}
    vocals_wav = proj_dir / cfg["vocals_stem"] if music and cfg.get("vocals_stem") else None
    whisper = None
    words_note = None
    if check_words and music and bm.get("lines"):
        whisper = load_whisper(whisper_model)
        if whisper is None:
            words_note = "faster-whisper is not installed: sung-word check skipped"
            print(f"  WARN {words_note}", flush=True)
    report["words_check"] = "on" if whisper is not None else (words_note or "off")

    for shot, (t0, t1) in zip(shots, windows):
        sid = shot_id(shot)
        clip = clip_path(proj_dir, cfg, shot)
        clip_s = probe_duration_s(clip)
        row: dict = {"shot": sid, "t0": round(t0, 3), "t1": round(t1, 3), "clip_s": round(clip_s, 3), "shift_ms": 0, "status": "OK", "notes": []}

        def flag(status: str, note: str) -> None:
            if note:
                row["notes"].append(note)
            rank = {"OK": 0, "WARN": 1, "FAIL": 2}
            if rank[status] > rank[row["status"]]:
                row["status"] = status

        singing = music and shot.get("audio_mode") == "vocals" and sid not in silent
        if singing and vocals_wav is not None and has_audio_stream(clip):
            r0, rb, lag_ms = measure_10ms_lag(clip, vocals_wav, t0, t1 - t0)
            shift, status, note = plan_shift(r0, rb, lag_ms, sync, overrides.get(sid))
            row.update(corr0=r0, best_corr=rb, lag_ms=lag_ms, shift_ms=shift)
            flag(status, note)
            if whisper is not None:
                expected = expected_words(bm["lines"], t0, t1)
                if expected:
                    heard = transcribe_clip(whisper, clip, cfg.get("language", "en"))
                    row["word_recall"] = round(word_recall(expected, heard), 2)
                    if row["word_recall"] < sync["min_word_recall"]:
                        # Whisper on sung vocals is noisy, so a low score is a prompt to listen;
                        # only a score under half the threshold is treated as certainly wrong words.
                        level = "FAIL" if row["word_recall"] < sync["min_word_recall"] / 2 else "WARN"
                        flag(level, f"only {row['word_recall']:.0%} of the lyric words are heard in the clip (expected: {' '.join(expected)}); check by ear")
        elif singing:
            flag("WARN", "singing shot but the clip has no audio track: lip-sync cannot be measured")
        elif sid in overrides:
            row["shift_ms"] = int(overrides[sid])

        head = float(shot.get("in", 0.0)) + max(0, row["shift_ms"]) / 1000.0
        hold = max(0, -row["shift_ms"]) / 1000.0
        short_by = (t1 - t0) - hold - (clip_s - head)
        row["short_by_s"] = round(max(0.0, short_by), 3)
        if short_by * 1000.0 > sync["max_tail_freeze_ms"]:
            flag("FAIL", f"clip is {short_by:.2f}s shorter than its {t1 - t0:.2f}s window: the last frame would freeze")

        report["shots"].append(row)
        lag_txt = f" lag={row['lag_ms']:+4d}ms best={row['best_corr']:.2f} shift={row['shift_ms']:+4d}ms" if "lag_ms" in row else ""
        rec_txt = f" words={row['word_recall']:.0%}" if "word_recall" in row else ""
        print(f"  {row['status']:4} {sid} ({t0:6.2f}..{t1:6.2f}s){lag_txt}{rec_txt}" + (f" | {'; '.join(row['notes'])}" if row["notes"] else ""), flush=True)

    report["ok"] = not report["timeline_problems"] and all(r["status"] != "FAIL" for r in report["shots"])
    return report


def load_frames_rgb(mp4: Path, w: int, h: int, fps: float, trim_start_s: float, hold_frames: int, target_n: int) -> np.ndarray:
    """`target_n` frames of a clip: optional head trim, optional first-frame hold, last frame repeated if short."""
    cmd = ["ffmpeg", "-loglevel", "error"]
    if trim_start_s > 0.004:
        cmd += ["-ss", f"{trim_start_s:.4f}"]
    cmd += ["-i", str(mp4), "-vf", f"fps={fps:.6f},scale={w}:{h}:flags=lanczos", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = subprocess.check_output(cmd)
    fsize = w * h * 3
    got = len(raw) // fsize
    arr = np.frombuffer(raw[: got * fsize], dtype=np.uint8).reshape(got, h, w, 3)
    if hold_frames > 0:
        arr = np.concatenate([np.repeat(arr[:1], hold_frames, axis=0), arr], axis=0)
    if len(arr) >= target_n:
        return arr[:target_n].copy()
    return np.concatenate([arr, np.repeat(arr[-1:], target_n - len(arr), axis=0)], axis=0)


def load_font(size: int, path: str | None = None) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype(path or DEFAULT_FONT, size)
    except OSError:
        return ImageFont.load_default(size=size)


def fx_for(cfg: dict, sid: str) -> dict:
    """Beat-reactive effect amounts for a shot: the first `beat_fx.groups` entry listing it, else `default`."""
    bf = cfg.get("beat_fx") or {}
    fx = {"zoom": 0.0, "shake": 0.0, "bloom": 0.0, "subtitle_color": None, **bf.get("default", {})}
    for group in bf.get("groups", []):
        if sid in group.get("shots", []):
            fx.update({k: group[k] for k in ("zoom", "shake", "bloom", "subtitle_color") if k in group})
            break
    return fx


def beat_envelope(t: float, beats: list[float]) -> tuple[float, int]:
    """Kick envelope at time t: 18ms attack before the beat, 110ms exponential decay after."""
    env, b_idx = 0.0, 0
    for idx_b, bt in enumerate(beats):
        dt = t - bt
        if -0.018 <= dt < 0.0:
            v = 1.0 + dt / 0.018
        elif 0.0 <= dt <= 0.30:
            v = math.exp(-dt / 0.11)
        else:
            continue
        if v > env:
            env, b_idx = v, idx_b
    return env, b_idx


def render_crt_snapoff_frames(last_rgb: np.ndarray, n_frames: int, fps: float, font_cursor: ImageFont.ImageFont) -> list[bytes]:
    """Outro `crt_snapoff`: the picture collapses to a line, a dot, then a blinking `> _` prompt."""
    h, w, _ = last_rgb.shape
    out = []
    for k in range(n_frames):
        t = k / fps
        if t < 0.28:
            p = t / 0.28
            bh = max(3, int(round(h * ((1.0 - p) ** 2.4))))
            im = Image.fromarray(last_rgb).resize((w, bh), Image.Resampling.BILINEAR)
            arr = np.asarray(im, dtype=np.float32)
            arr = np.clip(arr * (1.0 + 1.8 * p) + np.array([15, 70, 35]) * p, 0, 255).astype(np.uint8)
            canvas = np.zeros((h, w, 3), dtype=np.uint8)
            y0 = (h - bh) // 2
            canvas[y0 : y0 + bh, :, :] = arr
            out.append(canvas.tobytes())
        elif t < 0.46:
            p = (t - 0.28) / 0.18
            bw = max(8, int(round(w * ((1.0 - p) ** 2.0))))
            bh = max(4, int(round(6 * (1.0 - 0.3 * p))))
            canvas = np.zeros((h, w, 3), dtype=np.uint8)
            y0, x0 = (h - bh) // 2, (w - bw) // 2
            canvas[y0 : y0 + bh, x0 : x0 + bw, :] = [190, 255, 220]
            out.append(canvas.tobytes())
        elif t < 0.68:
            val = max(0.0, 1.0 - (t - 0.46) / 0.22)
            canvas = np.zeros((h, w, 3), dtype=np.uint8)
            cy, cx = h // 2, w // 2
            canvas[cy - 3 : cy + 4, cx - 5 : cx + 6, :] = [int(180 * val), int(255 * val), int(210 * val)]
            out.append(canvas.tobytes())
        else:
            im = Image.new("RGB", (w, h), (0, 0, 0))
            draw = ImageDraw.Draw(im)
            txt = "> _" if int((t - 0.68) * 2.2) % 2 == 0 else ">  "
            bb = draw.textbbox((0, 0), "> _", font=font_cursor)
            tw, th = bb[2] - bb[0], bb[3] - bb[1]
            draw.text(((w - tw) // 2, (h - th) // 2), txt, fill=(68, 240, 148), font=font_cursor)
            out.append(im.tobytes())
    return out


def build_dialogue_track(proj_dir: Path, cfg: dict, shots: list[dict], windows: list[tuple[float, float]], out_wav: Path, sr: int = 48000) -> None:
    """Narrative soundtrack: each clip's own audio, cut to its window and laid end to end."""
    total = int(round(windows[-1][1] * sr))
    track = np.zeros((total, 2), dtype=np.float32)
    for shot, (t0, t1) in zip(shots, windows):
        clip = clip_path(proj_dir, cfg, shot)
        if not has_audio_stream(clip):
            continue
        raw = subprocess.check_output(
            [
                "ffmpeg", "-loglevel", "error", "-ss", f"{float(shot.get('in', 0.0)):.4f}", "-t", f"{t1 - t0:.4f}",
                "-i", str(clip), "-vn", "-ac", "2", "-ar", str(sr), "-f", "f32le", "-",
            ]
        )
        seg = np.frombuffer(raw, dtype=np.float32).reshape(-1, 2)
        i0 = int(round(t0 * sr))
        n = min(len(seg), int(round(t1 * sr)) - i0, total - i0)
        track[i0 : i0 + n] = seg[:n]
    sf.write(str(out_wav), track, sr)


def render(proj_dir: Path, cfg: dict, shots: list[dict], report: dict, out_path: Path) -> None:
    music = is_music_video(cfg)
    fps = float(cfg.get("fps", 24.0))
    w, h = int(cfg.get("width", 1280)), int(cfg.get("height", 720))
    windows = shot_windows(proj_dir, cfg, shots)
    shifts = {r["shot"]: r.get("shift_ms", 0) for r in report["shots"]}

    bm = json.loads((proj_dir / cfg["beatmap"]).read_text(encoding="utf-8")) if music and cfg.get("beatmap") else {}
    beats_all, lines_all = bm.get("beats", []), bm.get("lines", [])
    sub_cfg = cfg.get("subtitles") or None
    if sub_cfg is True:
        sub_cfg = {}
    font_sub = load_font(int(sub_cfg.get("size", 28)), sub_cfg.get("font")) if sub_cfg is not None else None
    sub_prefix = sub_cfg.get("prefix", "") if sub_cfg is not None else ""
    sub_color = tuple(sub_cfg.get("color", [255, 255, 255])) if sub_cfg is not None else None
    flash_frames: dict[str, list[float]] = cfg.get("flash_frames", {})
    outro = cfg.get("outro") or {}

    with tempfile.TemporaryDirectory(prefix="asm_") as td:
        if music:
            audio_in = proj_dir / cfg["audio"]
        else:
            audio_in = Path(td) / "dialogue.wav"
            build_dialogue_track(proj_dir, cfg, shots, windows, audio_in)

        proc = subprocess.Popen(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", f"{fps:.6f}", "-i", "-",
                "-i", str(audio_in),
                "-map", "0:v:0", "-map", "1:a:0",
                "-c:v", "libx264", "-preset", "medium", "-crf", "15", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "256k", "-shortest", "-movflags", "+faststart",
                str(out_path),
            ],
            stdin=subprocess.PIPE,
        )
        assert proc.stdin is not None

        global_frame = 0
        last_frame_rgb = None
        for shot, (t0, t1) in zip(shots, windows):
            sid = shot_id(shot)
            f_start, f_end = int(round(t0 * fps)), int(round(t1 * fps))
            assert global_frame == f_start, f"FRAME DRIFT at {sid}: {global_frame} != {f_start}"
            n_f = f_end - f_start
            shift_ms = shifts.get(sid, 0)
            trim_s = float(shot.get("in", 0.0)) + max(0, shift_ms) / 1000.0
            hold_f = int(round(max(0, -shift_ms) / 1000.0 * fps))
            frames = load_frames_rgb(clip_path(proj_dir, cfg, shot), w, h, fps, trim_s, hold_f, n_f)

            fx = fx_for(cfg, sid)
            zoom_amp, shake_px, bloom_amp = float(fx["zoom"]), float(fx["shake"]), float(fx["bloom"])
            reactive = bool(beats_all) and (zoom_amp > 0.0 or shake_px > 0.0 or bloom_amp > 0.0)

            for k in range(n_f):
                t = (f_start + k) / fps
                env, b_idx = beat_envelope(t, beats_all) if reactive else (0.0, 0)

                img = Image.fromarray(frames[k])
                if zoom_amp > 0.0 or shake_px > 0.0:
                    scale = 1.0 + zoom_amp * env
                    dx = shake_px * env * (1.0 if b_idx % 2 == 0 else -1.0) * math.sin(global_frame * 1.9)
                    dy = shake_px * 0.65 * env * math.cos(global_frame * 2.3)
                    if scale > 1.0004 or abs(dx) > 0.1 or abs(dy) > 0.1:
                        cw, ch = w / scale, h / scale
                        x0 = max(0.0, min(w - cw, (w - cw) * 0.5 + dx))
                        y0 = max(0.0, min(h - ch, (h - ch) * 0.5 + dy))
                        img = img.crop((x0, y0, x0 + cw, y0 + ch)).resize((w, h), Image.Resampling.BICUBIC)

                arr = np.asarray(img, dtype=np.float32)
                if bloom_amp > 0.001 and env > 0.02:
                    lum = 0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]
                    hi = np.clip((lum - 85.0) / 140.0, 0.0, 1.0)[:, :, None]
                    arr = np.clip(arr * (1.0 + bloom_amp * env * (0.28 + 1.3 * hi)), 0.0, 255.0)

                if sid in flash_frames and k < 3:
                    f_amt = [0.38, 0.20, 0.08][k]
                    arr = np.clip(arr * (1.0 - f_amt) + np.array(flash_frames[sid], dtype=np.float32) * f_amt, 0.0, 255.0)

                rgb_u8 = arr.astype(np.uint8)
                frame_img = Image.fromarray(rgb_u8)
                if font_sub is not None:
                    active_ln = next((ln["text"] for ln in lines_all if ln["t0"] <= t <= ln["t1"]), None)
                    if active_ln:
                        txt = f"{sub_prefix}{active_ln}"
                        draw = ImageDraw.Draw(frame_img, "RGBA")
                        bb = draw.textbbox((0, 0), txt, font=font_sub)
                        tw, th = bb[2] - bb[0], bb[3] - bb[1]
                        px, py = (w - tw) // 2, h - th - 30
                        draw.rounded_rectangle([px - 18, py - 9, px + tw + 18, py + th + 10], radius=7, fill=(4, 10, 14, 172))
                        col = tuple(fx["subtitle_color"]) if fx["subtitle_color"] else sub_color
                        draw.text((px, py), txt, fill=(*col[:3], 242), font=font_sub)

                last_frame_rgb = rgb_u8
                proc.stdin.write(frame_img.tobytes())
                global_frame += 1

        if outro.get("type") == "crt_snapoff" and last_frame_rgb is not None:
            song_frames = int(round(float(bm.get("duration", windows[-1][1])) * fps))
            tail_frames = max(24, song_frames - global_frame + 6)
            for fbytes in render_crt_snapoff_frames(last_frame_rgb, tail_frames, fps, load_font(52, (sub_cfg or {}).get("font"))):
                proc.stdin.write(fbytes)
                global_frame += 1
        elif outro.get("type"):
            raise SystemExit(f"Unknown outro type: {outro['type']} (known: crt_snapoff)")

        proc.stdin.close()
        if proc.wait() != 0:
            raise SystemExit("ffmpeg failed while encoding the master")


def main() -> int:
    ap = argparse.ArgumentParser(description="Gate and assemble a project from project.json.")
    ap.add_argument("--project", required=True, help="Path to project directory containing project.json")
    ap.add_argument("--check", action="store_true", help="Run the gate only; exit 1 on any FAIL, encode nothing")
    ap.add_argument("--strict", action="store_true", help="Treat WARN as FAIL")
    ap.add_argument("--no-words", action="store_true", help="Skip the faster-whisper sung-word check")
    ap.add_argument("--whisper-model", default="medium", help="faster-whisper model for the word check (smaller models mishear sung vocals)")
    ap.add_argument("--force", action="store_true", help="Render even though the gate fails")
    ap.add_argument("--upscale-1080p", action="store_true", help="Also produce 1080p Lanczos + subtle 35mm grain release master")
    ap.add_argument("--out-name", default=None, help="Override output basename (defaults to project.json output_name)")
    args = ap.parse_args()

    proj_dir, cfg, shots = load_project(args.project)
    renders_dir = proj_dir / cfg.get("renders_dir", "renders")
    renders_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== GATE: {cfg.get('name', proj_dir.name)} ({len(shots)} shots) ===", flush=True)
    report = audit(proj_dir, cfg, shots, check_words=not args.no_words, whisper_model=args.whisper_model)
    counts = Counter(r["status"] for r in report["shots"])
    if args.strict and counts["WARN"]:
        report["ok"] = False
    (renders_dir / "check_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    verdict = "PASS" if report["ok"] else "FAIL"
    print(f"[gate] {verdict}: {counts['OK']} ok, {counts['WARN']} warn, {counts['FAIL']} fail"
          f"{', timeline broken' if report['timeline_problems'] else ''} -> {renders_dir / 'check_report.json'}", flush=True)

    if args.check:
        return 0 if report["ok"] else 1
    if not report["ok"] and not args.force:
        print("[gate] Not rendering. Fix the FAIL rows above, or pass --force to render anyway.", file=sys.stderr)
        return 1

    h = int(cfg.get("height", 720))
    out_base = args.out_name or cfg.get("output_name", proj_dir.name)
    out_native = renders_dir / f"{out_base}_{h}p.mp4"
    render(proj_dir, cfg, shots, report, out_native)
    print(f"[done] Native master written: {out_native}", flush=True)

    if args.upscale_1080p:
        out_1080 = renders_dir / f"{out_base}_1080p_master.mp4"
        print(f"[master] Upscaling to 1080p + subtle 35mm grain -> {out_1080}", flush=True)
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-i", str(out_native),
                "-vf", "scale=1920:1080:flags=lanczos,unsharp=3:3:0.35:3:3:0.0,noise=alls=3:allf=t",
                "-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p",
                "-c:a", "copy", "-movflags", "+faststart",
                str(out_1080),
            ],
            check=True,
        )
        print(f"[done] 1080p master written: {out_1080}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
