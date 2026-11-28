"""
The project contract shared by the pipeline tools: where `project.json` points, what a shot is,
and when each shot plays. Kept in one place so the generator and the assembler cannot disagree.

Two kinds of project:
  * music video  - `project.json` names an `audio` master. Shots carry `time` ("m:ss.s-m:ss.s")
                   and must tile the song with no gap.
  * narrative    - no `audio` master. Shots play back to back; each lasts its `duration`, else the
                   blockout length its clip was generated from, else the clip's own length.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_project(project: str | Path) -> tuple[Path, dict, list[dict]]:
    """Return (project dir, project.json, shot list)."""
    proj_dir = Path(project).resolve()
    cfg_path = proj_dir / "project.json"
    if not cfg_path.is_file():
        raise SystemExit(f"No project.json in {proj_dir}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    shots_path = proj_dir / cfg["shots_meta"]
    if not shots_path.is_file():
        raise SystemExit(f"Shot list not found: {shots_path}")
    shots = json.loads(shots_path.read_text(encoding="utf-8"))
    ids = [shot_id(s) for s in shots]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        raise SystemExit(f"Duplicate shot ids in {shots_path.name}: {', '.join(dupes)}")
    return proj_dir, cfg, shots


def is_music_video(cfg: dict) -> bool:
    return bool(cfg.get("audio"))


def shot_id(shot: dict) -> str:
    return shot.get("id") or shot["plate"]


def clip_path(proj_dir: Path, cfg: dict, shot: dict) -> Path:
    return proj_dir / cfg["clips_dir"] / f"{shot_id(shot)}_raw.mp4"


def stem_path(proj_dir: Path, cfg: dict, name: str) -> Path:
    """A Demucs stem by name (vocals, drums, no_vocals, bass, other), next to the vocal stem."""
    return (proj_dir / cfg["vocals_stem"]).parent / f"{name}.wav"


def to_sec(ts) -> float:
    if isinstance(ts, (int, float)):
        return float(ts)
    m, s = str(ts).split(":")
    return int(m) * 60 + float(s)


def probe_duration_s(media_path: Path) -> float:
    out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(media_path)],
        text=True,
    ).strip()
    return float(out)


def has_audio_stream(media_path: Path) -> bool:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index", "-of", "csv=p=0", str(media_path)],
        capture_output=True, text=True,
    ).stdout.strip()
    return bool(out)


def clip_recipe(clip: Path) -> dict:
    """The `.gen.json` written next to a generated clip, or {}."""
    p = clip.with_suffix(".gen.json")
    if p.is_file():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}
    return {}


def shot_windows(proj_dir: Path, cfg: dict, shots: list[dict]) -> list[tuple[float, float]]:
    """[t0, t1) of every shot on the final timeline, in seconds."""
    if is_music_video(cfg):
        overrides = cfg.get("cut_overrides", {})
        outro_start = (cfg.get("outro") or {}).get("start_s")
        windows = []
        for i, shot in enumerate(shots):
            sid = shot_id(shot)
            if sid in overrides:
                t0, t1 = (float(v) for v in overrides[sid])
            else:
                a_s, b_s = shot["time"].split("-")
                t0, t1 = to_sec(a_s), to_sec(b_s)
                if i == len(shots) - 1 and outro_start is not None:
                    t1 = float(outro_start)
            windows.append((t0, t1))
        return windows

    windows, t = [], 0.0
    for shot in shots:
        dur = shot.get("duration")
        if dur is None:
            clip = clip_path(proj_dir, cfg, shot)
            if not clip.is_file():
                raise SystemExit(f"Shot {shot_id(shot)} has no `duration` and no clip yet: {clip}")
            dur = clip_recipe(clip).get("ref_video_duration_s") or probe_duration_s(clip)
            dur = float(dur) - float(shot.get("in", 0.0))
        windows.append((t, t + float(dur)))
        t += float(dur)
    return windows


def check_timeline(shots: list[dict], windows: list[tuple[float, float]]) -> list[str]:
    """Gaps, overlaps and empty shots. An empty list means the timeline is contiguous from 0."""
    problems, prev_t1 = [], 0.0
    for shot, (t0, t1) in zip(shots, windows):
        sid = shot_id(shot)
        if abs(t0 - prev_t1) > 1e-4:
            problems.append(f"{sid}: starts at {t0:.3f}s but the previous shot ends at {prev_t1:.3f}s")
        if t1 <= t0:
            problems.append(f"{sid}: empty or negative window {t0:.3f}..{t1:.3f}s")
        prev_t1 = t1
    return problems
