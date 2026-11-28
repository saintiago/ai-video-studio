#!/usr/bin/env python3
"""
Generate every clip of a music-video project from its shot list (Track A).

For each shot that has a `video_prompt`, this builds the audio the model should hear, sends the
plate (+ optional `video_ref` mocap/blockout) to Seedance, and writes
`<clips_dir>/<shot>_raw.mp4` with its `.gen.json` recipe. Finished clips are skipped, jobs that
were in flight when a run died are resumed, and `--max-spend` caps the run.

  # See what would be sent and what it would cost ($0)
  .venv/bin/python tools/gen_clips.py --project projects/<slug> --dry-run

  # Cheap 480p drafts of three shots into clips_480p/
  .venv/bin/python tools/gen_clips.py --project projects/<slug> --draft --only p_s03 p_s05 p_s08 --max-spend 2

  # The full-quality pass
  .venv/bin/python tools/gen_clips.py --project projects/<slug> --max-spend 60

Shot fields used (see WORKFLOW.md for the whole shot schema):
  plate         id of the start frame: plates/<plate>.png  (@Image1)
  time          "m:ss.s-m:ss.s" window in the song
  audio_mode    which stem the model hears: vocals | drums | no_vocals | bass | other
  video_prompt  the Seedance prompt, written against @Image1 / @Audio1 / @Video1
  video_ref     optional motion reference, relative to the project  (@Video1)
  duration      optional whole seconds to request (default: the window, rounded up)
  vocal_gate    optional {"start_s", "end_s", "gain_db"}: hand-set vocal window instead of word gating
Shots listed in project.json `silent_clips` get no audio and `generate_audio: false`.
"""
from __future__ import annotations

import argparse
import math
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import json
import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gate_vocals import build_gate_mask  # noqa: E402
from gen_seedance import (  # noqa: E402
    DEFAULT_MODEL,
    DRAFT_MODEL,
    Budget,
    BudgetExceeded,
    EphemeralHttpsHost,
    needs_submit,
    resolve_openrouter_key,
    run_seedance_clip,
    safe_concurrency,
)
from project import is_music_video, load_project, shot_id, shot_windows, stem_path  # noqa: E402

# A window may overhang its clip by this much before a whole extra second is requested
# (the assembler accepts the same amount as a tail freeze).
TAIL_SLACK_S = 0.15


def request_seconds(window_s: float, override: int | None = None) -> int:
    """Whole seconds to ask Seedance for (it bills whole seconds, minimum 4)."""
    if override is not None:
        return int(override)
    whole = math.floor(window_s)
    return max(4, whole if window_s - whole <= TAIL_SLACK_S + 1e-6 else whole + 1)


def gated_vocal_slice(vocals_wav: Path, words: list[dict], t0: float, t1: float, req_s: int, gate: dict | None, out_wav: Path) -> Path:
    """The vocal stem for [t0, t0 + req_s], silenced between words so the model lip-syncs only real singing.

    With `gate`, a single hand-set window (seconds from the shot start) is kept and boosted instead:
    for quiet or spoken lines that word timestamps miss.
    """
    audio, sr = sf.read(str(vocals_wav), dtype="float32")
    i0, n = int(round(t0 * sr)), int(round(req_s * sr))
    chunk = np.zeros((n, audio.shape[1]) if audio.ndim == 2 else n, dtype=np.float32)
    avail = min(n, max(0, len(audio) - i0))
    if avail > 0:
        chunk[:avail] = audio[i0 : i0 + avail]

    if gate:
        a_i, b_i = int(round(gate["start_s"] * sr)), min(n, int(round(gate["end_s"] * sr)))
        mask = np.zeros(n, dtype=np.float32)
        mask[a_i:b_i] = 1.0
        r = min(int(0.025 * sr), max(1, (b_i - a_i) // 6))
        fade = np.linspace(0.0, 1.0, r, dtype=np.float32)
        mask[a_i : a_i + r] *= fade
        mask[b_i - r : b_i] *= fade[::-1]
        gain = 10.0 ** (float(gate.get("gain_db", 0.0)) / 20.0)
    else:
        in_window = [w for w in words if w["t1"] > t0 + 0.04 and w["t0"] < t1 - 0.04]
        mask, _ = build_gate_mask(n, sr, t0, in_window, lead_s=0.04, tail_s=0.06, bridge_gap_s=0.25, ramp_s=0.025)
        gain = 1.0
    gated = np.clip(chunk * (mask[:, None] if chunk.ndim == 2 else mask) * gain, -0.95, 0.95)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav), gated, sr)
    return out_wav


def plan_jobs(proj_dir: Path, cfg: dict, shots: list[dict], out_dir: Path, only: set[str] | None) -> list[dict]:
    windows = shot_windows(proj_dir, cfg, shots)
    silent = set(cfg.get("silent_clips", []))
    jobs = []
    for shot, (t0, t1) in zip(shots, windows):
        sid = shot_id(shot)
        if only is not None and sid not in only:
            continue
        if not shot.get("video_prompt"):
            print(f"  [skip] {sid}: no video_prompt in the shot list", flush=True)
            continue
        plate = proj_dir / "plates" / f"{shot['plate']}.png"
        if not plate.is_file():
            raise SystemExit(f"{sid}: plate not found: {plate}")
        video_ref = proj_dir / shot["video_ref"] if shot.get("video_ref") else None
        if video_ref is not None and not video_ref.is_file():
            raise SystemExit(f"{sid}: video_ref not found: {video_ref}")
        mode = "silent" if sid in silent else shot.get("audio_mode", "silent")
        if mode != "silent" and not stem_path(proj_dir, cfg, mode).is_file():
            raise SystemExit(f"{sid}: stem for audio_mode '{mode}' not found: {stem_path(proj_dir, cfg, mode)}")
        jobs.append({
            "id": sid, "shot": shot, "t0": t0, "t1": t1, "mode": mode, "plate": plate, "video_ref": video_ref,
            "req_s": request_seconds(t1 - t0, shot.get("duration")),
            "out": out_dir / f"{sid}_raw.mp4",
        })
    return jobs


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate all clips of a music-video project from its shot list.")
    ap.add_argument("--project", required=True, help="Path to project directory containing project.json")
    ap.add_argument("--only", nargs="*", default=None, help="Shot ids to generate (default: all)")
    ap.add_argument("--draft", action="store_true", help="Cheap 480p Flash drafts into clips_480p/")
    ap.add_argument("--out-dir", default=None, help="Output directory inside the project (default: project.json clips_dir, or clips_480p with --draft)")
    ap.add_argument("--model", default=None, help=f"Override the model (default: {DEFAULT_MODEL})")
    ap.add_argument("--resolution", default=None, choices=["360p", "480p", "720p", "1080p"])
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--max-spend", type=float, default=None, help="Stop submitting once this many USD are committed in this run")
    ap.add_argument("--max-wait", type=int, default=900, help="Seconds to poll one job before giving up (the job stays resumable)")
    ap.add_argument("--dry-run", action="store_true", help="Print payload summaries and the estimated total, call nothing")
    ap.add_argument("--overwrite", action="store_true", help="Regenerate finished clips and abandon saved in-flight jobs")
    args = ap.parse_args()

    proj_dir, cfg, shots = load_project(args.project)
    if not is_music_video(cfg):
        raise SystemExit("gen_clips.py is for music-video projects (project.json has no `audio`). "
                         "Generate narrative sections with tools/gen_seedance.py --video <blockout>.")
    model = args.model or (DRAFT_MODEL if args.draft else DEFAULT_MODEL)
    resolution = args.resolution or ("480p" if args.draft else "720p")
    out_dir = proj_dir / (args.out_dir or ("clips_480p" if args.draft else cfg["clips_dir"]))
    jobs = plan_jobs(proj_dir, cfg, shots, out_dir, set(args.only) if args.only is not None else None)
    if not jobs:
        print("Nothing to generate.")
        return 0

    bm = json.loads((proj_dir / cfg["beatmap"]).read_text(encoding="utf-8"))
    api_key = resolve_openrouter_key()
    budget = Budget(args.max_spend)
    todo = [j for j in jobs if needs_submit(j["out"], args.overwrite)]
    concurrency = args.concurrency if args.dry_run else safe_concurrency(api_key, args.concurrency)
    print(f"=== {cfg.get('name', proj_dir.name)}: {len(jobs)} shots, {len(todo)} to submit, "
          f"{len(jobs) - len(todo)} finished or resumable | {model} {resolution} | concurrency={concurrency} ===", flush=True)

    results: dict[str, dict] = {}
    failures: list[str] = []
    with tempfile.TemporaryDirectory(prefix="gen_clips_") as td:
        host_ctx = EphemeralHttpsHost(Path(td) / "host") if (todo and not args.dry_run) else None
        if host_ctx:
            host_ctx.root_dir.mkdir()
        host = host_ctx.__enter__() if host_ctx else None
        try:
            def run_one(job: dict) -> dict:
                sid, mode, t0 = job["id"], job["mode"], job["t0"]
                audio, sync_ref, audio_full = None, None, False
                if mode == "vocals" and (args.dry_run or needs_submit(job["out"], args.overwrite)):
                    # Kept in the project (audio/slices/) so the recipe points at the exact audio the model heard.
                    slices = Path(td) if args.dry_run else proj_dir / "audio" / "slices"
                    wav = gated_vocal_slice(
                        stem_path(proj_dir, cfg, "vocals"), bm.get("words", []), t0, job["t1"], job["req_s"],
                        job["shot"].get("vocal_gate"), slices / f"{sid}_vocals_{job['req_s']}s.wav",
                    )
                    audio = wav.with_suffix(".mp3")
                    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav), "-ac", "1", "-ar", "44100",
                                    "-c:a", "libmp3lame", "-b:a", "192k", str(audio)], check=True)
                    wav.unlink()
                    audio_full = True
                elif mode not in ("silent", "vocals"):
                    audio = stem_path(proj_dir, cfg, mode)
                if mode == "vocals":
                    sync_ref = stem_path(proj_dir, cfg, "vocals")

                last_exc: Exception | None = None
                for attempt in range(3):
                    try:
                        return run_seedance_clip(
                            api_key=api_key,
                            prompt=job["shot"]["video_prompt"],
                            plate=job["plate"],
                            out_path=job["out"],
                            audio_source=audio,
                            song_t0=t0,
                            duration=job["req_s"],
                            video_refs=[job["video_ref"]] if job["video_ref"] else [],
                            audio_full=audio_full,
                            seed=None if attempt == 0 else 1000 + attempt * 7919,
                            model=model,
                            resolution=resolution,
                            aspect_ratio=cfg.get("aspect_ratio", "16:9"),
                            verify_sync=mode == "vocals",
                            dry_run=args.dry_run,
                            overwrite=args.overwrite,
                            max_wait_s=args.max_wait,
                            https_host=host,
                            generate_audio=mode != "silent",
                            budget=budget,
                            sync_ref=sync_ref,
                            extra_meta={
                                "shot": sid, "song_window": [round(t0, 3), round(job["t1"], 3)], "audio_mode": mode,
                                "vocal_gate": job["shot"].get("vocal_gate"),
                            },
                        )
                    except RuntimeError as exc:
                        # Seedance sometimes rejects a clean vocal slice as copyrighted audio; a new seed clears it.
                        if "copyright" in str(exc).lower() and attempt < 2 and not isinstance(exc, BudgetExceeded):
                            print(f"  [retry] {sid}: audio-copyright false positive, retrying with a fresh seed", flush=True)
                            last_exc = exc
                            continue
                        raise
                raise last_exc  # pragma: no cover

            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                futs = {pool.submit(run_one, j): j["id"] for j in jobs}
                for fut in as_completed(futs):
                    sid = futs[fut]
                    try:
                        results[sid] = fut.result()
                    except BudgetExceeded as exc:
                        failures.append(sid)
                        print(f"  [budget] {sid}: {exc}", file=sys.stderr, flush=True)
                    except Exception as exc:
                        failures.append(sid)
                        print(f"  [ERR] {sid}: {exc}", file=sys.stderr, flush=True)
        finally:
            if host_ctx:
                host_ctx.__exit__(None, None, None)

    if args.dry_run:
        total = sum(r.get("estimated_cost_usd", 0.0) for r in results.values())
        for j in jobs:
            r = results.get(j["id"], {})
            refs = [x["type"] for x in r.get("payload", {}).get("input_references", [])]
            print(f"  {j['id']}: {j['req_s']}s for a {j['t1'] - j['t0']:.2f}s window | audio={j['mode']} | inputs={refs} | ~${r.get('estimated_cost_usd', 0):.2f}")
        print(f"[dry-run] {len(results)} clips, estimated ~${total:.2f} (already finished clips included)")
        return 1 if failures else 0

    done = [r for r in results.values() if r.get("status") == "generated"]
    print(f"[spend] this run: ${budget.spent:.2f} for {len(done)} new clips; "
          f"{sum(1 for r in results.values() if r.get('status') == 'skipped_exists')} already finished; {len(failures)} failed", flush=True)
    if failures:
        print(f"[failed] {' '.join(sorted(failures))} - re-run the same command: finished clips are skipped and in-flight jobs resume.", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
