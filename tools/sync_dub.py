#!/usr/bin/env python3
"""
Cinema-grade video-to-video lip-sync dubbing via Sync.so (`lipsync-2-pro` / `sync-3`).
Use this when you already have a great moving video (from Gemini Omni 1.2 Flash or a real camera)
and want to lock the actor's mouth/jaw/teeth to an exact vocal track.

Auth:
  Set SYNC_API_KEY in your environment or `.env` file (`SYNC_API_KEY=sk-...`).

Example:
  .venv/bin/python tools/sync_dub.py \
    --video-url https://.../clip.mp4 \
    --audio-url https://.../vocal.wav \
    --model lipsync-2-pro --out projects/<slug>/clips_720p/c01_synced.mp4
"""

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

SYNC_API = "https://api.sync.so/v2"


def resolve_sync_key() -> str | None:
    key = os.environ.get("SYNC_API_KEY")
    if key:
        return key.strip()
    env_file = Path(".env")
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("SYNC_API_KEY=") and not line.startswith("#"):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return None


def http_json(method: str, url: str, api_key: str, payload: dict | None = None) -> dict:
    headers = {
        "x-api-key": api_key,
        "Content-Type": "application/json",
        "User-Agent": "video-pipeline-sync/1.0",
    }
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"Sync.so HTTP {e.code}: {body[:600]}") from e


def main() -> int:
    parser = argparse.ArgumentParser(description="Dub an existing video clip to an audio track using Sync.so")
    parser.add_argument("--video-url", required=True, help="Public HTTPS URL of source video clip")
    parser.add_argument("--audio-url", required=True, help="Public HTTPS URL of target vocal audio slice")
    parser.add_argument("--model", default="sync-3", help="Sync.so model (sync-3 [default], lipsync-2-pro, lipsync-2)")
    parser.add_argument("--sync-mode", default="cut_off", choices=["cut_off", "loop", "bounce", "silence", "remap"])
    parser.add_argument("--out", type=Path, required=True, help="Where the dubbed MP4 is saved")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    payload = {
        "model": args.model,
        "input": [
            {"type": "video", "url": args.video_url},
            {"type": "audio", "url": args.audio_url},
        ],
        "options": {"sync_mode": args.sync_mode},
    }

    if args.dry_run:
        print(json.dumps({"endpoint": f"{SYNC_API}/generate", "payload": payload}, indent=2))
        return 0

    api_key = resolve_sync_key()
    if not api_key:
        print("Error: SYNC_API_KEY not set. Export it or add SYNC_API_KEY=... to .env", file=sys.stderr)
        return 1

    job = http_json("POST", f"{SYNC_API}/generate", api_key, payload)
    job_id = job["id"]
    print(f"Submitted Sync.so job {job_id} ({args.model})...", flush=True)

    while True:
        status = str(job.get("status", "")).upper()
        if status == "COMPLETED":
            break
        if status in ("FAILED", "REJECTED", "CANCELLED"):
            raise RuntimeError(f"Sync.so job {job_id} failed: {json.dumps(job)[:500]}")
        time.sleep(6)
        job = http_json("GET", f"{SYNC_API}/generate/{job_id}", api_key)

    out_url = job.get("outputUrl") or job.get("output_url")
    if not out_url:
        raise RuntimeError(f"Sync.so completed without outputUrl: {job}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(out_url, args.out)
    print(f"Saved dubbed clip -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
