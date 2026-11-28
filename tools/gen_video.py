#!/usr/bin/env python3
"""
Generate moving video clips with Gemini Omni 1.2 Flash (gemini-omni-1.2-flash)
via the official google-genai Interactions API.

Supports:
  - First-frame image-to-video (3s-15s)
  - First + last frame keyframe interpolation (3s-10s)
  - Reference-to-video (up to 6 reference images)
  - Batch execution directly from shots.json (`clips` list) with concurrency

Examples:
  # Single clip from a still plate
  .venv/bin/python tools/gen_video.py --prompt "Slow push in, fog drifts across wet concrete. Single continuous shot, no cuts." --first-frame projects/<slug>/plates/hall_ws.png --duration 6 --out projects/<slug>/clips_720p/c01.mp4

  # Batch from shots.json
  .venv/bin/python tools/gen_video.py --shots shots.json --out-dir projects/<slug>/clips_720p --plates-dir projects/<slug>/plates
"""

import argparse
import base64
import json
import mimetypes
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from google import genai

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _gemini_auth import make_client

DEFAULT_MODEL = "gemini-omni-1.2-flash"


def upload_and_wait(client: genai.Client, path: Path) -> tuple[str, str]:
    mime, _ = mimetypes.guess_type(str(path))
    if not mime:
        mime = "image/png"
    uploaded = client.files.upload(file=str(path))
    while getattr(uploaded.state, "name", str(uploaded.state)) == "PROCESSING":
        time.sleep(2)
        uploaded = client.files.get(name=uploaded.name)
    state = getattr(uploaded.state, "name", str(uploaded.state))
    if state != "ACTIVE":
        raise RuntimeError(f"File upload failed for {path}: state={state}")
    return uploaded.uri, uploaded.mime_type or mime


def save_video_from_interaction(client: genai.Client, interaction, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    vid = getattr(interaction, "output_video", None)
    if vid is not None:
        if getattr(vid, "data", None):
            raw = base64.b64decode(vid.data) if isinstance(vid.data, str) else vid.data
            out_path.write_bytes(raw)
            return out_path
        if getattr(vid, "uri", None):
            data = client.files.download(file=vid.uri)
            out_path.write_bytes(data)
            return out_path

    # Fallback: scan steps for video content
    for step in getattr(interaction, "steps", []) or []:
        for part in getattr(step, "content", []) or []:
            if getattr(part, "type", None) == "video":
                if getattr(part, "data", None):
                    raw = base64.b64decode(part.data) if isinstance(part.data, str) else part.data
                    out_path.write_bytes(raw)
                    return out_path
                if getattr(part, "uri", None):
                    data = client.files.download(file=part.uri)
                    out_path.write_bytes(data)
                    return out_path

    raise RuntimeError(f"No video output returned (interaction_id={interaction.id}, status={interaction.status})")


def generate_clip(
    prompt: str,
    out_path: Path,
    first_frame: Path | None = None,
    last_frame: Path | None = None,
    ref_images: list[Path] | None = None,
    duration: int = 6,
    resolution: str = "720p",
    aspect_ratio: str = "16:9",
    model: str = DEFAULT_MODEL,
    timeout_s: int = 600,
    overwrite: bool = False,
) -> dict:
    if out_path.exists() and not overwrite:
        return {"path": str(out_path), "status": "skipped_exists"}

    if last_frame and not first_frame:
        raise ValueError("--last-frame requires --first-frame")
    max_d = 10 if last_frame else 15
    if not (3 <= duration <= max_d):
        raise ValueError(f"Duration must be 3..{max_d}s (got {duration}s)")

    client = make_client(timeout_s=timeout_s, api_version="v1beta")
    content: list[dict] = []
    prefix_instructions: list[str] = []

    if first_frame and last_frame:
        u1, m1 = upload_and_wait(client, first_frame)
        u2, m2 = upload_and_wait(client, last_frame)
        content.append({"type": "image", "uri": u1, "mime_type": m1})
        content.append({"type": "image", "uri": u2, "mime_type": m2})
        prefix_instructions.append(
            "Use the first image as the starting frame and the second image as the final frame."
        )
    elif first_frame:
        u1, m1 = upload_and_wait(client, first_frame)
        content.append({"type": "image", "uri": u1, "mime_type": m1})
        prefix_instructions.append("Use the first image as the starting frame.")

    for img_path in (ref_images or [])[:6]:
        u, m = upload_and_wait(client, img_path)
        content.append({"type": "image", "uri": u, "mime_type": m})

    full_prompt = " ".join(prefix_instructions + [prompt]).strip()
    content.append({"type": "text", "text": full_prompt})

    interaction = client.interactions.create(
        model=model,
        input=content if len(content) > 1 else full_prompt,
        response_format={
            "type": "video",
            "aspect_ratio": aspect_ratio,
            "resolution": resolution,
            "duration": f"{duration}s",
        },
    )

    save_video_from_interaction(client, interaction, out_path)
    meta = {
        "interaction_id": interaction.id,
        "model": model,
        "prompt": full_prompt,
        "first_frame": str(first_frame) if first_frame else None,
        "last_frame": str(last_frame) if last_frame else None,
        "ref_images": [str(p) for p in (ref_images or [])],
        "duration": duration,
        "resolution": resolution,
        "aspect_ratio": aspect_ratio,
        "path": str(out_path),
        "status": "generated",
    }
    out_path.with_suffix(".gen.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate moving video clips with Gemini Omni 1.2 Flash")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prompt", help="Single clip motion prompt")
    mode.add_argument("--shots", type=Path, help="Path to shots.json (reads top-level 'clips' list)")
    parser.add_argument("--first-frame", type=Path, default=None)
    parser.add_argument("--last-frame", type=Path, default=None)
    parser.add_argument("--ref", action="append", type=Path, default=[], help="Reference image (up to 6)")
    parser.add_argument("--duration", type=int, default=6, help="Clip duration in seconds (3..15, or 3..10 w/ last-frame)")
    parser.add_argument("--resolution", default="720p", choices=["360p", "720p", "1080p", "4k"])
    parser.add_argument("--aspect-ratio", default="16:9", choices=["16:9", "9:16"])
    parser.add_argument("--out", type=Path, default=None, help="Output MP4 (required in single mode)")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory (required in batch mode)")
    parser.add_argument("--plates-dir", type=Path, default=None, help="Where batch plate ids resolve to <id>.png")
    parser.add_argument("--concurrency", type=int, default=3)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--only", nargs="*", default=None, help="Filter specific clip IDs in batch mode")
    args = parser.parse_args()
    if args.prompt and args.out is None:
        parser.error("--out is required with --prompt")
    if args.shots and args.out_dir is None:
        parser.error("--out-dir is required with --shots")

    if args.prompt:
        res = generate_clip(
            prompt=args.prompt,
            out_path=args.out,
            first_frame=args.first_frame,
            last_frame=args.last_frame,
            ref_images=args.ref,
            duration=args.duration,
            resolution=args.resolution,
            aspect_ratio=args.aspect_ratio,
            overwrite=args.overwrite,
        )
        print(json.dumps(res, indent=2))
        return 0

    data = json.loads(args.shots.read_text(encoding="utf-8"))
    all_clips = data.get("clips", [])
    clips = [c for c in all_clips if c.get("provider", "gemini") == "gemini"]
    skipped_other = len(all_clips) - len(clips)
    if skipped_other:
        print(f"Skipping {skipped_other} non-Gemini clip(s) (run tools/gen_seedance.py for provider=='seedance').", flush=True)
    if args.only:
        only_set = set(args.only)
        clips = [c for c in clips if c["clip"] in only_set]

    if not clips:
        print("No matching clips found in shots.json.")
        return 0

    print(f"Generating {len(clips)} clips with {DEFAULT_MODEL} (concurrency={args.concurrency})...", flush=True)
    failures = 0

    def resolve_img(val: str | None) -> Path | None:
        if not val:
            return None
        p = Path(val)
        if p.exists():
            return p
        if args.plates_dir is None:
            return p
        candidate = args.plates_dir / f"{val}.png"
        return candidate if candidate.exists() else p

    def run_one(cfg: dict) -> dict:
        cid = cfg["clip"]
        ff = resolve_img(cfg.get("first_frame") or cfg.get("plate"))
        lf = resolve_img(cfg.get("last_frame"))
        refs = [r for r in (resolve_img(x) for x in cfg.get("refs", [])) if r and r.exists()]
        return generate_clip(
            prompt=cfg["prompt"],
            out_path=args.out_dir / f"{cid}.mp4",
            first_frame=ff,
            last_frame=lf,
            ref_images=refs,
            duration=int(cfg.get("duration", args.duration)),
            resolution=cfg.get("resolution", args.resolution),
            aspect_ratio=cfg.get("aspect_ratio", args.aspect_ratio),
            overwrite=args.overwrite,
        )

    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futs = {pool.submit(run_one, c): c["clip"] for c in clips}
        for fut in as_completed(futs):
            cid = futs[fut]
            try:
                res = fut.result()
                print(f"  [OK] {cid}: {res['status']} -> {res['path']}", flush=True)
            except Exception as exc:
                failures += 1
                print(f"  [ERR] {cid}: {exc}", file=sys.stderr, flush=True)

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
