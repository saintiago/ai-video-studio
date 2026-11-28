#!/usr/bin/env python3
"""
Generate consistent still plates with Gemini Nano Banana 2.1 (or Nano Banana Pro)
via the google-genai Interactions API.

Supports:
  - Single prompt + optional reference images (up to 14 refs for character/set/style lock)
  - Batch generation directly from shots.json (`plates` array) with parallel workers
  - Full-color output by default (apply halftone/dither/grade in post, never bake gray into plates)

Examples:
  # Single plate with character reference sheet
  .venv/bin/python tools/gen_plates.py --prompt "Wide shot of a wet concrete data-hall catwalk..." --ref projects/<slug>/refs/lead_sheet.png --out projects/<slug>/plates/hall_ws.png

  # Batch all plates from shots.json
  .venv/bin/python tools/gen_plates.py --shots projects/<slug>/config/plates.json --out-dir projects/<slug>/plates --concurrency 4
"""

import argparse
import base64
import json
import mimetypes
import os
import sys
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from google import genai

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _gemini_auth import make_client

DEFAULT_MODEL = "gemini-nano-banana-2.1"
OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_IMAGES_URL = "https://openrouter.ai/api/v1/images"


def generate_plate_openrouter_images(
    prompt: str,
    out_path: Path,
    refs: list[Path] | None = None,
    model: str = "bytedance-seed/seedream-5-5",
    aspect_ratio: str = "16:9",
    image_size: str = "2K",
    overwrite: bool = False,
) -> dict:
    """Generate an unmodified image via OpenRouter POST /api/v1/images (e.g. bytedance-seed/seedream-5-5 for Seedance 2.5)."""
    if out_path.exists() and not overwrite:
        return {"path": str(out_path), "status": "skipped_exists"}

    refs = refs or []
    payload: dict = {
        "model": model,
        "prompt": prompt,
        "aspect_ratio": aspect_ratio,
        "resolution": image_size.upper() if image_size.lower().endswith("k") else image_size,
        "output_format": "png",
        "response_format": "url",
    }
    if refs:
        payload["input_references"] = [
            {
                "type": "image_url",
                "image_url": {"url": str(r) if str(r).startswith("http") else encode_data_uri(r)},
            }
            for r in refs
        ]

    req = urllib.request.Request(
        OPENROUTER_IMAGES_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {load_openrouter_key()}",
            "Content-Type": "application/json",
            "User-Agent": "curl/8.5.0",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"OpenRouter /images HTTP {e.code}: {body[:500]}") from e

    item = (data.get("data") or [{}])[0]
    url = item.get("url")
    b64_json = item.get("b64_json")
    if url:
        dl_req = urllib.request.Request(url, headers={"User-Agent": "curl/8.5.0"})
        with urllib.request.urlopen(dl_req, timeout=120) as r:
            raw = r.read()
    elif b64_json:
        raw = base64.b64decode(b64_json)
    else:
        raise RuntimeError(f"No image returned from OpenRouter /images for {out_path.name}: {str(data)[:400]}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(raw)
    meta = {
        "provider": "seedream",
        "model": model,
        "url": url,
        "prompt": prompt,
        "refs": [str(r) for r in refs],
        "aspect_ratio": aspect_ratio,
        "image_size": image_size,
        "path": str(out_path),
        "status": "generated",
    }
    out_path.with_suffix(".gen.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def load_openrouter_key() -> str:
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if key:
        return key
    env_path = Path(__file__).resolve().parent.parent / ".env"
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == "OPENROUTER_API_KEY":
                return v.strip().strip("\"'")
    raise RuntimeError("OPENROUTER_API_KEY not found in env or .env")


def encode_data_uri(path: Path) -> str:
    mime, _ = mimetypes.guess_type(str(path))
    if not mime:
        mime = "image/png"
    b64 = base64.b64encode(path.read_bytes()).decode("utf-8")
    return f"data:{mime};base64,{b64}"


def generate_plate_openrouter(
    prompt: str,
    out_path: Path,
    refs: list[Path] | None = None,
    model: str = DEFAULT_MODEL,
    aspect_ratio: str = "16:9",
    image_size: str = "2K",
    overwrite: bool = False,
) -> dict:
    if out_path.exists() and not overwrite:
        return {"path": str(out_path), "status": "skipped_exists"}

    or_model = model if "/" in model else f"google/{model}"
    refs = refs or []
    content: list[dict] = [{"type": "text", "text": prompt}]
    for r in refs:
        content.append({"type": "image_url", "image_url": {"url": encode_data_uri(r)}})

    payload = {
        "model": or_model,
        "modalities": ["image", "text"],
        "image_config": {
            "aspect_ratio": aspect_ratio,
            "image_size": image_size.upper() if image_size.lower().endswith("k") else image_size,
        },
        "messages": [{"role": "user", "content": content}],
    }
    req = urllib.request.Request(
        OPENROUTER_CHAT_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {load_openrouter_key()}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://localhost/video-studio",
            "X-Title": "Video Studio Plates",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"OpenRouter HTTP {e.code}: {body[:400]}") from e

    msg = (data.get("choices") or [{}])[0].get("message") or {}
    img_url = None
    for item in msg.get("images") or []:
        url = (item.get("image_url") or {}).get("url") or item.get("url")
        if url:
            img_url = url
            break
    if not img_url and isinstance(msg.get("content"), list):
        for part in msg["content"]:
            if isinstance(part, dict) and part.get("type") in ("image_url", "output_image", "image"):
                url = (part.get("image_url") or {}).get("url") or part.get("url")
                if url:
                    img_url = url
                    break
    if not img_url:
        raise RuntimeError(f"No image returned from OpenRouter for {out_path.name}: {str(data)[:400]}")

    if img_url.startswith("data:"):
        b64_data = img_url.split(",", 1)[1]
        raw = base64.b64decode(b64_data)
    else:
        with urllib.request.urlopen(img_url, timeout=60) as r:
            raw = r.read()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(raw)
    meta = {
        "provider": "openrouter",
        "id": data.get("id"),
        "model": or_model,
        "prompt": prompt,
        "refs": [str(r) for r in refs],
        "aspect_ratio": aspect_ratio,
        "image_size": image_size,
        "path": str(out_path),
        "status": "generated",
    }
    out_path.with_suffix(".gen.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def encode_image_part(path: Path) -> dict:
    mime, _ = mimetypes.guess_type(str(path))
    if not mime:
        mime = "image/png"
    data = base64.b64encode(path.read_bytes()).decode("utf-8")
    return {"type": "image", "data": data, "mime_type": mime}


def generate_plate(
    client: genai.Client,
    prompt: str,
    out_path: Path,
    refs: list[Path] | None = None,
    model: str = DEFAULT_MODEL,
    aspect_ratio: str = "16:9",
    image_size: str = "2k",
    overwrite: bool = False,
) -> dict:
    if out_path.exists() and not overwrite:
        return {"path": str(out_path), "status": "skipped_exists"}

    refs = refs or []
    if refs:
        inputs: list | str = [{"type": "text", "text": prompt}] + [encode_image_part(r) for r in refs]
    else:
        inputs = prompt

    interaction = client.interactions.create(
        model=model,
        input=inputs,
        response_format={
            "type": "image",
            "aspect_ratio": aspect_ratio,
            "image_size": image_size.upper() if image_size.lower().endswith("k") else image_size,
        },
    )
    img = interaction.output_image
    if not img or not img.data:
        raise RuntimeError(f"No image returned for {out_path.name} (status={interaction.status})")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(base64.b64decode(img.data))

    meta = {
        "interaction_id": interaction.id,
        "model": model,
        "prompt": prompt,
        "refs": [str(r) for r in refs],
        "aspect_ratio": aspect_ratio,
        "image_size": image_size,
        "path": str(out_path),
        "status": "generated",
    }
    out_path.with_suffix(".gen.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate still plates with Gemini Nano Banana 2.1")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prompt", help="Single plate prompt")
    mode.add_argument("--shots", type=Path, help="Path to shots.json (reads top-level 'plates' list)")
    parser.add_argument("--ref", action="append", type=Path, default=[], help="Reference image path (repeatable, up to 14)")
    parser.add_argument("--out", type=Path, default=None, help="Output path (required in single mode)")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory (required in batch mode)")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Model ID (default: {DEFAULT_MODEL})")
    parser.add_argument("--aspect-ratio", default="16:9", help="Aspect ratio (default: 16:9)")
    parser.add_argument("--image-size", default="2K", choices=["1K", "2K", "4K", "1k", "2k", "4k"], help="Resolution tier (default: 2K)")
    parser.add_argument("--concurrency", type=int, default=4, help="Parallel workers in batch mode")
    parser.add_argument("--overwrite", action="store_true", help="Regenerate existing plates")
    parser.add_argument("--only", nargs="*", default=None, help="Filter specific plate IDs in batch mode")
    parser.add_argument("--provider", default="gemini", choices=["gemini", "openrouter", "seedream"], help="API backend (default: gemini)")
    args = parser.parse_args()
    if args.prompt and args.out is None:
        parser.error("--out is required with --prompt")
    if args.shots and args.out_dir is None:
        parser.error("--out-dir is required with --shots")

    if args.prompt:
        if args.provider == "seedream":
            m = args.model if "/" in args.model else "bytedance-seed/seedream-5-5"
            res = generate_plate_openrouter_images(
                prompt=args.prompt,
                out_path=args.out,
                refs=args.ref,
                model=m,
                aspect_ratio=args.aspect_ratio,
                image_size=args.image_size,
                overwrite=args.overwrite,
            )
        elif args.provider == "openrouter":
            res = generate_plate_openrouter(
                prompt=args.prompt,
                out_path=args.out,
                refs=args.ref,
                model=args.model,
                aspect_ratio=args.aspect_ratio,
                image_size=args.image_size,
                overwrite=args.overwrite,
            )
        else:
            res = generate_plate(
                make_client(),
                prompt=args.prompt,
                out_path=args.out,
                refs=args.ref,
                model=args.model,
                aspect_ratio=args.aspect_ratio,
                image_size=args.image_size,
                overwrite=args.overwrite,
            )
        print(json.dumps(res, indent=2))
        return 0

    data = json.loads(args.shots.read_text(encoding="utf-8"))
    plates = data.get("plates", [])
    if args.only:
        only_set = set(args.only)
        plates = [p for p in plates if p["plate"] in only_set]

    if not plates:
        print("No matching plates found in shots.json.")
        return 0

    print(f"Generating {len(plates)} plates with {args.model} via {args.provider} (concurrency={args.concurrency})...", flush=True)
    failures = 0

    def run_one(plate_cfg: dict) -> dict:
        pid = plate_cfg["plate"]
        prompt = plate_cfg["prompt"]
        out_path = args.out_dir / f"{pid}.png"
        refs = []
        for r in plate_cfg.get("refs", []):
            if isinstance(r, str) and r.startswith("http"):
                refs.append(r)
            else:
                rp = Path(r)
                if rp.exists():
                    refs.append(rp)
        refs += [r for r in args.ref if r.exists()]
        prov = plate_cfg.get("provider", args.provider)
        if prov == "seedream":
            m = plate_cfg.get("model", args.model)
            if "/" not in m:
                m = "bytedance-seed/seedream-5-5"
            return generate_plate_openrouter_images(
                prompt=prompt,
                out_path=out_path,
                refs=refs,
                model=m,
                aspect_ratio=plate_cfg.get("aspect", args.aspect_ratio),
                image_size=plate_cfg.get("image_size", args.image_size),
                overwrite=args.overwrite,
            )
        if prov == "openrouter":
            return generate_plate_openrouter(
                prompt=prompt,
                out_path=out_path,
                refs=refs,
                model=plate_cfg.get("model", args.model),
                aspect_ratio=plate_cfg.get("aspect", args.aspect_ratio),
                image_size=plate_cfg.get("image_size", args.image_size),
                overwrite=args.overwrite,
            )
        return generate_plate(
            make_client(),
            prompt=prompt,
            out_path=out_path,
            refs=refs,
            model=plate_cfg.get("model", args.model),
            aspect_ratio=plate_cfg.get("aspect", args.aspect_ratio),
            image_size=plate_cfg.get("image_size", args.image_size),
            overwrite=args.overwrite,
        )

    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futs = {pool.submit(run_one, p): p["plate"] for p in plates}
        for fut in as_completed(futs):
            pid = futs[fut]
            try:
                res = fut.result()
                print(f"  [OK] {pid}: {res['status']} -> {res['path']}", flush=True)
            except Exception as exc:
                failures += 1
                print(f"  [ERR] {pid}: {exc}", file=sys.stderr, flush=True)

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
