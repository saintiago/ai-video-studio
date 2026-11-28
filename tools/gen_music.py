#!/usr/bin/env python3
"""
Generate full-length songs or 30-second style previews with Lyria 3.5 via the Gemini Interactions API.

Examples:
  # Fast 30s style test
  .venv/bin/python tools/gen_music.py --preview --prompt "128 BPM electroclash techno, deadpan female spoken verse, euphoric trance chorus" --out projects/<slug>/audio/preview.mp3

  # Full song from a prompt file (style + lyrics)
  .venv/bin/python tools/gen_music.py --prompt-file projects/<slug>/audio/prompt.txt --takes 2 --out projects/<slug>/audio/track.mp3
"""

import argparse
import base64
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from google import genai

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _gemini_auth import make_client


def resolve_openrouter_key() -> str | None:
    key = os.environ.get("OPENROUTER_API_KEY")
    if key:
        return key.strip()
    env_file = Path(".env")
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("OPENROUTER_API_KEY=") and not line.startswith("#"):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return None


def _extract_audio_from_or_response(resp: dict, api_key: str) -> tuple[bytes, str, str]:
    """Extract (audio_bytes, mime_type, lyrics_text) from an OpenRouter chat/completions response."""
    choice = (resp.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    texts: list[str] = []
    audio_bytes: bytes | None = None
    mime_type = "audio/mpeg"

    def _decode_or_fetch(val: str) -> bytes:
        if val.startswith("data:"):
            _, b64 = val.split(",", 1)
            return base64.b64decode(b64)
        if val.startswith("http://") or val.startswith("https://"):
            headers = {"User-Agent": "curl/8.5.0"}
            if val.startswith("https://openrouter.ai/"):
                headers["Authorization"] = f"Bearer {api_key}"
            req = urllib.request.Request(val, headers=headers)
            with urllib.request.urlopen(req, timeout=180) as r:
                return r.read()
        return base64.b64decode(val)

    # 1) OpenAI-style message.audio
    aud = msg.get("audio")
    if isinstance(aud, dict):
        if aud.get("transcript"):
            texts.append(str(aud["transcript"]))
        if aud.get("data"):
            audio_bytes = _decode_or_fetch(aud["data"])
            fmt = str(aud.get("format") or "mp3").lower()
            mime_type = "audio/wav" if "wav" in fmt else "audio/mpeg"
        elif aud.get("url"):
            audio_bytes = _decode_or_fetch(aud["url"])

    # 2) message.content (string or list of typed blocks)
    content = msg.get("content")
    if isinstance(content, str) and content.strip():
        texts.append(content.strip())
    elif isinstance(content, list):
        for blk in content:
            if not isinstance(blk, dict):
                continue
            btype = str(blk.get("type", "")).lower()
            if btype == "text" and blk.get("text"):
                texts.append(str(blk["text"]))
            elif "audio" in btype or blk.get("audio_url") or blk.get("input_audio"):
                sub = blk.get("audio_url") or blk.get("input_audio") or blk.get("audio") or blk
                if isinstance(sub, dict):
                    val = sub.get("data") or sub.get("url")
                    if val and audio_bytes is None:
                        audio_bytes = _decode_or_fetch(str(val))
                        mt = sub.get("mime_type") or sub.get("format") or ""
                        if "wav" in str(mt).lower():
                            mime_type = "audio/wav"
                elif isinstance(sub, str) and audio_bytes is None:
                    audio_bytes = _decode_or_fetch(sub)

    # 3) OpenRouter media array fallback (e.g. message.audio_files / message.media)
    for k in ("audio_files", "media", "attachments"):
        items = msg.get(k)
        if isinstance(items, list) and audio_bytes is None:
            for it in items:
                if isinstance(it, dict):
                    val = it.get("data") or it.get("url") or (it.get("audio_url") or {}).get("url")
                    if val:
                        audio_bytes = _decode_or_fetch(str(val))
                        break

    if not audio_bytes:
        raise RuntimeError(f"OpenRouter Lyria response had no audio payload. Keys={list(msg.keys())} sample={json.dumps(resp)[:700]}")
    return audio_bytes, mime_type, "\n".join(texts).strip()


def generate_take_openrouter(api_key: str, model: str, prompt: str, out_mp3: Path) -> dict:
    payload = {
        "model": model,
        "modalities": ["audio", "text"],
        "messages": [{"role": "user", "content": prompt}],
    }
    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "video-pipeline-lyria/1.0",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            resp = json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"OpenRouter HTTP {e.code}: {body[:600]}") from e

    audio_bytes, mime_type, lyrics_text = _extract_audio_from_or_response(resp, api_key)
    out_mp3.parent.mkdir(parents=True, exist_ok=True)
    out_mp3.write_bytes(audio_bytes)

    meta = {
        "interaction_id": resp.get("id", ""),
        "provider": "openrouter",
        "model": model,
        "mime_type": mime_type,
        "audio_path": str(out_mp3),
        "lyrics_text": lyrics_text,
    }
    out_mp3.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if lyrics_text:
        out_mp3.with_suffix(".lyrics.txt").write_text(lyrics_text, encoding="utf-8")
    return meta


def generate_take(client: genai.Client, model: str, prompt: str, out_mp3: Path) -> dict:
    interaction = client.interactions.create(model=model, input=prompt)
    audio = interaction.output_audio
    if not audio or not audio.data:
        raise RuntimeError(f"Model {model} returned no audio data (status={interaction.status})")

    out_mp3.parent.mkdir(parents=True, exist_ok=True)
    out_mp3.write_bytes(base64.b64decode(audio.data))

    meta = {
        "interaction_id": interaction.id,
        "model": model,
        "mime_type": getattr(audio, "mime_type", "audio/mpeg"),
        "audio_path": str(out_mp3),
        "lyrics_text": interaction.output_text or "",
    }
    meta_path = out_mp3.with_suffix(".json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if meta["lyrics_text"]:
        out_mp3.with_suffix(".lyrics.txt").write_text(meta["lyrics_text"], encoding="utf-8")
    return meta


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate music tracks with Lyria 3.5")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--prompt", help="Inline style + lyrics prompt")
    src.add_argument("--prompt-file", type=Path, help="Path to text/markdown file containing the prompt")
    parser.add_argument("--provider", default="gemini", choices=["gemini", "openrouter"], help="API provider (default: gemini)")
    parser.add_argument("--preview", action="store_true", help="Use fast 30s lyria-3-clip-preview model")
    parser.add_argument("--model", default=None, help="Override model ID (default: lyria-3.5 / google/lyria-3-pro-preview)")
    parser.add_argument("--takes", type=int, default=1, help="Number of takes to generate (default: 1)")
    parser.add_argument("--out", type=Path, required=True, help="Output MP3 path; with --takes N the files are <stem>_take01.mp3...")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory when generating multiple takes")
    args = parser.parse_args()

    prompt = args.prompt if args.prompt is not None else args.prompt_file.read_text(encoding="utf-8").strip()
    if args.provider == "openrouter":
        api_key = resolve_openrouter_key()
        if not api_key:
            raise RuntimeError("OPENROUTER_API_KEY not found in env or .env")
        model = args.model or ("google/lyria-3-clip-preview" if args.preview else "google/lyria-3-pro-preview")
        client = None
    else:
        api_key = None
        model = args.model or ("lyria-3-clip-preview" if args.preview else "lyria-3.5")
        client = make_client(api_version="v1beta")

    for i in range(1, args.takes + 1):
        if args.takes == 1 and args.out_dir is None:
            target = args.out
        else:
            out_dir = args.out_dir or args.out.parent
            stem = args.out.stem
            target = out_dir / f"{stem}_take{i:02d}.mp3"
        print(f"[{i}/{args.takes}] Generating with {model} ({args.provider}) -> {target} ...", flush=True)
        if args.provider == "openrouter":
            assert api_key is not None
            meta = generate_take_openrouter(api_key, model, prompt, target)
        else:
            assert client is not None
            meta = generate_take(client, model, prompt, target)
        print(f"    Saved {meta['audio_path']} (id={meta['interaction_id']})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
