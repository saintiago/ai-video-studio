#!/usr/bin/env python3
"""
Audio- and blockout-conditioned video generation with ByteDance Seedance 2.5
via OpenRouter (`POST https://openrouter.ai/api/v1/videos`).

What one clip run does:
  1. Slices the vocal (or full-mix) window [song_t0, song_t0 + duration] with ffmpeg
  2. Sends `@Image1` (+ optional reference images / `@Video1` blockouts) and `@Audio1`
     via OpenRouter `input_references`
  3. Writes `<out>.job.json` the moment the job is accepted, so a crash or poll timeout
     never loses a paid job: re-running the same command resumes it instead of paying again
  4. Polls until completion, downloads the MP4, and writes `<out>.gen.json` with the full
     recipe (prompt, seed, input hashes, cost) needed to regenerate the clip
  5. Runs `avsync.py` spectrogram verification when a song slice was used

Money safety:
  --max-spend USD   hard cap for this run (finished jobs at real cost + in-flight estimates)
  --dry-run         prints the redacted payload and the estimated cost, calls nothing
  Concurrency drops to 1 automatically when the API key has less than $10 left.

Auth:
  Set OPENROUTER_API_KEY in your environment or in a local `.env` file (`OPENROUTER_API_KEY=sk-or-...`).

Examples:
  # Two cheap 480p drafts from a Blender blockout
  .venv/bin/python tools/gen_seedance.py --draft --takes 2 --max-spend 3 \
    --video projects/<slug>/blockouts/sec01/previs_720p.mp4 --match-video-duration \
    --prompt-file projects/<slug>/blockouts/sec01/seedance_prompt.txt \
    --ref projects/<slug>/refs/char_boss.png \
    --out projects/<slug>/clips_480p/sec01.mp4

  # Single audio-conditioned singing clip
  .venv/bin/python tools/gen_seedance.py \
    --plate projects/<slug>/plates/p_s03.png \
    --audio projects/<slug>/audio/stems/htdemucs/vocals.wav --song-t0 14.4 --duration 5 \
    --sing --words "Just sign one form before you code" --pronoun She \
    --prompt "Tight 85mm close-up, slow push-in, continuous single shot." \
    --out projects/<slug>/clips_720p/p_s03_raw.mp4

  # A whole music-video project: use tools/gen_clips.py --project projects/<slug>
"""

import argparse
import base64
import hashlib
import http.server
import json
import math
import mimetypes
import os
import re
import secrets
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

OPENROUTER_API = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "bytedance/seedance-2.5"
DRAFT_MODEL = "bytedance/seedance-2.5-flash"
LOW_BALANCE_USD = 10.0

# Observed price of bytedance/seedance-2.5 at 720p ($1.859 for 8s, $1.396 for 6s). It is only
# used to reserve budget for a job whose real cost is not known yet; once a job of the same
# model and resolution finishes, its real $/s replaces this estimate.
RATE_720P_USD_PER_S = 0.233
RESOLUTION_SCALE = {"360p": 0.25, "480p": 0.44, "720p": 1.0, "1080p": 2.25}


class BudgetExceeded(RuntimeError):
    pass


class Budget:
    """Thread-safe spend guard for one run: real cost of finished jobs + estimates for in-flight ones."""

    def __init__(self, max_spend: float | None = None):
        self.max_spend = max_spend
        self.spent = 0.0
        self._reserved: dict[str, float] = {}
        self._rates: dict[tuple[str, str], float] = {}
        self._lock = threading.Lock()

    def estimate(self, model: str, resolution: str, duration: float) -> float:
        rate = self._rates.get((model, resolution))
        if rate is None:
            rate = RATE_720P_USD_PER_S * RESOLUTION_SCALE.get(resolution, 1.0)
        return rate * float(duration)

    def reserve(self, key: str, model: str, resolution: str, duration: float, enforce: bool = True) -> float:
        """Book an estimate for a job about to be submitted. `enforce=False` is for a resumed job:
        it is already paid for, so it counts toward the cap but can never be refused."""
        with self._lock:
            est = self.estimate(model, resolution, duration)
            committed = self.spent + sum(self._reserved.values())
            if enforce and self.max_spend is not None and committed + est > self.max_spend + 1e-9:
                raise BudgetExceeded(
                    f"--max-spend ${self.max_spend:.2f} would be exceeded: ${committed:.2f} committed "
                    f"+ ~${est:.2f} for {key} ({duration:g}s {resolution} {model}). Nothing was submitted."
                )
            self._reserved[key] = est
            return est

    def release(self, key: str) -> None:
        with self._lock:
            self._reserved.pop(key, None)

    def settle(self, key: str, cost: float | None, model: str, resolution: str, duration: float) -> float:
        """Record a finished job. An unreported cost is booked at its estimate so the cap stays safe."""
        with self._lock:
            est = self._reserved.pop(key, None)
            if cost is None:
                cost = est if est is not None else self.estimate(model, resolution, duration)
            elif duration > 0:
                self._rates[(model, resolution)] = cost / float(duration)
            self.spent += cost
            return cost


class EphemeralHttpsHost:
    """Serve temporary files (e.g. sliced audio clips) over a private token-gated trycloudflare HTTPS URL."""

    def __init__(self, root_dir: Path):
        self.root_dir = root_dir
        self.token = secrets.token_urlsafe(18)
        self.httpd: http.server.ThreadingHTTPServer | None = None
        self.tunnel: subprocess.Popen | None = None
        self.base_url: str | None = None

    def __enter__(self) -> "EphemeralHttpsHost":
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        sock.close()

        root = self.root_dir.resolve()
        prefix = f"/s/{self.token}/"

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def do_HEAD(self):
                self._serve(head_only=True)

            def do_GET(self):
                self._serve(head_only=False)

            def _serve(self, head_only: bool):
                if not self.path.startswith(prefix):
                    self.send_error(404)
                    return
                rel = self.path[len(prefix):].split("?", 1)[0]
                fp = (root / rel).resolve()
                if not str(fp).startswith(str(root)) or not fp.is_file():
                    self.send_error(404)
                    return
                data = fp.read_bytes()
                mime = mimetypes.guess_type(str(fp))[0] or "application/octet-stream"
                self.send_response(200)
                self.send_header("Content-Type", mime)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Accept-Ranges", "bytes")
                self.end_headers()
                if not head_only:
                    self.wfile.write(data)

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

        self.tunnel = subprocess.Popen(
            ["cloudflared", "tunnel", "--url", f"http://127.0.0.1:{port}", "--no-autoupdate"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        deadline = time.time() + 45
        assert self.tunnel.stdout is not None
        registered = False
        while time.time() < deadline:
            line = self.tunnel.stdout.readline()
            if not line:
                break
            if not self.base_url:
                m = re.search(r"(https://[a-zA-Z0-9-]+\.trycloudflare\.com)", line)
                if m:
                    self.base_url = f"{m.group(1)}{prefix}"
            if "Registered tunnel connection" in line:
                registered = True
                if self.base_url:
                    break

        # Keep draining stdout in a daemon thread so cloudflared never blocks on a full pipe
        def _drain(pipe):
            for _ in pipe:
                pass
        threading.Thread(target=_drain, args=(self.tunnel.stdout,), daemon=True).start()

        if not self.base_url:
            self.__exit__(None, None, None)
            raise RuntimeError("Failed to start ephemeral cloudflared HTTPS host for Seedance audio")

        # Wait until Cloudflare public DNS (1.1.1.1 DoH) publishes the trycloudflare hostname
        # (avoids local WSL stub resolver caching a premature NXDOMAIN)
        host_name = self.base_url.split("://", 1)[1].split("/", 1)[0]
        doh_url = f"https://cloudflare-dns.com/dns-query?name={host_name}&type=AAAA"
        ready = False
        last_err = None
        for _ in range(30):
            try:
                req = urllib.request.Request(doh_url, headers={"Accept": "application/dns-json", "User-Agent": "curl/8.5.0"})
                with urllib.request.urlopen(req, timeout=5) as r:
                    ans = json.loads(r.read().decode("utf-8"))
                    if ans.get("Status") == 0 and ans.get("Answer"):
                        ready = True
                        break
            except Exception as exc:
                last_err = str(exc)
            time.sleep(1.5)
        if not ready:
            self.__exit__(None, None, None)
            raise RuntimeError(f"Ephemeral cloudflared DNS did not publish ({last_err}): {host_name}")
        # Brief buffer for upstream OpenRouter/ByteDance edge DNS propagation
        time.sleep(5.0)
        print(f"  [https_host] Live ({'registered' if registered else 'unconfirmed'}): {self.base_url}", flush=True)
        return self

    def url_for(self, filename: str) -> str:
        assert self.base_url is not None
        return f"{self.base_url}{filename}"

    def __exit__(self, exc_type, exc, tb):
        if self.httpd:
            self.httpd.shutdown()
            self.httpd.server_close()
        if self.tunnel:
            self.tunnel.terminate()
            try:
                self.tunnel.wait(timeout=5)
            except Exception:
                self.tunnel.kill()


def resolve_openrouter_key() -> str | None:
    key = os.environ.get("OPENROUTER_API_KEY")
    if key:
        return key.strip()
    for env_file in (Path(".env"), ROOT / ".env"):
        if env_file.exists():
            for line in env_file.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line.startswith("OPENROUTER_API_KEY=") and not line.startswith("#"):
                    return line.split("=", 1)[1].strip().strip('"').strip("'")
    cfg = Path.home() / ".config" / "openrouter" / "api_key"
    if cfg.exists():
        return cfg.read_text(encoding="utf-8").strip()
    return None


def file_to_data_uri(path: Path, default_mime: str) -> str:
    mime, _ = mimetypes.guess_type(str(path))
    mime = mime or default_mime
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def slice_audio_window(audio_path: Path, t0: float, duration: float, out_mp3: Path) -> Path:
    out_mp3.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-ss", f"{t0:.3f}", "-t", f"{duration:.3f}",
            "-i", str(audio_path),
            "-ac", "1", "-ar", "44100", "-c:a", "libmp3lame", "-b:a", "192k",
            str(out_mp3),
        ],
        check=True,
    )
    return out_mp3


def extract_frame_at(video_path: Path, local_t: float, out_png: Path) -> Path:
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-ss", f"{max(0.0, local_t):.3f}",
            "-i", str(video_path),
            "-frames:v", "1", "-q:v", "2",
            str(out_png),
        ],
        check=True,
    )
    return out_png


def http_json(method: str, url: str, api_key: str, payload: dict | None = None, timeout: int = 120) -> dict:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "User-Agent": "video-pipeline-seedance/1.0",
    }
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"OpenRouter HTTP {e.code} on {method} {url}: {body[:600]}") from e


def key_remaining_usd(api_key: str) -> float | None:
    """Credits left on this API key (`GET /key`), or None when the key has no limit or the call fails."""
    try:
        data = http_json("GET", f"{OPENROUTER_API}/key", api_key, timeout=20).get("data") or {}
    except Exception:
        return None
    left = [data.get("limit_remaining"), (data.get("effective_budget") or {}).get("remaining_usd")]
    left = [float(v) for v in left if isinstance(v, (int, float))]
    return min(left) if left else None


def safe_concurrency(api_key: str | None, requested: int) -> int:
    if requested <= 1 or not api_key:
        return max(1, requested)
    left = key_remaining_usd(api_key)
    if left is not None and left < LOW_BALANCE_USD:
        print(f"  [budget] API key has ${left:.2f} left (< ${LOW_BALANCE_USD:.0f}): running with concurrency 1", flush=True)
        return 1
    return requested


def download_video(job: dict, job_id: str, api_key: str, out_path: Path) -> Path:
    """Download to `<out>.part` and rename, so a broken download never looks like a finished clip."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Prefer the pre-signed media URL (`urls`), then the authenticated content endpoint (`unsigned_urls`)
    url = None
    for key in ("urls", "unsigned_urls"):
        vals = job.get(key)
        if isinstance(vals, list) and vals:
            url = vals[0]
            break
    if not url and isinstance(job.get("output"), dict):
        url = job["output"].get("url")
    if not url:
        url = f"{OPENROUTER_API}/videos/{job_id}/content"
    url = urllib.parse.urljoin("https://openrouter.ai/", url)

    headers = {"User-Agent": "curl/8.5.0"}
    if url.startswith("https://openrouter.ai/"):
        headers["Authorization"] = f"Bearer {api_key}"

    part = out_path.with_name(out_path.name + ".part")
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=300) as resp:
        part.write_bytes(resp.read())
    part.replace(out_path)
    return out_path


def probe_duration_s(media_path: Path) -> float:
    out = subprocess.check_output(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(media_path),
        ],
        text=True,
    ).strip()
    return float(out)


def has_audio_stream(media_path: Path) -> bool:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index", "-of", "csv=p=0", str(media_path)],
        capture_output=True, text=True,
    ).stdout.strip()
    return bool(out)


def duration_for_video(v_sec: float, label: str = "@Video1") -> int:
    """Whole-second Seedance duration that fully covers a reference video.

    Seedance only generates whole seconds. Rounding down squeezes the blockout and its cut
    markers drift, so a fractional blockout is rounded UP and the extra tail is trimmed in the edit.
    """
    dur = max(4, min(30, math.ceil(v_sec - 0.05)))
    if abs(v_sec - dur) > 0.05:
        print(
            f"  [match-video] {label} is {v_sec:.2f}s but Seedance generates whole seconds: requesting {dur}s. "
            f"Cuts stay aligned to the blockout; trim the clip to {v_sec:.2f}s in the edit. "
            "Author blockouts in whole seconds to avoid paying for the tail.",
            flush=True,
        )
    else:
        print(f"  [match-video] Matched duration -> {dur}s ({label}: {v_sec:.2f}s)", flush=True)
    return dur


def build_prompt(prompt: str, sing: bool, words: str | None, pronoun: str = "They") -> str:
    if sing and words:
        prefix = f'@Image1 sings @Audio1. {pronoun} lip-syncs to @Audio1 exactly, every word in time: "{words.strip()}".'
        if "@Image1 sings @Audio1" in prompt:
            return prompt
        return f"{prefix} {prompt}".strip()
    if "@Audio1" not in prompt and "@Image1" not in prompt and "@Video1" not in prompt:
        return f"The scene from @Image1, moving in time with @Audio1. {prompt}".strip()
    return prompt


def build_payload(
    model: str,
    prompt: str,
    plate: Path | None,
    extra_refs: list[Path],
    audio_slice: Path | None,
    duration: int,
    resolution: str,
    aspect_ratio: str,
    generate_audio: bool,
    seed: int | None = None,
    https_host: EphemeralHttpsHost | None = None,
    file_prefix: str = "clip",
    last_frame: Path | None = None,
    use_frame_images: bool = False,
    video_refs: list[Path] | None = None,
) -> dict:
    def ref_url(path: Path, default_mime: str, tag: str, force_https: bool = False) -> str:
        # Prefer unmodified OpenRouter Seedream URL from sidecar .gen.json ONLY for Seedance (not Google Omni)
        if not force_https and not use_frame_images:
            sidecar = path.with_suffix(".gen.json")
            if sidecar.exists():
                try:
                    sc = json.loads(sidecar.read_text(encoding="utf-8"))
                    if isinstance(sc.get("url"), str) and sc["url"].startswith("https://openrouter.ai/"):
                        return sc["url"]
                except Exception:
                    pass
        if https_host is not None and force_https:
            ext = path.suffix or (".mp3" if default_mime.startswith("audio") else (".mp4" if default_mime.startswith("video") else ".png"))
            fname = f"{file_prefix}_{tag}{ext}"
            dest = https_host.root_dir / fname
            if not dest.exists():
                dest.write_bytes(path.read_bytes())
            return https_host.url_for(fname)
        return file_to_data_uri(path, default_mime)

    payload: dict = {
        "model": model,
        "prompt": prompt,
        "duration": int(duration),
        "resolution": resolution,
        "aspect_ratio": aspect_ratio,
        "generate_audio": generate_audio,
    }

    if use_frame_images:
        if plate is None:
            raise ValueError("plate is required when use_frame_images=True")
        frames = [
            {
                "type": "image_url",
                "frame_type": "first_frame",
                "image_url": {"url": ref_url(plate, "image/png", "img0", force_https=False)},
            }
        ]
        if last_frame is not None and last_frame.exists():
            frames.append(
                {
                    "type": "image_url",
                    "frame_type": "last_frame",
                    "image_url": {"url": ref_url(last_frame, "image/png", "img_last", force_https=False)},
                }
            )
        payload["frame_images"] = frames
        if extra_refs:
            payload["input_references"] = [
                {"type": "image_url", "image_url": {"url": ref_url(r, "image/png", f"img{idx}", force_https=False)}}
                for idx, r in enumerate(extra_refs, start=1)
                if r.exists()
            ]
    else:
        refs = []
        if plate is not None and plate.exists():
            refs.append({"type": "image_url", "image_url": {"url": ref_url(plate, "image/png", "img0", force_https=False)}})
        for idx, r in enumerate(extra_refs, start=1):
            if r.exists():
                refs.append({"type": "image_url", "image_url": {"url": ref_url(r, "image/png", f"img{idx}", force_https=False)}})
        for vidx, vr in enumerate(video_refs or [], start=1):
            if vr.exists():
                refs.append({"type": "video_url", "video_url": {"url": ref_url(vr, "video/mp4", f"vid{vidx}", force_https=True)}})
        if audio_slice is not None and audio_slice.exists():
            refs.append({"type": "audio_url", "audio_url": {"url": ref_url(audio_slice, "audio/mpeg", "aud0", force_https=True)}})
        payload["input_references"] = refs

    if seed is not None:
        payload["seed"] = int(seed)
    return payload


def redact_payload(payload: dict) -> dict:
    """Payload with every inline/remote media URL replaced by its size, safe to print."""
    def strip(item: dict) -> dict:
        out = {k: v for k, v in item.items() if not isinstance(v, dict)}
        for v in item.values():
            if isinstance(v, dict) and "url" in v:
                out["bytes"] = len(v["url"])
        return out

    redacted = dict(payload)
    for key in ("input_references", "frame_images"):
        if key in payload:
            redacted[key] = [strip(r) for r in payload[key]]
    return redacted


def job_path_for(out_path: Path) -> Path:
    return out_path.with_suffix(".job.json")


def needs_submit(out_path: Path, overwrite: bool) -> bool:
    """True when running this clip would upload inputs (not already finished, not a resumable job)."""
    if overwrite:
        return True
    return not out_path.exists() and not job_path_for(out_path).exists()


def write_json_atomic(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def portable_path(path: Path | None) -> str | None:
    """Path relative to the repo root when inside it, so recipes survive moving the checkout."""
    if path is None:
        return None
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def describe_input(role: str, path: Path) -> dict:
    return {"role": role, "path": portable_path(path), "sha256": sha256_file(path)}


def tool_revision() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip() or None
    except Exception:
        return None


def run_seedance_clip(
    api_key: str | None,
    prompt: str,
    plate: Path | None,
    out_path: Path,
    audio_source: Path | None = None,
    song_t0: float = 0.0,
    duration: int = 5,
    extra_refs: list[Path] | None = None,
    video_refs: list[Path] | None = None,
    audio_full: bool = False,
    seed: int | None = None,
    sing: bool = False,
    words: str | None = None,
    pronoun: str = "They",
    model: str = DEFAULT_MODEL,
    resolution: str = "720p",
    aspect_ratio: str = "16:9",
    verify_sync: bool = True,
    sync_threshold: float = 0.72,
    auto_cover: bool = False,
    dry_run: bool = False,
    overwrite: bool = False,
    poll_interval: int = 8,
    max_wait_s: int = 900,
    https_host: EphemeralHttpsHost | None = None,
    last_frame: Path | None = None,
    use_frame_images: bool = False,
    generate_audio: bool = True,
    budget: Budget | None = None,
    sync_ref: Path | None = None,
    extra_meta: dict | None = None,
) -> dict:
    """Generate one clip. `audio_source` is what the model hears; `sync_ref` (default: the same
    file) is what the result is checked against, for callers that send a pre-processed slice."""
    budget = budget or Budget()
    job_path = job_path_for(out_path)
    if out_path.exists() and not overwrite and not dry_run:
        return {"path": str(out_path), "status": "skipped_exists"}

    # Validate Seedance 30s combined video-reference cap
    vrefs = [v for v in (video_refs or []) if v.exists()]
    ref_video_s = sum(probe_duration_s(v) for v in vrefs) if vrefs else None
    if ref_video_s is not None and ref_video_s > 30.5:
        raise ValueError(f"Combined @Video reference length ({ref_video_s:.1f}s) exceeds Seedance 2.5 30s cap! Split into <=17s sections.")

    min_d, max_d = (3, 15) if "gemini-omni" in model else (4, 30)
    if not (min_d <= int(duration) <= max_d):
        raise ValueError(f"Duration for {model} must be {min_d}..{max_d}s (got {duration}s)")

    full_prompt = prompt if use_frame_images else build_prompt(prompt, sing=sing, words=words, pronoun=pronoun)
    refs = [r for r in (extra_refs or []) if r.exists()]
    key = out_path.stem

    pending = None
    if job_path.exists() and not overwrite and not dry_run:
        pending = json.loads(job_path.read_text(encoding="utf-8"))

    submitted_at = time.time()
    with tempfile.TemporaryDirectory(prefix="sd_audio_") as tmp:
        if pending is not None:
            if not api_key:
                raise RuntimeError("OPENROUTER_API_KEY not set. Export it or add OPENROUTER_API_KEY=... to .env")
            job_id = pending["job_id"]
            submitted_at = float(pending.get("submitted_at", submitted_at))
            # The recipe saved at submit time describes what was actually paid for,
            # even if the command line has changed since.
            recipe = pending["recipe"]
            budget.reserve(key, recipe["model"], recipe["resolution"], recipe["duration"], enforce=False)
            print(f"  [resume] {key} -> {job_id} (already paid for; not resubmitting)", flush=True)
            job = {}
        else:
            audio_slice = None
            if not use_frame_images and audio_source is not None and audio_source.exists():
                if audio_full:
                    # Send full voice reference clip as-is (e.g. phonetic pangram voice clone ref)
                    audio_slice = audio_source
                else:
                    audio_slice = slice_audio_window(audio_source, song_t0, float(duration), Path(tmp) / "slice.mp3")

            payload = build_payload(
                model=model,
                prompt=full_prompt,
                plate=plate,
                extra_refs=refs,
                audio_slice=audio_slice,
                duration=int(duration),
                resolution=resolution,
                aspect_ratio=aspect_ratio,
                generate_audio=generate_audio,
                seed=seed,
                https_host=https_host,
                file_prefix=f"{out_path.stem}_{secrets.token_hex(4)}",
                last_frame=last_frame,
                use_frame_images=use_frame_images,
                video_refs=vrefs,
            )

            if dry_run:
                return {
                    "status": "dry_run",
                    "out": str(out_path),
                    "estimated_cost_usd": round(budget.estimate(model, resolution, duration), 2),
                    "payload": redact_payload(payload),
                }

            if not api_key:
                raise RuntimeError("OPENROUTER_API_KEY not set. Export it or add OPENROUTER_API_KEY=... to .env")

            image_inputs = ([plate] if plate is not None and plate.exists() else []) + refs
            recipe = {
                "model": model,
                "resolution": resolution,
                "aspect_ratio": aspect_ratio,
                "duration": int(duration),
                "seed": seed,
                "generate_audio": generate_audio,
                "prompt": full_prompt,
                "inputs": (
                    [describe_input(f"@Image{i}", p) for i, p in enumerate(image_inputs, start=1)]
                    + [describe_input(f"@Video{i}", p) for i, p in enumerate(vrefs, start=1)]
                ),
                "plate": portable_path(plate),
                "video_refs": [portable_path(v) for v in vrefs],
                "ref_video_duration_s": round(ref_video_s, 3) if ref_video_s is not None else None,
                "audio_source": portable_path(audio_source),
                "audio_sha256": sha256_file(audio_source) if audio_source is not None and audio_source.exists() else None,
                "audio_full": audio_full,
                "song_t0": song_t0,
                **(extra_meta or {}),
            }

            budget.reserve(key, model, resolution, duration)
            submit = None
            try:
                for attempt in range(8):
                    try:
                        submit = http_json("POST", f"{OPENROUTER_API}/videos", api_key, payload)
                        break
                    except RuntimeError as exc:
                        msg = str(exc)
                        if ("in_flight_budget_exhausted" in msg or "HTTP 429" in msg) and attempt < 7:
                            wait_s = 20 if "HTTP 429" in msg else 25
                            print(f"  [retry {attempt + 1}] {key}: waiting {wait_s}s ({'rate limit' if 'HTTP 429' in msg else 'in-flight budget'})...", flush=True)
                            time.sleep(wait_s)
                            continue
                        raise
                assert submit is not None
                job_id = submit.get("id") or submit.get("job_id") or submit.get("jobId")
                if not job_id:
                    raise RuntimeError(f"Unexpected submit response (no job id): {submit}")
            except Exception:
                budget.release(key)
                raise
            # Persist the job id before anything else can fail: from here on the job is paid for.
            write_json_atomic(job_path, {"job_id": job_id, "submitted_at": submitted_at, "out": portable_path(out_path), "recipe": recipe})
            print(f"  [submitted] {key} -> {job_id}", flush=True)
            job = submit

        # A resumed job is polled at once and gets a full wait window measured from now.
        deadline = time.time() + max_wait_s
        poll_now = pending is not None
        while True:
            status = str(job.get("status", "")).lower()
            if status in ("completed", "succeeded", "done"):
                break
            if status in ("failed", "error", "cancelled", "canceled", "expired"):
                job_path.unlink(missing_ok=True)
                budget.release(key)
                raise RuntimeError(f"Seedance job {job_id} failed: {json.dumps(job)[:500]}")
            if time.time() > deadline:
                raise TimeoutError(
                    f"Seedance job {job_id} still '{status}' after {max_wait_s}s. It is saved in {job_path.name}: "
                    "re-run the same command to resume it without paying again."
                )
            if not poll_now:
                time.sleep(poll_interval)
            poll_now = False
            try:
                job = http_json("GET", f"{OPENROUTER_API}/videos/{job_id}", api_key)
            except RuntimeError as exc:
                if "HTTP 404" in str(exc):
                    job_path.unlink(missing_ok=True)
                    budget.release(key)
                    raise RuntimeError(f"Saved job {job_id} no longer exists on OpenRouter; removed {job_path.name}. Re-run to submit again.") from exc
                raise

        download_video(job, job_id, api_key, out_path)

    usage_cost = (job.get("usage") or {}).get("cost", job.get("cost"))
    reported = float(usage_cost) if isinstance(usage_cost, (int, float)) else None
    cost = budget.settle(key, reported, recipe["model"], recipe["resolution"], recipe["duration"])
    if reported is None:
        print(f"  [cost] {key}: OpenRouter reported no cost; booked the ~${cost:.2f} estimate", flush=True)

    meta = {
        "status": "generated",
        "path": portable_path(out_path),
        "job_id": job_id,
        "generation_id": job.get("generation_id"),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "tool_revision": tool_revision(),
        **recipe,
        "cost_usd": round(cost, 5),
        "cost_reported": reported is not None,
        "elapsed_s": round(time.time() - submitted_at, 1),
        "in_sync_ratio": None,
        "first_drift_t": None,
        "cover": None,
    }
    gen_path = out_path.with_suffix(".gen.json")
    # Recipe first, then the job marker goes away: the clip is never left without one of the two.
    write_json_atomic(gen_path, meta)
    job_path.unlink(missing_ok=True)
    print(f"  [done] {key}: ${cost:.2f} in {meta['elapsed_s']}s", flush=True)

    # A full voice reference (`audio_full`) is not a song window, so there is nothing to compare against
    # unless the caller names the song stem it was cut from.
    ref_audio = sync_ref or (None if audio_full else audio_source)
    if verify_sync and ref_audio is not None and ref_audio.exists() and has_audio_stream(out_path):
        try:
            from avsync import analyze_sync

            sync_report = analyze_sync(out_path, ref_audio, song_t0, sim_threshold=sync_threshold)
            write_json_atomic(out_path.with_suffix(".sync.json"), sync_report)
            meta["in_sync_ratio"] = sync_report["in_sync_ratio"]
            meta["first_drift_t"] = sync_report["first_drift_t"]

            drift_t = sync_report.get("first_drift_t")
            if auto_cover and drift_t is not None and drift_t >= 1.2 and (duration - drift_t) >= 1.5:
                # Extract clean frame slightly before drift and generate a continuation cover clip
                cut_local = max(0.5, drift_t - 0.15)
                cover_frame = out_path.with_name(f"{out_path.stem}_cut.png")
                extract_frame_at(out_path, cut_local, cover_frame)
                cover_dur = max(4, min(10, int(round(duration - cut_local + 0.5))))
                meta["cover"] = run_seedance_clip(
                    api_key=api_key,
                    prompt=prompt,
                    plate=cover_frame,
                    out_path=out_path.with_name(f"{out_path.stem}-c1.mp4"),
                    audio_source=audio_source,
                    song_t0=song_t0 + cut_local,
                    duration=cover_dur,
                    extra_refs=extra_refs,
                    sing=sing,
                    words=words,
                    pronoun=pronoun,
                    model=model,
                    resolution=resolution,
                    aspect_ratio=aspect_ratio,
                    verify_sync=True,
                    sync_threshold=sync_threshold,
                    auto_cover=False,
                    overwrite=True,
                    poll_interval=poll_interval,
                    max_wait_s=max_wait_s,
                    https_host=https_host,
                    generate_audio=generate_audio,
                    budget=budget,
                    sync_ref=sync_ref,
                )
        except BudgetExceeded as exc:
            print(f"  [cover skipped] {key}: {exc}", file=sys.stderr, flush=True)
        except Exception as exc:  # the clip is paid for and saved; a failed check must not lose it
            print(f"  [sync check failed] {key}: {exc}", file=sys.stderr, flush=True)
        write_json_atomic(gen_path, meta)
    return meta


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate audio/blockout-conditioned Seedance 2.5 clips via OpenRouter")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prompt", help="Single clip motion/acting prompt")
    mode.add_argument("--prompt-file", type=Path, help="Read prompt from file (e.g. blender_previs seedance_prompt.txt)")
    mode.add_argument("--shots", type=Path, help="Path to shots.json (runs clips with provider=='seedance')")
    parser.add_argument("--plate", type=Path, default=None, help="Start/character plate (@Image1); optional when --video + --ref are used")
    parser.add_argument("--ref", action="append", type=Path, default=[], help="Extra image refs (@Image2... or @Image1... if no --plate)")
    parser.add_argument("--video", action="append", type=Path, default=[], help="Blender blockout or motion ref video (@Video1...)")
    parser.add_argument("--match-video-duration", action="store_true", help="Set --duration to the whole seconds that cover @Video1 (4..30s, rounded up)")
    parser.add_argument("--audio", type=Path, default=None, help="Audio track, vocal stem, or voice-clone pangram for @Audio1")
    parser.add_argument("--audio-full", action="store_true", help="Send --audio unmodified (for phonetic pangram voice refs instead of song slicing)")
    parser.add_argument("--song-t0", type=float, default=0.0, help="Start time in song seconds")
    parser.add_argument("--duration", type=int, default=5, help="Clip duration in seconds (4..30)")
    parser.add_argument("--draft", action="store_true", help="Cheap 480p Flash draft mode (seedance-2.5-flash @ 480p)")
    parser.add_argument("--takes", type=int, default=1, help="Number of draft takes to generate (appends _t1, _t2... with distinct seeds)")
    parser.add_argument("--seed", type=int, default=None, help="Optional fixed random seed")
    parser.add_argument("--sing", action="store_true", help="Format prompt for exact vocal lip-sync")
    parser.add_argument("--words", default=None, help="Exact words sung/rapped in this window")
    parser.add_argument("--pronoun", default="They", help="Pronoun in lip-sync directive (He/She/They)")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--resolution", default="720p", choices=["360p", "480p", "720p", "1080p"])
    parser.add_argument("--aspect-ratio", default="16:9")
    parser.add_argument("--no-audio-gen", action="store_true", help="Set generate_audio=False (for silent/atmospheric shots)")
    parser.add_argument("--out", type=Path, default=None, help="Output MP4 (single-clip mode)")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory (--shots mode)")
    parser.add_argument("--plates-dir", type=Path, default=None, help="Where --shots plate ids resolve to <id>.png")
    parser.add_argument("--concurrency", type=int, default=3)
    parser.add_argument("--max-spend", type=float, default=None, help="Stop submitting once this many USD are committed in this run")
    parser.add_argument("--max-wait", type=int, default=900, help="Seconds to poll one job before giving up (the job stays resumable)")
    parser.add_argument("--no-sync-check", action="store_true")
    parser.add_argument("--auto-cover", action="store_true", help="Auto-generate continuation cover if drift detected")
    parser.add_argument("--dry-run", action="store_true", help="Validate inputs and print redacted payloads + estimated cost without calling the API")
    parser.add_argument("--overwrite", action="store_true", help="Regenerate finished clips and abandon any saved in-flight job")
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--only-provider", default=None, help="Filter to a specific provider ('seedance' or 'openrouter_omni')")
    args = parser.parse_args()

    if args.draft:
        args.model = DRAFT_MODEL
        args.resolution = "480p"

    api_key = resolve_openrouter_key()
    budget = Budget(args.max_spend)
    single_prompt = args.prompt_file.read_text(encoding="utf-8").strip() if args.prompt_file else args.prompt

    if single_prompt:
        if args.out is None:
            print("Error: --out is required in single-clip mode.", file=sys.stderr)
            return 1
        if not args.plate and not args.video and not args.ref:
            print("Error: supply at least one of --plate, --video, or --ref in single-clip mode.", file=sys.stderr)
            return 1
        for label, paths in (("--plate", [args.plate] if args.plate else []), ("--video", args.video), ("--ref", args.ref),
                             ("--audio", [args.audio] if args.audio else [])):
            for p in paths:
                if not p.exists():
                    print(f"Error: {label} does not exist: {p}", file=sys.stderr)
                    return 1

        dur = args.duration
        if args.match_video_duration and args.video:
            dur = duration_for_video(probe_duration_s(args.video[0]), args.video[0].name)

        n_takes = max(1, args.takes)
        take_outs = [args.out if n_takes == 1 else args.out.with_name(f"{args.out.stem}_t{ti + 1}{args.out.suffix}") for ti in range(n_takes)]
        uploads = (bool(args.video) or args.audio is not None) and not args.dry_run
        needs_host = uploads and any(needs_submit(o, args.overwrite) for o in take_outs)
        results = []
        failed = False
        with tempfile.TemporaryDirectory(prefix="sd_host_") as host_dir:
            host_ctx = EphemeralHttpsHost(Path(host_dir)) if needs_host else None
            host = host_ctx.__enter__() if host_ctx else None
            try:
                for ti, take_out in enumerate(take_outs):
                    take_seed = (args.seed + ti) if args.seed is not None else (None if n_takes == 1 else (1000 + ti * 137))
                    try:
                        res = run_seedance_clip(
                            api_key=api_key,
                            prompt=single_prompt,
                            plate=args.plate,
                            out_path=take_out,
                            audio_source=args.audio,
                            song_t0=args.song_t0,
                            duration=dur,
                            extra_refs=args.ref,
                            video_refs=args.video,
                            audio_full=args.audio_full,
                            seed=take_seed,
                            sing=args.sing,
                            words=args.words,
                            pronoun=args.pronoun,
                            model=args.model,
                            resolution=args.resolution,
                            aspect_ratio=args.aspect_ratio,
                            verify_sync=(not args.no_sync_check) and (not args.audio_full),
                            auto_cover=args.auto_cover,
                            dry_run=args.dry_run,
                            overwrite=args.overwrite,
                            max_wait_s=args.max_wait,
                            https_host=host,
                            generate_audio=not args.no_audio_gen,
                            budget=budget,
                        )
                    except (BudgetExceeded, TimeoutError) as exc:
                        print(f"  [stopped] {take_out.stem}: {exc}", file=sys.stderr, flush=True)
                        failed = True
                        break
                    results.append(res)
            finally:
                if host_ctx:
                    host_ctx.__exit__(None, None, None)
        if results:
            print(json.dumps(results[0] if len(results) == 1 else results, indent=2))
        if args.dry_run:
            total = sum(r.get("estimated_cost_usd", 0.0) for r in results)
            print(f"[dry-run] estimated cost for {len(results)} take(s): ~${total:.2f}", file=sys.stderr)
        else:
            print(f"[spend] this run: ${budget.spent:.2f}", file=sys.stderr)
        return 1 if failed else 0

    if args.out_dir is None:
        print("Error: --out-dir is required with --shots.", file=sys.stderr)
        return 1
    data = json.loads(args.shots.read_text(encoding="utf-8"))
    allowed_provs = {args.only_provider} if args.only_provider else {"seedance", "openrouter_omni"}
    clips = [c for c in data.get("clips", []) if c.get("provider") in allowed_provs]
    if args.only:
        only_set = set(args.only)
        clips = [c for c in clips if c["clip"] in only_set]

    if not clips:
        print('No matching OpenRouter video clips found in shots.json.')
        return 0

    default_mix = args.audio
    todo = [c for c in clips if needs_submit(args.out_dir / f"{c['clip']}.mp4", args.overwrite)]
    needs_audio_host = any(c.get("provider") == "seedance" for c in todo) and not args.dry_run
    concurrency = args.concurrency if args.dry_run else safe_concurrency(api_key, args.concurrency)
    print(f"Running {len(clips)} OpenRouter video clips (concurrency={concurrency}, dry_run={args.dry_run})...", flush=True)

    def resolve_img(val: str) -> Path:
        p = Path(val)
        if p.exists() or args.plates_dir is None:
            return p
        return args.plates_dir / f"{val}.png"

    failures = 0
    with tempfile.TemporaryDirectory(prefix="sd_host_") as host_dir:
        host_ctx = EphemeralHttpsHost(Path(host_dir)) if needs_audio_host else None
        host = host_ctx.__enter__() if host_ctx else None
        try:
            def run_one(cfg: dict) -> dict:
                cid = cfg["clip"]
                prov = cfg.get("provider", "seedance")
                is_omni = prov == "openrouter_omni"
                plate_val = cfg.get("first_frame") or cfg.get("plate")
                plate = resolve_img(plate_val) if plate_val else None
                last_f = resolve_img(cfg["last_frame"]) if cfg.get("last_frame") else None
                extra = [resolve_img(r) for r in cfg.get("refs", [])]
                vrefs = [Path(v) for v in cfg.get("video_refs", [])]
                aud = None if is_omni else (Path(cfg["audio"]) if cfg.get("audio") else default_mix)
                model_id = cfg.get("model", "google/gemini-omni-1.2-flash" if is_omni else args.model)
                res_str = cfg.get("resolution", "360p" if is_omni else args.resolution)
                prompt_str = Path(cfg["prompt_file"]).read_text(encoding="utf-8").strip() if cfg.get("prompt_file") else cfg["prompt"]
                dur_i = int(cfg.get("duration", args.duration))
                if cfg.get("match_video_duration") and vrefs and vrefs[0].exists():
                    dur_i = duration_for_video(probe_duration_s(vrefs[0]), vrefs[0].name)
                return run_seedance_clip(
                    api_key=api_key,
                    prompt=prompt_str,
                    plate=plate,
                    out_path=args.out_dir / f"{cid}.mp4",
                    audio_source=aud,
                    song_t0=float(cfg.get("song_t0", 0.0)),
                    duration=dur_i,
                    extra_refs=extra,
                    video_refs=vrefs,
                    audio_full=bool(cfg.get("audio_full", False)),
                    seed=cfg.get("seed"),
                    sing=False if is_omni else bool(cfg.get("sing", False)),
                    words=cfg.get("words"),
                    pronoun=cfg.get("pronoun", "They"),
                    model=model_id,
                    resolution=res_str,
                    aspect_ratio=cfg.get("aspect_ratio", args.aspect_ratio),
                    verify_sync=(not is_omni) and (not args.no_sync_check) and (not cfg.get("audio_full", False)),
                    auto_cover=args.auto_cover,
                    dry_run=args.dry_run,
                    overwrite=args.overwrite,
                    max_wait_s=args.max_wait,
                    https_host=host,
                    last_frame=last_f,
                    use_frame_images=is_omni,
                    generate_audio=bool(cfg.get("generate_audio", True)),
                    budget=budget,
                )

            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                futs = {pool.submit(run_one, c): c["clip"] for c in clips}
                for fut in as_completed(futs):
                    cid = futs[fut]
                    try:
                        res = fut.result()
                        print(f"  [OK] {cid}: {res['status']} cost=${res.get('cost_usd', res.get('estimated_cost_usd', 0)) or 0:.2f} "
                              f"sync={res.get('in_sync_ratio')} drift={res.get('first_drift_t')}", flush=True)
                    except Exception as exc:
                        failures += 1
                        print(f"  [ERR] {cid}: {exc}", file=sys.stderr, flush=True)
        finally:
            if host_ctx:
                host_ctx.__exit__(None, None, None)

    print(f"[spend] this run: ${budget.spent:.2f}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
