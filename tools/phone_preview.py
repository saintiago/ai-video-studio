#!/usr/bin/env python3
"""
Temporary token-gated HTTPS preview page (via cloudflared) so you can listen to audio takes
or watch rendered MP4 previews directly from your phone. Auto-shuts down after --ttl seconds.

Example:
  .venv/bin/python tools/phone_preview.py projects/<slug>/audio/track_take01.mp3 projects/<slug>/audio/track_take02.mp3
"""

import argparse
import html
import http.server
import mimetypes
import os
import re
import secrets
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Temporary HTTPS mobile preview page for audio/video takes")
    parser.add_argument("files", nargs="+", type=Path, help="Audio or video files to preview")
    parser.add_argument("--title", default="Mobile Preview", help="Page title")
    parser.add_argument("--ttl", type=int, default=900, help="Auto-shutdown timeout in seconds (default 900 = 15 min)")
    args = parser.parse_args()

    items: dict[str, Path] = {}
    for idx, f in enumerate(args.files):
        p = f.resolve()
        if not p.exists():
            print(f"Missing file: {f}", file=sys.stderr)
            return 1
        items[f"{idx}_{p.name}"] = p

    token = secrets.token_urlsafe(20)
    base_path = f"/p/{token}"

    cards = []
    for key, p in items.items():
        mime = mimetypes.guess_type(str(p))[0] or "application/octet-stream"
        url = f"{base_path}/file/{urllib.parse.quote(key)}"
        size_mb = p.stat().st_size / (1024 * 1024)
        if mime.startswith("video/"):
            media_tag = f'<video controls playsinline preload="metadata" src="{url}" style="width:100%;border-radius:10px;background:#000;"></video>'
        elif mime.startswith("image/"):
            media_tag = f'<a href="{url}" target="_blank" title="Click to open full 2K resolution"><img src="{url}" loading="lazy" style="width:100%;border-radius:10px;display:block;cursor:zoom-in;" /></a>'
        else:
            media_tag = f'<audio controls preload="metadata" src="{url}" style="width:100%;"></audio>'
        card_cls = "card audio-sticky" if mime.startswith("audio/") else "card"
        cards.append(
            f'<div class="{card_cls}"><div class="name">{html.escape(p.name)} <span>({size_mb:.2f} MB)</span></div>{media_tag}</div>'
        )

    index_html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{html.escape(args.title)}</title>
  <style>
    * {{ box-sizing: border-box; }}
    body {{ margin:0; padding:18px; background:#0c0e14; color:#f4f4f0;
           font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; }}
    .wrap {{ max-width:1280px; margin:0 auto; }}
    h1 {{ font-size:20px; color:#e85d2a; margin:0 0 6px; }}
    .sub {{ font-size:13px; color:#8f99ad; margin:0 0 18px; }}
    .card {{ background:#151923; border:1px solid #2b3245; border-radius:12px; padding:14px; margin-bottom:16px; }}
    .audio-sticky {{ position:sticky; top:10px; z-index:10; box-shadow:0 8px 28px rgba(0,0,0,0.65); }}
    .name {{ font-size:14px; font-weight:700; margin-bottom:10px; color:#f4f4f0; word-break:break-all; }}
    .name span {{ color:#8f99ad; font-weight:500; font-size:12px; }}
  </style>
</head>
<body>
  <div class="wrap">
    <h1>{html.escape(args.title)}</h1>
    <p class="sub">Temporary HTTPS preview · tap/click any image to zoom full 2K · auto-closes in {args.ttl // 60} min</p>
    {"".join(cards)}
  </div>
</body>
</html>""".encode("utf-8")

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_GET(self):
            if self.path == base_path or self.path == base_path + "/":
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(index_html)))
                self.end_headers()
                self.wfile.write(index_html)
                return

            prefix = f"{base_path}/file/"
            if not self.path.startswith(prefix):
                self.send_error(404)
                return

            key = urllib.parse.unquote(self.path[len(prefix):])
            fp = items.get(key)
            if not fp or not fp.exists():
                self.send_error(404)
                return

            size = fp.stat().st_size
            mime = mimetypes.guess_type(str(fp))[0] or "application/octet-stream"
            rng = self.headers.get("Range")
            start, end = 0, size - 1
            status = 200
            if rng and rng.startswith("bytes="):
                m = re.match(r"bytes=(\d*)-(\d*)", rng)
                if m:
                    if m.group(1):
                        start = int(m.group(1))
                    if m.group(2):
                        end = min(size - 1, int(m.group(2)))
                    status = 206

            length = max(0, end - start + 1)
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(length))
            if status == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            with fp.open("rb") as fh:
                fh.seek(start)
                remaining = length
                while remaining > 0:
                    chunk = fh.read(min(65536, remaining))
                    if not chunk:
                        break
                    try:
                        self.wfile.write(chunk)
                    except BrokenPipeError:
                        break
                    remaining -= len(chunk)

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()

    tunnel = subprocess.Popen(
        ["cloudflared", "tunnel", "--url", f"http://127.0.0.1:{port}", "--no-autoupdate"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    public_url = None
    deadline = time.time() + 30
    assert tunnel.stdout is not None
    while time.time() < deadline:
        line = tunnel.stdout.readline()
        if not line:
            break
        m = re.search(r"(https://[a-zA-Z0-9-]+\.trycloudflare\.com)", line)
        if m:
            public_url = m.group(1)
            break

    if not public_url:
        print("ERROR: Failed to obtain trycloudflare.com URL", file=sys.stderr, flush=True)
        tunnel.terminate()
        httpd.shutdown()
        return 1

    print(f"PREVIEW_URL={public_url}{base_path}", flush=True)
    time.sleep(args.ttl)
    httpd.shutdown()
    tunnel.terminate()
    return 0


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    raise SystemExit(main())
