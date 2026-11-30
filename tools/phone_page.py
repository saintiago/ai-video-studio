#!/usr/bin/env python3
"""
Serve a folder (index.html and its files) as a temporary token-gated HTTPS page through cloudflared, to look at
on a phone. Prints PAGE_URL=... and shuts down after --ttl seconds.

  .venv/bin/python tools/phone_page.py projects/<slug>/renders/lookbook --ttl 7200

Anyone with the link can open the page until it shuts down; the link carries a random token.
"""
from __future__ import annotations

import argparse
import http.server
import mimetypes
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
    ap = argparse.ArgumentParser(description="Temporary HTTPS page for a folder, for viewing on a phone")
    ap.add_argument("folder", type=Path, help="Folder holding index.html")
    ap.add_argument("--ttl", type=int, default=3600, help="Seconds before it shuts down (default one hour)")
    args = ap.parse_args()
    root = args.folder.resolve()
    if not (root / "index.html").is_file():
        print(f"{root} has no index.html", file=sys.stderr)
        return 1
    base = f"/p/{secrets.token_urlsafe(20)}"

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):
            pass

        def do_GET(self):
            path = urllib.parse.unquote(self.path.split("?", 1)[0])
            if path == base:
                self.send_response(301)
                self.send_header("Location", base + "/")
                self.end_headers()
                return
            if not path.startswith(base + "/"):
                self.send_error(404)
                return
            target = (root / (path[len(base) + 1:] or "index.html")).resolve()
            if root not in target.parents and target != root or not target.is_file():
                self.send_error(404)
                return
            data = target.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", mimetypes.guess_type(str(target))[0] or "application/octet-stream")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store" if target.suffix == ".html" else "max-age=3600")
            self.end_headers()
            try:
                self.wfile.write(data)
            except BrokenPipeError:
                pass

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    tunnel = subprocess.Popen(["cloudflared", "tunnel", "--url", f"http://127.0.0.1:{port}", "--no-autoupdate"],
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    url, deadline = None, time.time() + 40
    assert tunnel.stdout is not None
    while time.time() < deadline and url is None:
        line = tunnel.stdout.readline()
        if not line:
            break
        m = re.search(r"(https://[a-zA-Z0-9-]+\.trycloudflare\.com)", line)
        url = m.group(1) if m else None
    if not url:
        print("ERROR: no trycloudflare.com address", file=sys.stderr, flush=True)
        tunnel.terminate()
        return 1
    threading.Thread(target=lambda: [None for _ in tunnel.stdout], daemon=True).start()  # keep the pipe drained
    print(f"PAGE_URL={url}{base}/", flush=True)
    time.sleep(args.ttl)
    httpd.shutdown()
    tunnel.terminate()
    return 0


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    raise SystemExit(main())
