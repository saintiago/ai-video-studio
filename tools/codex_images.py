#!/usr/bin/env python3
"""Make draft pictures with Codex's built-in image tool (the owner's ChatGPT plan, no API key, no connectors).

  python3 codex_images.py <list.json> <out_dir> [--only id ...] [--jobs 3]

The list is {"plates": [{"plate": "id", "prompt": "...", "refs": ["path.png"]}]}. Existing files are skipped.
Drafts only: start frames for the video model are made with Seedream from text."""
import argparse
import json
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ASK = ("Use your built-in image generation tool to make exactly one picture and save it in the current directory "
       "as out.png. Do not write code to draw it and do not call any external API. {aspect}.\n\n{prompt}\n\n"
       "Reply with one line when the file is saved.")


def make(item: dict, out_dir: Path) -> str:
    out = out_dir / f"{item['plate']}.png"
    if out.exists():
        return f"{item['plate']}: already there"
    with tempfile.TemporaryDirectory(prefix="codex_img_") as tmp:
        cmd = ["codex", "exec", "--skip-git-repo-check", "--ephemeral", "-s", "workspace-write", "-C", tmp,
               "--disable", "apps", "--disable", "plugins", "-c", "mcp_servers={}"]
        for ref in item.get("refs", []):
            cmd += ["-i", ref]
        cmd.append("-")
        ask = ASK.format(prompt=item["prompt"], aspect=item.get("aspect", "16:9 landscape"))
        run = subprocess.run(cmd, input=ask, text=True, capture_output=True, timeout=900)
        made = Path(tmp) / "out.png"
        if not made.exists():
            return f"{item['plate']}: FAILED ({(run.stdout + run.stderr)[-300:].strip()})"
        shutil.copyfile(made, out)
    out.with_suffix(".gen.json").write_text(json.dumps({"provider": "codex image_gen (ChatGPT plan)", **item}, indent=1), encoding="utf-8")
    return f"{item['plate']}: ok"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("list", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--jobs", type=int, default=3)
    args = ap.parse_args()
    plates = json.loads(args.list.read_text(encoding="utf-8"))["plates"]
    if args.only:
        plates = [p for p in plates if p["plate"] in set(args.only)]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(args.jobs) as pool:
        for line in pool.map(lambda p: make(p, args.out_dir), plates):
            print(line, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
