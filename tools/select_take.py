#!/usr/bin/env python3
"""
Record which take of a shot goes into the edit, and put it where the assembler looks.

Drafts land as `<name>_t1.mp4`, `<name>_t2.mp4`... The assembler reads exactly one file per shot,
`<clips_dir>/<shot>_raw.mp4`. This tool makes that file from your choice and writes the choice to
`config/selects.json`, so the edit can be rebuilt and nobody has to remember which take won.

  # Use one take as it is
  .venv/bin/python tools/select_take.py --project projects/<slug> --shot sec01 --take clips_480p/sec01_t2.mp4

  # Splice: first 6.2s of take 1, then take 2 from 6.2s to its end
  .venv/bin/python tools/select_take.py --project projects/<slug> --shot sec01 \
      --splice clips_480p/sec01_t1.mp4:0:6.2 clips_480p/sec01_t2.mp4:6.2:

  # Show what is selected
  .venv/bin/python tools/select_take.py --project projects/<slug> --list

Take paths are relative to the project. A splice part is `path:in:out` in seconds; an empty `in`
means the start and an empty `out` means the end of that take. Cut a splice on a camera cut or a
moment of little motion: the two takes are different performances.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from project import clip_recipe, has_audio_stream, load_project, probe_duration_s, shot_id  # noqa: E402


def parse_part(spec: str) -> dict:
    bits = spec.split(":")
    if len(bits) != 3:
        raise SystemExit(f"Bad splice part '{spec}': expected path:in:out (in/out may be empty)")
    path, t_in, t_out = bits
    return {"src": path, "in": float(t_in) if t_in else 0.0, "out": float(t_out) if t_out else None}


def splice(parts: list[dict], proj_dir: Path, out_mp4: Path) -> None:
    """Frame-accurate concat by re-encoding (a stream copy can only cut on keyframes)."""
    with tempfile.TemporaryDirectory(prefix="splice_") as td:
        segs = []
        with_audio = all(has_audio_stream(proj_dir / p["src"]) for p in parts)
        for i, p in enumerate(parts):
            seg = Path(td) / f"seg{i}.mp4"
            cmd = ["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{p['in']:.4f}"]
            if p["out"] is not None:
                cmd += ["-t", f"{p['out'] - p['in']:.4f}"]
            cmd += ["-i", str(proj_dir / p["src"]), "-c:v", "libx264", "-preset", "medium", "-crf", "12", "-pix_fmt", "yuv420p"]
            cmd += ["-c:a", "aac", "-b:a", "256k"] if with_audio else ["-an"]
            subprocess.run(cmd + [str(seg)], check=True)
            segs.append(seg)
        listing = Path(td) / "list.txt"
        listing.write_text("".join(f"file '{s}'\n" for s in segs), encoding="utf-8")
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(listing), "-c", "copy", "-movflags", "+faststart", str(out_mp4)],
            check=True,
        )


def main() -> int:
    ap = argparse.ArgumentParser(description="Choose the take (or splice of takes) used for a shot.")
    ap.add_argument("--project", required=True, help="Path to project directory containing project.json")
    ap.add_argument("--shot", help="Shot id from the shot list")
    what = ap.add_mutually_exclusive_group()
    what.add_argument("--take", help="One take to use whole, relative to the project")
    what.add_argument("--splice", nargs="+", metavar="PATH:IN:OUT", help="Two or more parts to join in order")
    what.add_argument("--list", action="store_true", help="Print the recorded selections")
    ap.add_argument("--note", default=None, help="Why this take: kept in selects.json")
    args = ap.parse_args()

    proj_dir, cfg, shots = load_project(args.project)
    selects_path = proj_dir / "config" / "selects.json"
    selects = json.loads(selects_path.read_text(encoding="utf-8")) if selects_path.is_file() else {}

    if args.list or not (args.take or args.splice):
        if not selects:
            print("No takes selected yet.")
        for sid, sel in selects.items():
            parts = " + ".join(f"{p['src']}[{p['in']:g}:{'' if p['out'] is None else format(p['out'], 'g')}]" for p in sel["parts"])
            print(f"{sid}: {parts}" + (f"  # {sel['note']}" if sel.get("note") else ""))
        return 0

    if not args.shot:
        raise SystemExit("--shot is required with --take or --splice")
    if args.shot not in {shot_id(s) for s in shots}:
        raise SystemExit(f"Shot '{args.shot}' is not in {cfg['shots_meta']}")
    parts = [{"src": args.take, "in": 0.0, "out": None}] if args.take else [parse_part(s) for s in args.splice]
    if args.splice and len(parts) < 2:
        raise SystemExit("--splice needs at least two parts; use --take for a single take")
    for p in parts:
        src = proj_dir / p["src"]
        if not src.is_file():
            raise SystemExit(f"Take not found: {src}")
        length = probe_duration_s(src)
        if p["in"] >= length or (p["out"] is not None and not (p["in"] < p["out"] <= length + 0.05)):
            raise SystemExit(f"Part {p['src']}[{p['in']}:{p['out']}] is outside the take ({length:.2f}s)")

    out_mp4 = proj_dir / cfg["clips_dir"] / f"{args.shot}_raw.mp4"
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    whole_take = args.take is not None
    if whole_take and (proj_dir / parts[0]["src"]).resolve() == out_mp4.resolve():
        pass  # the take already is the edit clip: only record the decision
    elif whole_take:
        shutil.copy2(proj_dir / parts[0]["src"], out_mp4)
    else:
        splice(parts, proj_dir, out_mp4)

    recipes = [clip_recipe(proj_dir / p["src"]) for p in parts]
    recipe = {
        "status": "selected" if whole_take else "spliced",
        "shot": args.shot,
        "parts": parts,
        "sources": [{"src": p["src"], "job_id": r.get("job_id"), "seed": r.get("seed"), "model": r.get("model"),
                     "resolution": r.get("resolution"), "cost_usd": r.get("cost_usd")} for p, r in zip(parts, recipes)],
        # A whole take keeps its blockout length so a narrative edit can trim the paid-for tail.
        "ref_video_duration_s": recipes[0].get("ref_video_duration_s") if whole_take else None,
    }
    if not (whole_take and (proj_dir / parts[0]["src"]).resolve() == out_mp4.resolve()):
        out_mp4.with_suffix(".gen.json").write_text(json.dumps(recipe, indent=2) + "\n", encoding="utf-8")

    selects[args.shot] = {"parts": parts, "note": args.note, "selected_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    selects_path.parent.mkdir(parents=True, exist_ok=True)
    selects_path.write_text(json.dumps(selects, indent=2) + "\n", encoding="utf-8")
    print(f"{args.shot}: {out_mp4.relative_to(proj_dir)} <- " + " + ".join(p["src"] for p in parts) + f" ({probe_duration_s(out_mp4):.2f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
