#!/usr/bin/env python3
"""
Scan extracted clip frames (`<frames-dir>/<clip>/f_*.jpg`) for single-frame
white/brightness flash spikes (a known Seedance/I2V artifact) and optionally auto-fix
them by blending their two adjacent frames.

Examples:
  # Scan every clip under a frames directory
  .venv/bin/python tools/flashscan.py --frames-dir projects/<slug>/frames

  # Auto-fix all detected spikes (keeps originals in <frames-dir>/../flash_backup/)
  .venv/bin/python tools/flashscan.py --frames-dir projects/<slug>/frames --auto-fix
"""

import argparse
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image, ImageStat


def frame_luma(path: Path) -> float:
    im = Image.open(path)
    im.draft("L", (240, 135))
    return float(ImageStat.Stat(im.convert("L")).mean[0])


def fix_frame(fs: list[Path], idx: int, backup_dir: Path, clip_name: str) -> None:
    target = fs[idx]
    backup_dir.mkdir(parents=True, exist_ok=True)
    keep = backup_dir / f"{clip_name}_{target.name}"
    if not keep.exists():
        shutil.copy2(target, keep)
    neighbors = [Image.open(fs[j]).convert("RGB") for j in (idx - 1, idx + 1) if 0 <= j < len(fs)]
    blended = Image.blend(neighbors[0], neighbors[1], 0.5) if len(neighbors) == 2 else neighbors[0]
    blended.save(target, quality=95)


def main() -> int:
    parser = argparse.ArgumentParser(description="Scan clip frames for single-frame flash spikes")
    parser.add_argument("--frames-dir", type=Path, required=True, help="Directory holding one folder of f_*.jpg frames per clip")
    parser.add_argument("--jump", type=float, default=30.0, help="Brightness jump threshold (0-255, default 30)")
    parser.add_argument("--auto-fix", action="store_true", help="Blend detected spike frames from their neighbors")
    parser.add_argument("--backup-dir", type=Path, default=None, help="Where originals of fixed frames go (default: <frames-dir>/../flash_backup)")
    parser.add_argument("clips", nargs="*", help="Optional specific clip names")
    args = parser.parse_args()
    if args.backup_dir is None:
        args.backup_dir = args.frames_dir.parent / "flash_backup"

    if not args.frames_dir.exists():
        print(f"No frames directory found at {args.frames_dir}")
        return 0

    clip_dirs = [args.frames_dir / c for c in args.clips] if args.clips else sorted(d for d in args.frames_dir.iterdir() if d.is_dir())
    hits = []
    total_frames = 0

    with ThreadPoolExecutor(max_workers=8) as pool:
        for cdir in clip_dirs:
            fs = sorted(cdir.glob("f_*.jpg"))
            if not fs:
                continue
            lumas = list(pool.map(frame_luma, fs))
            total_frames += len(fs)
            for i, val in enumerate(lumas):
                nb = [lumas[j] for j in (i - 1, i + 1) if 0 <= j < len(lumas)]
                if nb and (val - max(nb)) >= args.jump:
                    hits.append((val - max(nb), cdir.name, i, fs, val, nb))

    hits.sort(reverse=True, key=lambda x: x[0])
    for delta, cname, idx, fs, val, nb in hits:
        nb_str = " / ".join(f"{x:.1f}" for x in nb)
        print(f"  [SPIKE] {cname:<16} {fs[idx].name}  +{delta:5.1f} (luma={val:5.1f}, neighbors={nb_str})")
        if args.auto_fix:
            fix_frame(fs, idx, args.backup_dir, cname)
            print(f"          -> blended from neighbors (original saved in {args.backup_dir})")

    print(f"Scanned {total_frames} frames across {len(clip_dirs)} clip(s): {len(hits)} spike(s) >= +{args.jump:g}")
    return 1 if (hits and not args.auto_fix) else 0


if __name__ == "__main__":
    raise SystemExit(main())
