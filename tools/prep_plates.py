#!/usr/bin/env python3
"""
Pre-process still plates on GPU for the JS 2.5D motion engine:
  1. Depth map via Depth-Anything-V2 (`depth-anything/Depth-Anything-V2-Small-hf`)
     -> saved as <plate>_depth.png (grayscale depth for parallax layer separation)
  2. Zero-shot object/face bounding boxes via Grounding DINO (`IDEA-Research/grounding-dino-tiny`)
     -> saved as <plate>.meta.json (normalized [x0, y0, x1, y1] boxes for HUD tracking & keeping text off faces)

Example:
  .venv/bin/python tools/prep_plates.py projects/<slug>/plates --labels "a person. a face. a car. a screen."
"""

import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor, pipeline


def iter_plates(target: Path) -> list[Path]:
    if target.is_file():
        return [target]
    exts = {".png", ".jpg", ".jpeg", ".webp"}
    return sorted(
        p for p in target.iterdir()
        if p.suffix.lower() in exts and not p.stem.endswith("_depth")
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Compute GPU depth maps and Grounding DINO boxes for plates")
    parser.add_argument("target", type=Path, help="Plate image file or directory of plates")
    parser.add_argument("--labels", default="a person. a woman. a man. a face.", help="Dot-separated Grounding DINO labels")
    parser.add_argument("--threshold", type=float, default=0.30, help="Detection box threshold")
    parser.add_argument("--depth-model", default="depth-anything/Depth-Anything-V2-Small-hf")
    parser.add_argument("--dino-model", default="IDEA-Research/grounding-dino-tiny")
    parser.add_argument("--skip-depth", action="store_true")
    parser.add_argument("--skip-boxes", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    plates = iter_plates(args.target)
    if not plates:
        print(f"No plate images found in {args.target}")
        return 0

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Processing {len(plates)} plates on {device}...", flush=True)

    depth_pipe = None
    if not args.skip_depth:
        print(f"Loading depth model: {args.depth_model}", flush=True)
        depth_pipe = pipeline(
            task="depth-estimation",
            model=args.depth_model,
            device=0 if device == "cuda" else -1,
        )

    dino_proc = dino_model = None
    if not args.skip_boxes:
        print(f"Loading Grounding DINO: {args.dino_model}", flush=True)
        dino_proc = AutoProcessor.from_pretrained(args.dino_model)
        dino_model = AutoModelForZeroShotObjectDetection.from_pretrained(args.dino_model).to(device)

    for idx, plate in enumerate(plates, 1):
        img = Image.open(plate).convert("RGB")
        w, h = img.size
        depth_path = plate.with_name(f"{plate.stem}_depth.png")
        meta_path = plate.with_suffix(".meta.json")

        if depth_pipe is not None and (args.overwrite or not depth_path.exists()):
            out = depth_pipe(img)
            depth_img = out["depth"]
            arr = np.array(depth_img, dtype=np.float32)
            arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-8)
            Image.fromarray((arr * 255).astype(np.uint8)).resize((w, h)).save(depth_path)

        boxes = []
        if dino_model is not None and (args.overwrite or not meta_path.exists()):
            inputs = dino_proc(images=img, text=args.labels, return_tensors="pt").to(device)
            with torch.no_grad():
                outputs = dino_model(**inputs)
            results = dino_proc.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                threshold=args.threshold,
                text_threshold=args.threshold,
                target_sizes=[(h, w)],
            )[0]
            for score, label, box in zip(results["scores"], results["labels"], results["boxes"]):
                x0, y0, x1, y1 = [float(v) for v in box.tolist()]
                boxes.append({
                    "label": str(label),
                    "score": round(float(score), 3),
                    "box": [round(x0 / w, 4), round(y0 / h, 4), round(x1 / w, 4), round(y1 / h, 4)],
                })

        if args.overwrite or not meta_path.exists():
            meta = {
                "plate": plate.name,
                "width": w,
                "height": h,
                "depth": depth_path.name if depth_path.exists() else None,
                "boxes": boxes,
            }
            meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

        print(f"  [{idx}/{len(plates)}] {plate.name} -> depth={depth_path.exists()}, boxes={len(boxes)}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
