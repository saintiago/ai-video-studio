#!/usr/bin/env python3
"""
Reusable Direct Video-to-3D Motion & Depth Extractor (RTX 4070 Ti CUDA, $0 local).

Given ANY reference video clip (e.g. a YouTube movie fight/dance scene):
  1. Runs Depth-Anything-V2-Small on every frame -> temporally smoothed metric depth video (`depth.mp4`).
  2. Runs multi-person Keypoint R-CNN ResNet50 FPN on every frame -> persistent multi-actor tracking
     + clean multi-person skeleton video (`pose.mp4`).
  3. Unprojects every tracked person's 17 COCO keypoints using per-joint Depth-Anything-V2 depth
     into 3D camera-space coordinates `(X, Y, Z)` (`measured_3d_tracks.json`) ready to drive
     real 3D Blender matte-clay mannequins!

Usage:
  .venv/bin/python tools/extract_scene_motion.py \
      --video shared/previs_demos/src_300/src_300_06_14.mp4 \
      --out-dir shared/previs_demos/out_300_measured
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision.models.detection import KeypointRCNN_ResNet50_FPN_Weights, keypointrcnn_resnet50_fpn
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

# COCO 17-joint skeleton edges
COCO_EDGES = [
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),     # shoulders & arms
    (5, 11), (6, 12), (11, 12),                   # torso
    (11, 13), (13, 15), (12, 14), (14, 16),       # legs
    (0, 5), (0, 6),                               # head-neck
]

TRACK_COLORS_BGR = [
    (70, 95, 255),   # Track 0: crimson/hero
    (255, 210, 75),  # Track 1: cyan
    (80, 235, 160),  # Track 2: emerald
    (80, 185, 255),  # Track 3: amber
    (240, 120, 230), # Track 4: magenta
    (210, 210, 210), # Track 5+: neutral
]


def extract_frames_24fps(video_path: Path, target_fps: int = 24) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    raw = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        raw.append(frame)
    cap.release()
    dur = len(raw) / src_fps
    n_out = max(1, int(round(dur * target_fps)))
    idxs = [min(len(raw) - 1, int(round(i * src_fps / target_fps))) for i in range(n_out)]
    return [raw[i] for i in idxs]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--score-thresh", type=float, default=0.72)
    args = ap.parse_args()

    vid_path = Path(args.video).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    t_start = time.time()
    frames_bgr = extract_frames_24fps(vid_path, args.fps)
    H, W = frames_bgr[0].shape[:2]
    N = len(frames_bgr)
    print(f"[extract] Loaded {N} frames ({W}x{H} @ {args.fps}fps) on {device}", flush=True)

    # 1. Depth-Anything-V2-Small on CUDA (relative inverse depth / disparity -> normalized smoothly!)
    print("[depth] Loading Depth-Anything-V2-Small...", flush=True)
    d_proc = AutoImageProcessor.from_pretrained("depth-anything/Depth-Anything-V2-Small-hf")
    d_model = AutoModelForDepthEstimation.from_pretrained("depth-anything/Depth-Anything-V2-Small-hf").to(device).eval()

    depths = np.empty((N, H, W), dtype=np.float32)
    bs = 12
    with torch.no_grad():
        for i in range(0, N, bs):
            batch_pil = [Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)) for f in frames_bgr[i : i + bs]]
            inp = d_proc(images=batch_pil, return_tensors="pt").to(device)
            pred = d_model(**inp).predicted_depth
            pred_rs = torch.nn.functional.interpolate(pred.unsqueeze(1), size=(H, W), mode="bicubic", align_corners=False).squeeze(1)
            depths[i : i + bs] = pred_rs.cpu().numpy()

    # Global percentile normalization + subtle temporal EMA so depth never flickers!
    lo, hi = float(np.percentile(depths, 2)), float(np.percentile(depths, 98.5))
    disp_norm = np.clip((depths - lo) / max(1e-5, hi - lo), 0.0, 1.0)
    # 3-frame temporal smoothing on disparity
    disp_smooth = disp_norm.copy()
    for i in range(1, N - 1):
        disp_smooth[i] = 0.2 * disp_norm[i - 1] + 0.6 * disp_norm[i] + 0.2 * disp_norm[i + 1]

    # Write clean grayscale depth.mp4 (universally usable as @Video1 / Depth ControlNet!)
    depth_mp4 = out_dir / "depth.mp4"
    p_d = subprocess.Popen([
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(args.fps), "-i", "-",
        "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(depth_mp4),
    ], stdin=subprocess.PIPE)
    assert p_d.stdin is not None
    for i in range(N):
        g = (disp_smooth[i] * 255.0).astype(np.uint8)
        p_d.stdin.write(cv2.cvtColor(g, cv2.COLOR_GRAY2BGR).tobytes())
    p_d.stdin.close()
    assert p_d.wait() == 0
    print(f"[depth] Saved {depth_mp4} ({time.time() - t_start:.1f}s)", flush=True)
    del d_model
    torch.cuda.empty_cache()

    # 2. Multi-person Keypoint R-CNN ResNet50 FPN on CUDA
    print("[pose] Loading Keypoint R-CNN ResNet50 FPN...", flush=True)
    weights = KeypointRCNN_ResNet50_FPN_Weights.DEFAULT
    kp_model = keypointrcnn_resnet50_fpn(weights=weights).to(device).eval()

    # Simple persistent nearest-neighbor tracker across frames
    active_tracks: dict[int, dict] = {}  # tid -> {"last_frame": i, "center": (x,y), "depth": d}
    next_tid = 0
    all_frames_tracks: list[list[dict]] = []

    pose_mp4 = out_dir / "pose.mp4"
    p_p = subprocess.Popen([
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(args.fps), "-i", "-",
        "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(pose_mp4),
    ], stdin=subprocess.PIPE)
    assert p_p.stdin is not None

    focal_px = W * 0.95  # ~35-40mm equivalent focal length
    cx, cy = W * 0.5, H * 0.5

    with torch.no_grad():
        for i in range(N):
            rgb = cv2.cvtColor(frames_bgr[i], cv2.COLOR_BGR2RGB)
            ten = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0).to(device)
            out = kp_model([ten])[0]
            scores = out["scores"].cpu().numpy()
            boxes = out["boxes"].cpu().numpy()
            kps = out["keypoints"].cpu().numpy()        # (M, 17, 3) x, y, vis
            kp_sc = out["keypoints_scores"].cpu().numpy()

            # Filter confident, reasonably sized foreground/midground actors
            dets = []
            for m in range(len(scores)):
                if scores[m] < args.score_thresh:
                    continue
                x0, y0, x1, y1 = boxes[m]
                bh = y1 - y0
                if bh < H * 0.16:  # skip tiny distant background noise
                    continue
                # Estimate person's torso depth from Depth-Anything disparity (higher disp = closer!)
                k = kps[m]
                torso_pts = k[[5, 6, 11, 12], :2]
                tx = np.clip(torso_pts[:, 0].astype(int), 0, W - 1)
                ty = np.clip(torso_pts[:, 1].astype(int), 0, H - 1)
                med_disp = float(np.median(disp_smooth[i, ty, tx]))
                # Convert relative disparity [0..1] into plausible camera depth Z_cam in meters [2.2m .. 7.5m]
                z_person = float(2.3 + (1.0 - med_disp) * 4.8)
                center = (float((x0 + x1) * 0.5), float((y0 + y1) * 0.5))
                dets.append({"score": float(scores[m]), "box": [float(x0), float(y0), float(x1), float(y1)],
                             "kps2d": k[:, :2], "kp_conf": kp_sc[m], "z_person": z_person, "center": center, "disp": med_disp})

            # Keep up to top 6 prominent warriors (sorted by score * proximity)
            dets.sort(key=lambda d: d["score"] * (0.5 + d["disp"]), reverse=True)
            dets = dets[:6]

            # Match to active tracks via greedy nearest-center distance
            used_tids = set()
            frame_actors = []
            for d in dets:
                best_tid, best_dist = None, W * 0.20
                for tid, tr in active_tracks.items():
                    if tid in used_tids or (i - tr["last_frame"]) > 8:
                        continue
                    dist = math.hypot(d["center"][0] - tr["center"][0], d["center"][1] - tr["center"][1])
                    if dist < best_dist:
                        best_dist, best_tid = dist, tid
                if best_tid is None:
                    best_tid = next_tid
                    next_tid += 1
                used_tids.add(best_tid)
                active_tracks[best_tid] = {"last_frame": i, "center": d["center"], "z": d["z_person"]}

                # Lift 17 COCO keypoints into 3D Blender camera-space (X=right, Y=depth forward, Z=up)
                # Using person's stable torso depth + clamped local joint depth delta (±0.45m) so limbs never explode in Z!
                k2 = d["kps2d"]
                j3d = np.zeros((17, 3), dtype=np.float32)
                for j in range(17):
                    u, v = float(k2[j, 0]), float(k2[j, 1])
                    ui, vi = int(np.clip(round(u), 0, W - 1)), int(np.clip(round(v), 0, H - 1))
                    j_disp = float(disp_smooth[i, vi, ui])
                    z_j = d["z_person"] + float(np.clip((d["disp"] - j_disp) * 2.2, -0.40, 0.40))
                    X = (u - cx) * z_j / focal_px
                    Z_up = -(v - cy) * z_j / focal_px
                    j3d[j] = [X, z_j, Z_up]

                frame_actors.append({
                    "tid": int(best_tid),
                    "score": round(d["score"], 3),
                    "z_depth": round(d["z_person"], 3),
                    "kps2d": np.round(k2, 1).tolist(),
                    "j3d": np.round(j3d, 4).tolist(),
                })

            all_frames_tracks.append(frame_actors)

            # Render crisp multi-person skeleton frame on dimmed depth backdrop (instant visual clarity!)
            bg_g = (disp_smooth[i] * 70.0).astype(np.uint8)
            canvas = cv2.cvtColor(bg_g, cv2.COLOR_GRAY2BGR)
            for act in sorted(frame_actors, key=lambda a: -a["z_depth"]):
                col = TRACK_COLORS_BGR[act["tid"] % len(TRACK_COLORS_BGR)]
                pts = act["kps2d"]
                for ja, jb in COCO_EDGES:
                    pa = (int(round(pts[ja][0])), int(round(pts[ja][1])))
                    pb = (int(round(pts[jb][0])), int(round(pts[jb][1])))
                    if 0 <= pa[0] < W and 0 <= pa[1] < H and 0 <= pb[0] < W and 0 <= pb[1] < H:
                        cv2.line(canvas, pa, pb, col, 3, cv2.LINE_AA)
                for j in range(17):
                    p = (int(round(pts[j][0])), int(round(pts[j][1])))
                    if 0 <= p[0] < W and 0 <= p[1] < H:
                        cv2.circle(canvas, p, 4 if j == 0 else 3, (255, 255, 255), -1, cv2.LINE_AA)
            p_p.stdin.write(canvas.tobytes())

    p_p.stdin.close()
    assert p_p.wait() == 0

    meta = {"video": str(vid_path), "width": W, "height": H, "fps": args.fps, "n_frames": N, "focal_px": focal_px, "frames": all_frames_tracks}
    tracks_json = out_dir / "measured_3d_tracks.json"
    tracks_json.write_text(json.dumps(meta), encoding="utf-8")
    total_dets = sum(len(f) for f in all_frames_tracks)
    print(f"[pose] Saved {pose_mp4} + {tracks_json} ({total_dets} person-frames across {next_tid} tracks in {time.time() - t_start:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
