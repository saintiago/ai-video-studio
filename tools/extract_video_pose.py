#!/usr/bin/env python3
"""Extract smoothed 3D COCO-17 pose from any live video slice using MediaPipe Pose Landmarker
and render it cleanly as a Claudia-center + flanking AIST++ dancers 3D mannequin pre-viz."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from scipy.signal import savgol_filter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from render_mocap_dance import (
    TARGET_BPM,
    draw_mannequin_3d,
    load_aist_kpts,
    mirror_kpts,
    project_3d,
    resample_to_bpm,
)

# Map COCO-17 joint indices -> MediaPipe 33-landmark indices
COCO_FROM_MP = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]


def extract_pose_coco17(video_path: Path, t0: float, dur: float, model_path: Path, target_fps: int = 24, crop_x: tuple[float, float] = (0.0, 1.0)) -> np.ndarray:
    # Fast accurate slice via ffmpeg to avoid slow AV1 random seeks
    tmp_clip = video_path.with_name(f"_slice_{int(t0*10)}.mp4")
    subprocess.run(
        ["ffmpeg", "-y", "-ss", f"{t0:.2f}", "-t", f"{dur:.2f}", "-i", str(video_path),
         "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18", "-an", str(tmp_clip)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    cap = cv2.VideoCapture(str(tmp_clip))
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    n_src = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or int(round(dur * fps))

    opts = mp_vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=mp_vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.30,
        min_pose_presence_confidence=0.30,
        min_tracking_confidence=0.30,
    )

    frames_kpts = []
    frames_vis = []
    last_good = None
    last_vis = None

    with mp_vision.PoseLandmarker.create_from_options(opts) as detector:
        for i in range(n_src):
            ok, bgr = cap.read()
            if not ok:
                break
            h_f, w_f = bgr.shape[:2]
            x0, x1 = int(w_f * crop_x[0]), int(w_f * crop_x[1])
            bgr = bgr[:, x0:x1]
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts_ms = int(round((i / fps) * 1000.0)) + 1
            res = detector.detect_for_video(mp_img, ts_ms)
            if res.pose_world_landmarks and len(res.pose_world_landmarks) > 0:
                wlm = res.pose_world_landmarks[0]
                pts = np.zeros((17, 3), dtype=np.float32)
                vis = np.zeros(17, dtype=np.float32)
                for ci, mi in enumerate(COCO_FROM_MP):
                    lm = wlm[mi]
                    # MediaPipe world coords: X right of viewer, Y down, Z toward camera -> Y-up world
                    pts[ci] = [lm.x, -lm.y, -lm.z]
                    vis[ci] = float(getattr(lm, "visibility", 1.0))
                # Reject upside-down / flash-cut hallucinated detections where head is below shoulders or hips!
                sh_y = 0.5 * (pts[5, 1] + pts[6, 1])
                hip_y = 0.5 * (pts[11, 1] + pts[12, 1])
                if pts[0, 1] > sh_y + 0.05 and sh_y > hip_y + 0.15:
                    last_good = pts
                    last_vis = vis
            if last_good is not None:
                frames_kpts.append(last_good.copy())
                frames_vis.append(last_vis.copy())
    cap.release()
    tmp_clip.unlink(missing_ok=True)

    if len(frames_kpts) < 12:
        raise RuntimeError(f"Too few pose detections ({len(frames_kpts)}) in {video_path} @ {t0}s+{dur}s")

    k = np.stack(frames_kpts, axis=0)  # (M, 17, 3)
    v = np.stack(frames_vis, axis=0)   # (M, 17)

    # Resample to exact target_fps * dur frames
    n_out = int(round(dur * target_fps))
    src_idx = np.linspace(0, len(k) - 1, n_out)
    idx0 = np.floor(src_idx).astype(int)
    idx1 = np.minimum(idx0 + 1, len(k) - 1)
    frac = (src_idx - idx0)[:, None, None]
    k = k[idx0] * (1.0 - frac) + k[idx1] * frac
    v = v[idx0] * (1.0 - frac[:, :, 0]) + v[idx1] * frac[:, :, 0]

    # Smooth temporally with Savitzky-Golay filter to kill any MediaPipe jitter
    win = min(9, len(k) if len(k) % 2 == 1 else len(k) - 1)
    if win >= 5:
        for j in range(17):
            for ax in range(3):
                k[:, j, ax] = savgol_filter(k[:, j, ax], window_length=win, polyorder=2)

    # Normalize scale so torso height (hip->shoulder) is ~0.48m (matches AIST++ 1.70m human height!)
    sh_mid = 0.5 * (k[:, 5, :] + k[:, 6, :])
    hip_mid = 0.5 * (k[:, 11, :] + k[:, 12, :])
    torso_len = float(np.median(np.linalg.norm(sh_mid - hip_mid, axis=-1)))
    if torso_len > 0.05:
        k *= (0.48 / torso_len)

    # Center hips around (0, 0.92, 0)
    hip_mid = 0.5 * (k[:, 11, :] + k[:, 12, :])
    k[:, :, 0] -= float(np.median(hip_mid[:, 0]))
    k[:, :, 2] -= float(np.median(hip_mid[:, 2]))
    k[:, :, 1] += (0.92 - float(np.median(hip_mid[:, 1])))

    # Always ground lower legs cleanly in a commanding wide frontwoman stance under her real moving hips
    # (avoids dark-dress ankle occlusion or X-crossed fallback legs in live concert footage!)
    leg_vis = float(np.median(v[:, [13, 14, 15, 16]]))
    if leg_vis < 0.78:
        for fi in range(len(k)):
            lh, rh = k[fi, 11], k[fi, 12]
            hx = 0.5 * (lh[0] + rh[0])
            # Match each leg to the exact side (sign) of its own hip so legs NEVER cross!
            sl = 1.0 if lh[0] >= rh[0] else -1.0
            sr = -sl
            k[fi, 13] = [lh[0] + sl * 0.03, 0.48, lh[2] + 0.03]
            k[fi, 15] = [hx + sl * 0.17, 0.04, 0.05]
            k[fi, 14] = [rh[0] + sr * 0.03, 0.48, rh[2] - 0.02]
            k[fi, 16] = [hx + sr * 0.17, 0.04, -0.04]
    else:
        floor_y = float(np.percentile(np.minimum(k[:, 15, 1], k[:, 16, 1]), 5))
        k[:, :, 1] -= floor_y

    return k


def render_tarja_trio(
    k_center: np.ndarray,
    out_previz: Path,
    out_clean: Path,
    song_mp3: Path,
    title: str,
    flank_pkl: Path = ROOT / "shared/mocap/aistpp/keypoints3d/gWA_sFM_cAll_d25_mWA3_ch04.pkl",
    flank_bpm: int = 110,
    flank_start: float = 8.0,
    fps: int = 24,
):
    N = len(k_center)
    dur = N / fps
    k_flank = resample_to_bpm(load_aist_kpts(flank_pkl), flank_bpm, TARGET_BPM, start_s=flank_start, dur_s=dur, fps=fps)
    k_flank = k_flank[:N]
    hip_cf = 0.5 * (k_flank[:, 11, :] + k_flank[:, 12, :])
    k_flank[:, :, 0] -= float(np.mean(hip_cf[:, 0]))
    k_flank[:, :, 2] -= float(np.mean(hip_cf[:, 2]))
    k_flank[:, :, 0] -= 0.60 * (0.5 * (k_flank[:, 11, 0] + k_flank[:, 12, 0]))[:, None]
    k_flank_m = mirror_kpts(k_flank)

    W, H = 1280, 720
    for with_hud, target in [(False, out_clean), (True, out_previz)]:
        raw = target.with_suffix(".raw.mp4") if with_hud else target
        proc = subprocess.Popen(
            ["ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-s", f"{W}x{H}",
             "-pix_fmt", "bgr24", "-r", str(fps), "-i", "-",
             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart", str(raw)],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        assert proc.stdin is not None
        dancers = [
            (k_center,  (0.0, 0.0, -0.75), (120, 165, 245) if with_hud else (235, 238, 242), (70, 130, 255) if with_hud else (160, 225, 195)),
            (k_flank,   (-1.55, 0.0, 1.05), (210, 228, 220), (140, 235, 160)),
            (k_flank_m, (1.55, 0.0, 1.05), (210, 228, 220), (140, 235, 160)),
        ]
        for fi in range(N):
            u = fi / max(1, N - 1)
            eu = u * u * (3.0 - 2.0 * u)
            yaw = -7.0 + 14.0 * eu
            pitch = -6.0 + 3.5 * eu
            cam_dist = 3.85 - 0.85 * eu
            cam_y = 0.86 + 0.14 * eu
            img = np.full((H, W, 3), (16, 18, 14), dtype=np.uint8)
            for gx in np.linspace(-3.5, 3.5, 15):
                p0, _ = project_3d(np.array([[gx, 0, -2.5], [gx, 0, 3.0]], np.float32), yaw, pitch, cam_dist, cam_y, W, H)
                cv2.line(img, tuple(np.round(p0[0]).astype(int)), tuple(np.round(p0[1]).astype(int)), (34, 46, 36), 1, cv2.LINE_AA)
            for gz in np.linspace(-2.5, 3.0, 12):
                p0, _ = project_3d(np.array([[-3.5, 0, gz], [3.5, 0, gz]], np.float32), yaw, pitch, cam_dist, cam_y, W, H)
                cv2.line(img, tuple(np.round(p0[0]).astype(int)), tuple(np.round(p0[1]).astype(int)), (34, 46, 36), 1, cv2.LINE_AA)
            order = []
            for kpts, off, tint, accent in dancers:
                shifted = kpts[fi] + np.array(off, np.float32)[None, :]
                order.append((float(np.mean(shifted[11:13, 2])), shifted, tint, accent))
            order.sort(key=lambda x: x[0], reverse=True)
            for _, shifted, tint, accent in order:
                draw_mannequin_3d(img, shifted, yaw, pitch, cam_dist, cam_y, tint=tint, accent=accent)
            if with_hud:
                cv2.rectangle(img, (16, 14), (1120, 52), (10, 14, 18), -1)
                cv2.putText(img, title, (26, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (153, 211, 52), 2, cv2.LINE_AA)
            proc.stdin.write(img.tobytes())
        proc.stdin.close()
        proc.wait()
        if with_hud:
            subprocess.run(
                ["ffmpeg", "-y", "-i", str(raw), "-i", str(song_mp3), "-map", "0:v:0", "-map", "1:a:0",
                 "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "-shortest", str(target)],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            raw.unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--t0", type=float, required=True)
    ap.add_argument("--dur", type=float, default=5.0)
    ap.add_argument("--slug", required=True)
    ap.add_argument("--title", required=True)
    ap.add_argument("--crop-x", nargs=2, type=float, default=[0.0, 1.0])
    ap.add_argument("--model", required=True, help="MediaPipe pose landmarker file (pose_landmarker_full.task)")
    ap.add_argument("--out-dir", required=True, help="Where the keypoints and preview clips are written")
    ap.add_argument("--song", required=True, help="Song slice muxed under the preview (same length as --dur)")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    song_5s = Path(args.song)
    k = extract_pose_coco17(Path(args.video), args.t0, args.dur, Path(args.model), target_fps=24, crop_x=(args.crop_x[0], args.crop_x[1]))
    np.save(out_dir / f"{args.slug}_kpts.npy", k)
    previz = out_dir / f"{args.slug}_trio_5s.mp4"
    clean = out_dir / f"{args.slug}_clean_5s.mp4"
    render_tarja_trio(k, previz, clean, song_5s, args.title)
    print(f"[OK] Rendered Tarja 3D pose trio: {previz} ({previz.stat().st_size/1024:.0f} KB)")


if __name__ == "__main__":
    main()
