#!/usr/bin/env python3
"""Render AIST++ 3D professional dance mocap sequences into beat-synced 129.20 BPM faceless 3D mannequins."""
import argparse
import json
import math
import pickle
import subprocess
from pathlib import Path

import cv2
import numpy as np

# Official AIST++ music BPMs (source: Google AIST++ dataset)
AIST_MUSIC_BPM = {
    "mBR0": 80, "mBR1": 90, "mBR2": 100, "mBR3": 110, "mBR4": 120, "mBR5": 130,
    "mPO0": 80, "mPO1": 90, "mPO2": 100, "mPO3": 110, "mPO4": 120, "mPO5": 130,
    "mLO0": 80, "mLO1": 90, "mLO2": 100, "mLO3": 110, "mLO4": 120, "mLO5": 130,
    "mMH0": 80, "mMH1": 90, "mMH2": 100, "mMH3": 110, "mMH4": 120, "mMH5": 130,
    "mLH0": 80, "mLH1": 90, "mLH2": 100, "mLH3": 110, "mLH4": 120, "mLH5": 130,
    "mHO0": 110, "mHO1": 115, "mHO2": 120, "mHO3": 125, "mHO4": 130, "mHO5": 135,
    "mWA0": 80, "mWA1": 90, "mWA2": 100, "mWA3": 110, "mWA4": 120, "mWA5": 130,
    "mKR0": 80, "mKR1": 90, "mKR2": 100, "mKR3": 110, "mKR4": 120, "mKR5": 130,
    "mJS0": 80, "mJS1": 90, "mJS2": 100, "mJS3": 110, "mJS4": 120, "mJS5": 130,
    "mJB0": 80, "mJB1": 90, "mJB2": 100, "mJB3": 110, "mJB4": 120, "mJB5": 130,
}

GENRE_NAMES = {
    "gPO": "Popping",
    "gHO": "House",
    "gLO": "Locking",
    "gKR": "Krump",
    "gWA": "Waacking",
    "gMH": "Middle Hip-Hop",
    "gLH": "LA Hip-Hop",
    "gJS": "Street Jazz",
    "gBR": "Break",
    "gJB": "Ballet Jazz",
}

TARGET_BPM = 129.20


def load_aist_kpts(pkl_path: Path) -> np.ndarray:
    """Return normalized 3D COCO-17 keypoints (N, 17, 3) at 60 FPS with Y-up and feet grounded at Y=0."""
    with pkl_path.open("rb") as f:
        data = pickle.load(f)
    kpts = data.get("keypoints3d_optim")
    if kpts is None:
        kpts = data["keypoints3d"]
    kpts = np.asarray(kpts, dtype=np.float32)  # (N, 17, 3), AIST++ is in cm with Y-up!
    # Check scale (cm -> meters if > 10)
    span = np.nanpercentile(kpts[:, :, 1], 95) - np.nanpercentile(kpts[:, :, 1], 5)
    if span > 10.0:
        kpts = kpts / 100.0
    # Center X/Z at median hip over clip, ground min ankle Y to 0
    hips = 0.5 * (kpts[:, 11, :] + kpts[:, 12, :])
    kpts[:, :, 0] -= np.median(hips[:, 0])
    kpts[:, :, 2] -= np.median(hips[:, 2])
    floor_y = np.percentile(np.minimum(kpts[:, 15, 1], kpts[:, 16, 1]), 5)
    kpts[:, :, 1] -= floor_y
    return kpts


def resample_to_bpm(kpts60: np.ndarray, src_bpm: float, target_bpm: float,
                    start_s: float, dur_s: float, fps: int = 24) -> np.ndarray:
    """Time-warp 60fps 3D mocap so src_bpm matches target_bpm cleanly."""
    rate_scale = target_bpm / float(src_bpm)
    n_out = int(round(dur_s * fps))
    t_out = np.arange(n_out, dtype=np.float32) / fps
    src_frames = (start_s + t_out * rate_scale) * 60.0
    max_f = len(kpts60) - 1.001
    src_frames = np.clip(src_frames, 0.0, max_f)
    idx0 = np.floor(src_frames).astype(np.int32)
    frac = (src_frames - idx0)[:, None, None]
    out = kpts60[idx0] * (1.0 - frac) + kpts60[idx0 + 1] * frac
    # Smooth lightly to avoid any sub-frame jitter
    if len(out) >= 3:
        out[1:-1] = 0.2 * out[:-2] + 0.6 * out[1:-1] + 0.2 * out[2:]
    return out


def mirror_kpts(kpts: np.ndarray) -> np.ndarray:
    m = kpts.copy()
    m[:, :, 0] *= -1.0
    for a, b in [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16)]:
        m[:, [a, b], :] = m[:, [b, a], :]
    return m


def make_poised_center(n_frames: int, fps: int = 24) -> np.ndarray:
    """Create a calm, sovereign poised female silhouette (subtle runway pose, slow chin tilt & gentle hip shift)."""
    k = np.zeros((n_frames, 17, 3), dtype=np.float32)
    for fi in range(n_frames):
        t = fi / fps
        sway = 0.025 * math.sin(2 * math.pi * t / 3.72)  # slow half-time sovereign poise
        tilt = 0.015 * math.sin(2 * math.pi * t / 1.86)
        # Base standing proportions in meters (height ~1.70m)
        # Head/face cluster (0..4)
        hx, hy, hz = sway * 1.1 + tilt, 1.56, 0.02
        for j in range(5):
            k[fi, j] = [hx, hy, hz]
        # Shoulders (5=L, 6=R)
        k[fi, 5] = [-0.17 + sway, 1.38, 0.0]
        k[fi, 6] = [0.17 + sway, 1.37, 0.01]
        # Left hand poised gently on hip, right arm relaxed / slight poised lift
        k[fi, 7] = [-0.27 + sway, 1.15, -0.02]
        k[fi, 9] = [-0.15 + sway, 0.96, 0.04]
        arm_lift = 0.05 * math.sin(2 * math.pi * t / 3.72)
        k[fi, 8] = [0.24 + sway, 1.12 + arm_lift, 0.02]
        k[fi, 10] = [0.22 + sway, 0.88 + arm_lift * 1.4, 0.05]
        # Hips (11=L, 12=R)
        k[fi, 11] = [-0.10 + sway * 1.3, 0.92, 0.0]
        k[fi, 12] = [0.10 + sway * 1.3, 0.91, 0.0]
        # Confident runway stance legs (one foot slightly forward)
        k[fi, 13] = [-0.11 + sway * 0.5, 0.48, 0.06]
        k[fi, 15] = [-0.12, 0.05, 0.10]
        k[fi, 14] = [0.11 + sway * 0.5, 0.48, -0.04]
        k[fi, 16] = [0.13, 0.05, -0.08]
    return k


def project_3d(pts: np.ndarray, yaw_deg: float, pitch_deg: float, cam_dist: float,
               cam_y: float, W: int, H: int, focal: float = 950.0) -> tuple[np.ndarray, np.ndarray]:
    """Project (M, 3) world coords (Y-up) into 2D screen pixels + camera depth Z."""
    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)

    # Rotate around Y (yaw)
    x1 = pts[:, 0] * cy + pts[:, 2] * sy
    y1 = pts[:, 1] - cam_y
    z1 = -pts[:, 0] * sy + pts[:, 2] * cy

    # Translate camera back along +Z
    z_cam = z1 + cam_dist
    # Pitch around X
    y2 = y1 * cp - (z_cam - cam_dist) * sp
    z2 = y1 * sp + (z_cam - cam_dist) * cp + cam_dist
    z2 = np.maximum(z2, 0.25)

    u = W * 0.5 + focal * (x1 / z2)
    v = H * 0.52 - focal * (y2 / z2)
    return np.stack([u, v], axis=-1), z2


def draw_mannequin_3d(img: np.ndarray, kpts_3d: np.ndarray, yaw_deg: float, pitch_deg: float,
                      cam_dist: float, cam_y: float, tint=(235, 238, 242), accent=(140, 225, 195)):
    """Draw a clean, depth-sorted, 3D-shaded faceless mannequin onto BGR img."""
    H, W = img.shape[:2]
    # Add synthetic head-center (idx 17), neck (idx 18), pelvis (idx 19)
    head = np.mean(kpts_3d[0:5], axis=0, keepdims=True)
    neck = 0.5 * (kpts_3d[5:6] + kpts_3d[6:7])
    pelvis = 0.5 * (kpts_3d[11:12] + kpts_3d[12:13])
    pts = np.concatenate([kpts_3d, head, neck, pelvis], axis=0)
    uv, depth = project_3d(pts, yaw_deg, pitch_deg, cam_dist, cam_y, W, H)

    # Build drawable primitives sorted back-to-front by average depth
    # (depth_val, kind, payload)
    prims = []

    # Torso quad
    torso_idx = [5, 6, 12, 11]
    prims.append((float(np.mean(depth[torso_idx])), "poly", torso_idx))

    # Limbs: (a, b, base_radius_m) — sleek realistic proportions
    limbs = [
        (18, 17, 0.036),  # neck
        (5, 7, 0.038), (7, 9, 0.029),    # L arm
        (6, 8, 0.038), (8, 10, 0.029),   # R arm
        (11, 13, 0.056), (13, 15, 0.040),  # L leg
        (12, 14, 0.056), (14, 16, 0.040),  # R leg
    ]
    for a, b, rad_m in limbs:
        d_avg = 0.5 * (depth[a] + depth[b])
        prims.append((float(d_avg), "limb", (a, b, rad_m)))

    # Faceless oval head
    prims.append((float(depth[17]) - 0.02, "head", 17))

    # Sort descending depth (farthest first)
    prims.sort(key=lambda x: x[0], reverse=True)

    def shade(col, z):
        # Closer -> brighter, farther -> slightly dimmer for clear 3D readability
        f = float(np.clip(1.22 - (z - 2.2) * 0.14, 0.55, 1.15))
        return tuple(int(np.clip(c * f, 0, 255)) for c in col)

    for z_val, kind, payload in prims:
        col = shade(tint, z_val)
        if kind == "poly":
            poly = np.round(uv[payload]).astype(np.int32)
            cv2.fillConvexPoly(img, poly, col, lineType=cv2.LINE_AA)
            cv2.polylines(img, [poly], True, shade(accent, z_val), 2, lineType=cv2.LINE_AA)
        elif kind == "limb":
            a, b, rad_m = payload
            pa = (int(round(uv[a, 0])), int(round(uv[a, 1])))
            pb = (int(round(uv[b, 0])), int(round(uv[b, 1])))
            r_px = max(3, int(round(950.0 * rad_m / max(0.5, z_val))))
            cv2.line(img, pa, pb, col, r_px * 2, lineType=cv2.LINE_AA)
            cv2.circle(img, pa, r_px, col, -1, lineType=cv2.LINE_AA)
            cv2.circle(img, pb, r_px, col, -1, lineType=cv2.LINE_AA)
            # Subtle joint marker
            cv2.circle(img, pa, max(2, r_px // 3), shade(accent, z_val), -1, lineType=cv2.LINE_AA)
        elif kind == "head":
            j = payload
            p = (int(round(uv[j, 0])), int(round(uv[j, 1])))
            rx = max(6, int(round(950.0 * 0.095 / max(0.5, z_val))))
            ry = max(8, int(round(950.0 * 0.120 / max(0.5, z_val))))
            cv2.ellipse(img, p, (rx, ry), 0, 0, 360, shade((245, 248, 250), z_val), -1, lineType=cv2.LINE_AA)


def render_clip(
    dancers: list[tuple[np.ndarray, tuple[float, float, float], tuple[int, int, int], tuple[int, int, int]]],
    out_mp4: Path,
    audio_mp3: Path | None = None,
    label: str = "",
    yaw_start: float = 0.0,
    yaw_end: float = 0.0,
    pitch_deg: float = -4.0,
    cam_dist: float = 3.55,
    cam_y: float = 0.92,
    fps: int = 24,
    W: int = 1280,
    H: int = 720,
) -> None:
    """Render list of (kpts[N,17,3], (ox,oy,oz), tint_bgr, accent_bgr) into H.264 MP4."""
    n_frames = min(len(d[0]) for d in dancers)
    raw_mp4 = out_mp4.with_suffix(".raw.mp4")

    # Draw via pipe directly to ffmpeg for speed
    cmd = [
        "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{W}x{H}", "-pix_fmt", "bgr24", "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "19", "-movflags", "+faststart",
        str(raw_mp4 if audio_mp3 else out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    assert proc.stdin is not None

    for fi in range(n_frames):
        u = fi / max(1, n_frames - 1)
        yaw = yaw_start + (yaw_end - yaw_start) * u
        img = np.full((H, W, 3), (18, 20, 14), dtype=np.uint8)  # dark Matrix-charcoal BGR

        # Draw perspective floor grid lines at Y=0
        for gx in np.linspace(-3.0, 3.0, 13):
            p0, _ = project_3d(np.array([[gx, 0.0, -2.5], [gx, 0.0, 2.5]], dtype=np.float32), yaw, pitch_deg, cam_dist, cam_y, W, H)
            cv2.line(img, tuple(np.round(p0[0]).astype(int)), tuple(np.round(p0[1]).astype(int)), (34, 44, 34), 1, cv2.LINE_AA)
        for gz in np.linspace(-2.5, 2.5, 11):
            p0, _ = project_3d(np.array([[-3.0, 0.0, gz], [3.0, 0.0, gz]], dtype=np.float32), yaw, pitch_deg, cam_dist, cam_y, W, H)
            cv2.line(img, tuple(np.round(p0[0]).astype(int)), tuple(np.round(p0[1]).astype(int)), (34, 44, 34), 1, cv2.LINE_AA)

        # Sort dancers back-to-front by Z offset (after yaw)
        order = []
        for idx, (kpts, off, tint, accent) in enumerate(dancers):
            shifted = kpts[fi] + np.array(off, dtype=np.float32)[None, :]
            hip_z = float(np.mean(shifted[11:13, 2]))
            order.append((hip_z, shifted, tint, accent))
        order.sort(key=lambda x: x[0], reverse=True)

        for _, shifted, tint, accent in order:
            draw_mannequin_3d(img, shifted, yaw, pitch_deg, cam_dist, cam_y, tint=tint, accent=accent)

        if label:
            cv2.rectangle(img, (16, 14), (16 + min(W - 32, len(label) * 13 + 28), 52), (10, 14, 18), -1)
            cv2.putText(img, label, (28, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (153, 211, 52), 2, cv2.LINE_AA)

        proc.stdin.write(img.tobytes())

    proc.stdin.close()
    proc.wait()

    if audio_mp3:
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", str(raw_mp4), "-i", str(audio_mp3),
                "-map", "0:v:0", "-map", "1:a:0",
                "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "-shortest",
                str(out_mp4),
            ],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        raw_mp4.unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aist-dir", default="shared/mocap/aistpp/keypoints3d")
    ap.add_argument("--out-dir", required=True, help="e.g. projects/<slug>/mocap_clips")
    ap.add_argument("--song", required=True, help="The project master track")
    ap.add_argument("--t0", type=float, required=True, help="Start of the song window the dance is cut to (seconds)")
    ap.add_argument("--dur", type=float, default=4.5)
    args = ap.parse_args()

    aist_dir = Path(args.aist_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Slice real 129.20 BPM Chorus 1 song window
    song_slice = out_dir / "chorus_129bpm.mp3"
    subprocess.run(
        ["ffmpeg", "-y", "-ss", str(args.t0), "-t", str(args.dur), "-i", args.song,
         "-c:a", "libmp3lame", "-q:a", "2", str(song_slice)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )

    # Pick top high-energy, front-facing FULL CHOREOGRAPHY (sFM) sequences across 4 Berlin-EBM genres near 120-135 BPM!
    wanted = [
        ("01_popping_robotic", "gPO", ["mPO5", "mPO4", "mPO3"], "1. AIST++ Popping (129.2 BPM) · Sharp Robotic Industrial Pops"),
        ("02_house_berlin_rave", "gHO", ["mHO4", "mHO5", "mHO3"], "2. AIST++ House (129.2 BPM) · Hypnotic Berlin Club Footwork"),
        ("03_waacking_angular", "gWA", ["mWA5", "mWA4", "mWA3"], "3. AIST++ Waacking (129.2 BPM) · Razor Geometric Arm Slashes"),
        ("04_krump_heavy_stomp", "gKR", ["mKR5", "mKR4", "mKR3"], "4. AIST++ Krump (129.2 BPM) · Heavy Aggressive Industrial Stomp"),
    ]

    catalog = []
    chosen_for_combo = None

    for slug, genre, musics, title in wanted:
        cands = []
        for mcode in musics:
            cands.extend(sorted(aist_dir.glob(f"{genre}_sFM_*_{mcode}_*.pkl")))
        if len(cands) < 4:
            for mcode in musics:
                cands.extend(sorted(aist_dir.glob(f"{genre}_sBM_*_{mcode}_*.pkl")))
        # Score candidates for expressive upright arm+leg choreography (skip static arms or floor rolls)
        best = None
        for pkl in cands[:36]:
            try:
                k = load_aist_kpts(pkl)
                if len(k) < 480:
                    continue
                # Scan 3 candidate start offsets (2s, 5s, 8s) for the punchiest 4.5s window
                for start_s in (2.0, 5.0, 8.0):
                    f0 = int(start_s * 60)
                    f1 = f0 + 270
                    if f1 >= len(k):
                        continue
                    w = k[f0:f1]
                    if float(np.percentile(w[:, 0, 1], 10)) < 1.25:
                        continue
                    # Measure arm expressiveness (wrist height & lateral spread) + leg motion
                    w_l, w_r = w[:, 9, :], w[:, 10, :]
                    sh_y = np.mean(0.5 * (w[:, 5, 1] + w[:, 6, 1]))
                    arm_range = float(np.ptp(w_l[:, 0]) + np.ptp(w_r[:, 0]) + np.ptp(w_l[:, 1]) + np.ptp(w_r[:, 1]))
                    above_sh = float(np.mean((w_l[:, 1] > sh_y - 0.1) | (w_r[:, 1] > sh_y - 0.1)))
                    vel = float(np.mean(np.linalg.norm(np.diff(w[:, [7, 8, 9, 10, 13, 14, 15, 16], :], axis=0), axis=-1)))
                    # Penalize excessive X-wandering off stage
                    drift = float(np.ptp(0.5 * (w[:, 11, 0] + w[:, 12, 0])))
                    if drift > 3.2:
                        continue
                    score = arm_range * (0.6 + above_sh) * min(vel / 0.028, 1.3)
                    if best is None or score > best[0]:
                        best = (score, pkl, k, start_s)
            except Exception:
                continue

        if best is None:
            print(f"[WARN] No candidate for {slug}")
            continue

        _, pkl, k60, best_start = best
        parts = pkl.stem.split("_")
        mcode = next((p for p in parts if p.startswith("m") and len(p) == 4), "mPO5")
        src_bpm = AIST_MUSIC_BPM.get(mcode, 130)
        k24 = resample_to_bpm(k60, src_bpm, TARGET_BPM, start_s=best_start, dur_s=args.dur, fps=24)
        # Re-center this exact 4.5s window cleanly so dancer stays centered on stage
        hip_c = 0.5 * (k24[:, 11, :] + k24[:, 12, :])
        k24[:, :, 0] -= float(np.mean(hip_c[:, 0]))
        k24[:, :, 2] -= float(np.mean(hip_c[:, 2]))

        out_mp4 = out_dir / f"{slug}.mp4"
        k24_m = mirror_kpts(k24)
        render_clip(
            [
                (k24, (-0.95, 0.0, 0.25), (225, 232, 238), (160, 230, 120)),
                (k24_m, (0.95, 0.0, 0.25), (225, 232, 238), (160, 230, 120)),
            ],
            out_mp4=out_mp4,
            audio_mp3=song_slice,
            label=f"{title} [{pkl.stem}]",
            yaw_start=-6.0,
            yaw_end=6.0,
            cam_dist=4.15,
        )
        catalog.append({"slug": slug, "title": title, "source": pkl.stem, "src_bpm": src_bpm, "file": out_mp4.name})
        print(f"[OK] {out_mp4.name} <- {pkl.stem}@{best_start}s ({src_bpm} BPM -> {TARGET_BPM} BPM)")

        if slug == "03_waacking_angular" or (chosen_for_combo is None):
            chosen_for_combo = (pkl.stem, src_bpm, k24)

    # 5th preview: THE HERO STAGING — Poised Claudia front-center + TWO synchronized AIST++ nameless dancers flanking behind her!
    if chosen_for_combo is not None:
        src_name, src_bpm, k_flank = chosen_for_combo
        # Dampen X-translation slightly so flankers never clip behind Claudia's shoulders
        k_f = k_flank.copy()
        hip_x = 0.5 * (k_f[:, 11, 0] + k_f[:, 12, 0])
        k_f[:, :, 0] -= 0.55 * hip_x[:, None]
        k_center = make_poised_center(len(k_f), fps=24)
        k_f_m = mirror_kpts(k_f)
        out_combo = out_dir / "05_claudia_poised_plus_flank_dancers.mp4"
        title_c = "5. HERO LAYOUT: Poised Claudia Center + 2 Synced AIST++ Rave Dancers Behind"
        render_clip(
            [
                (k_center, (0.0, 0.0, -0.55), (120, 165, 245), (70, 130, 255)),
                (k_f, (-1.45, 0.0, 0.90), (210, 228, 220), (140, 235, 160)),
                (k_f_m, (1.45, 0.0, 0.90), (210, 228, 220), (140, 235, 160)),
            ],
            out_mp4=out_combo,
            audio_mp3=song_slice,
            label=title_c,
            yaw_start=-4.0,
            yaw_end=4.0,
            pitch_deg=-5.0,
            cam_dist=3.95,
        )
        catalog.append({
            "slug": "05_claudia_poised_plus_flank_dancers",
            "title": title_c,
            "source": f"Poised Center + {src_name} x2",
            "src_bpm": src_bpm,
            "file": out_combo.name,
        })
        print(f"[OK] {out_combo.name}")

    (out_dir / "catalog.json").write_text(json.dumps(catalog, indent=2), encoding="utf-8")
    print("Catalog saved:", len(catalog), "previews")


if __name__ == "__main__":
    main()
