#!/usr/bin/env python3
"""Render AIST++ 24-joint SMPL motions (with articulated wrists/hands AND ankles/feet!)
using pure NumPy Rodrigues forward kinematics + true 3D look-at dramatic camera flyovers."""
import json
import math
import pickle
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from render_mocap_dance import AIST_MUSIC_BPM, TARGET_BPM

# Standard SMPL 24-joint parent hierarchy
SMPL_PARENTS = [
    -1,  # 0: Pelvis
     0,  # 1: L_Hip
     0,  # 2: R_Hip
     0,  # 3: Spine1
     1,  # 4: L_Knee
     2,  # 5: R_Knee
     3,  # 6: Spine2
     4,  # 7: L_Ankle
     5,  # 8: R_Ankle
     6,  # 9: Spine3
     7,  # 10: L_Foot (Toe)
     8,  # 11: R_Foot (Toe)
     9,  # 12: Neck
     9,  # 13: L_Collar
     9,  # 14: R_Collar
    12,  # 15: Head
    13,  # 16: L_Shoulder
    14,  # 17: R_Shoulder
    16,  # 18: L_Elbow
    17,  # 19: R_Elbow
    18,  # 20: L_Wrist
    19,  # 21: R_Wrist
    20,  # 22: L_Hand
    21,  # 23: R_Hand
]

# Standard neutral SMPL T-pose bone offsets in meters (Y-up, +Z forward, +X subject's left)
SMPL_OFFSETS = np.array([
    [ 0.000,  0.000,  0.000],  # 0: Pelvis
    [ 0.095, -0.065,  0.000],  # 1: L_Hip
    [-0.095, -0.065,  0.000],  # 2: R_Hip
    [ 0.000,  0.115, -0.015],  # 3: Spine1
    [ 0.015, -0.415,  0.000],  # 4: L_Knee
    [-0.015, -0.415,  0.000],  # 5: R_Knee
    [ 0.000,  0.145,  0.005],  # 6: Spine2
    [-0.010, -0.405, -0.025],  # 7: L_Ankle
    [ 0.010, -0.405, -0.025],  # 8: R_Ankle
    [ 0.000,  0.135,  0.015],  # 9: Spine3
    [ 0.020, -0.060,  0.145],  # 10: L_Foot (Toe forward +Z!)
    [-0.020, -0.060,  0.145],  # 11: R_Foot (Toe forward +Z!)
    [ 0.000,  0.160,  0.010],  # 12: Neck
    [ 0.080,  0.095, -0.010],  # 13: L_Collar
    [-0.080,  0.095, -0.010],  # 14: R_Collar
    [ 0.000,  0.115,  0.025],  # 15: Head
    [ 0.115,  0.020, -0.015],  # 16: L_Shoulder
    [-0.115,  0.020, -0.015],  # 17: R_Shoulder
    [ 0.255, -0.010, -0.015],  # 18: L_Elbow
    [-0.255, -0.010, -0.015],  # 19: R_Elbow
    [ 0.245,  0.000,  0.005],  # 20: L_Wrist
    [-0.245,  0.000,  0.005],  # 21: R_Wrist
    [ 0.105, -0.005,  0.010],  # 22: L_Hand (articulated palm/fingers!)
    [-0.105, -0.005,  0.010],  # 23: R_Hand (articulated palm/fingers!)
], dtype=np.float32)


def rodrigues_batch(aa: np.ndarray) -> np.ndarray:
    """Convert (..., 3) axis-angle vectors to (..., 3, 3) rotation matrices."""
    theta = np.linalg.norm(aa, axis=-1, keepdims=True)
    safe_t = np.where(theta < 1e-6, 1.0, theta)
    k = aa / safe_t
    kx, ky, kz = k[..., 0], k[..., 1], k[..., 2]
    z = np.zeros_like(kx)
    K = np.stack([
        np.stack([z, -kz, ky], axis=-1),
        np.stack([kz, z, -kx], axis=-1),
        np.stack([-ky, kx, z], axis=-1),
    ], axis=-2)
    ct = np.cos(theta)[..., None]
    st = np.sin(theta)[..., None]
    I = np.broadcast_to(np.eye(3, dtype=np.float32), K.shape)
    R = I + st * K + (1.0 - ct) * (K @ K)
    return R


def load_smpl_joints24(pkl_path: Path) -> np.ndarray:
    """Load AIST++ SMPL motion pkl and compute exact 24-joint 3D positions (N, 24, 3) at 60 FPS in meters."""
    with pkl_path.open("rb") as f:
        d = pickle.load(f)
    poses = np.asarray(d["smpl_poses"], dtype=np.float32).reshape(-1, 24, 3)
    trans = np.asarray(d["smpl_trans"], dtype=np.float32)
    scale = float(np.asarray(d["smpl_scaling"]).reshape(-1)[0])
    # AIST++ smpl_trans is in raw camera scale (~cm * scale); normalize trans by scale -> meters
    if scale > 10.0:
        trans = trans / scale

    N = len(poses)
    R_local = rodrigues_batch(poses)  # (N, 24, 3, 3)
    R_glob = np.zeros((N, 24, 3, 3), dtype=np.float32)
    J = np.zeros((N, 24, 3), dtype=np.float32)

    R_glob[:, 0] = R_local[:, 0]
    J[:, 0] = trans
    for j in range(1, 24):
        p = SMPL_PARENTS[j]
        R_glob[:, j] = R_glob[:, p] @ R_local[:, j]
        off = SMPL_OFFSETS[j]
        J[:, j] = J[:, p] + np.einsum("nij,j->ni", R_glob[:, p], off)

    # Center horizontally around root median and ground feet cleanly to Y=0
    J[:, :, 0] -= float(np.median(J[:, 0, 0]))
    J[:, :, 2] -= float(np.median(J[:, 0, 2]))
    floor_y = float(np.percentile(np.minimum(J[:, 10, 1], J[:, 11, 1]), 3))
    J[:, :, 1] -= floor_y
    return J


def resample_j24(j60: np.ndarray, src_bpm: float, target_bpm: float, start_s: float, dur_s: float, fps: int = 24) -> np.ndarray:
    rate = target_bpm / float(src_bpm)
    n_out = int(round(dur_s * fps))
    t_out = np.arange(n_out, dtype=np.float32) / fps
    sf = np.clip((start_s + t_out * rate) * 60.0, 0.0, len(j60) - 1.001)
    i0 = np.floor(sf).astype(np.int32)
    fr = (sf - i0)[:, None, None]
    out = j60[i0] * (1.0 - fr) + j60[i0 + 1] * fr
    return out


W, H, FOCAL = 1280, 720, 920.0


def make_lookat(az_deg, el_deg, radius, target=(0.0, 0.95, 0.0)):
    az, el = math.radians(az_deg), math.radians(el_deg)
    tgt = np.array(target, dtype=np.float32)
    cam = tgt + radius * np.array([math.cos(el) * math.sin(az), math.sin(el), math.cos(el) * math.cos(az)], dtype=np.float32)
    fwd = tgt - cam
    fwd /= max(1e-6, float(np.linalg.norm(fwd)))
    right = np.cross(fwd, np.array([0.0, 1.0, 0.0], dtype=np.float32))
    if np.linalg.norm(right) < 1e-4:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    right /= float(np.linalg.norm(right))
    up = np.cross(right, fwd)
    return cam, right, up, fwd


def proj(pts, cam, right, up, fwd):
    rel = pts - cam[None, :]
    x, y, z = rel @ right, rel @ up, rel @ fwd
    zc = np.maximum(z, 0.25)
    return np.stack([W * 0.5 + FOCAL * (x / zc), H * 0.50 - FOCAL * (y / zc)], axis=-1), z


def draw_env(img, cam, right, up, fwd):
    for gx in np.linspace(-4.5, 4.5, 19):
        p, z = proj(np.array([[gx, 0, -4.5], [gx, 0, 4.5]], np.float32), cam, right, up, fwd)
        if np.all(z > 0.35):
            col = (48, 76, 52) if abs(gx) < 0.01 else (26, 40, 30)
            cv2.line(img, tuple(np.round(p[0]).astype(int)), tuple(np.round(p[1]).astype(int)), col, 1, cv2.LINE_AA)
    for gz in np.linspace(-4.5, 4.5, 19):
        p, z = proj(np.array([[-4.5, 0, gz], [4.5, 0, gz]], np.float32), cam, right, up, fwd)
        if np.all(z > 0.35):
            col = (48, 76, 52) if abs(gz) < 0.01 else (26, 40, 30)
            cv2.line(img, tuple(np.round(p[0]).astype(int)), tuple(np.round(p[1]).astype(int)), col, 1, cv2.LINE_AA)
    ring = np.array([[2.2 * math.cos(a), 0.01, 2.2 * math.sin(a)] for a in np.linspace(0, 2 * math.pi, 49)], np.float32)
    pr, zr = proj(ring, cam, right, up, fwd)
    for i in range(len(ring) - 1):
        if zr[i] > 0.35 and zr[i + 1] > 0.35:
            cv2.line(img, tuple(np.round(pr[i]).astype(int)), tuple(np.round(pr[i + 1]).astype(int)), (80, 175, 110), 2, cv2.LINE_AA)
    for a in np.linspace(0, 2 * math.pi, 8, endpoint=False):
        px, pz = 3.2 * math.cos(a), 3.2 * math.sin(a)
        p, z = proj(np.array([[px, 0, pz], [px, 3.6, pz]], np.float32), cam, right, up, fwd)
        if np.all(z > 0.35):
            cv2.line(img, tuple(np.round(p[0]).astype(int)), tuple(np.round(p[1]).astype(int)), (60, 125, 85), 2, cv2.LINE_AA)


def draw_smpl24_dancer(img, j24, cam, right, up, fwd):
    """Draw sleek 24-joint SMPL dancer WITH articulated wrists/hands AND articulated ankles/feet!"""
    uv, depth = proj(j24, cam, right, up, fwd)
    prims = []

    # Torso quad (L_Shoulder, R_Shoulder, R_Hip, L_Hip)
    torso = [16, 17, 2, 1]
    prims.append((float(np.mean(depth[torso])), "poly", torso))

    # Full 24-joint limbs including hands (20->22, 21->23) and feet/boots (7->10, 8->11)!
    limbs = [
        (0, 3, 0.055), (3, 6, 0.055), (6, 9, 0.055), (9, 12, 0.036), (12, 15, 0.034),
        (13, 16, 0.042), (14, 17, 0.042),
        (16, 18, 0.036), (18, 20, 0.028), (20, 22, 0.024),   # L arm + ARTICULATED HAND!
        (17, 19, 0.036), (19, 21, 0.028), (21, 23, 0.024),   # R arm + ARTICULATED HAND!
        (1, 4, 0.054), (4, 7, 0.038), (7, 10, 0.034),        # L leg + ARTICULATED FOOT!
        (2, 5, 0.054), (5, 8, 0.038), (8, 11, 0.034),        # R leg + ARTICULATED FOOT!
    ]
    for a, b, rad in limbs:
        is_hand_or_foot = (a, b) in ((20, 22), (21, 23), (7, 10), (8, 11))
        prims.append((float(0.5 * (depth[a] + depth[b])), "handfoot" if is_hand_or_foot else "limb", (a, b, rad)))

    prims.append((float(depth[15]) - 0.02, "head", 15))
    prims.sort(key=lambda x: x[0], reverse=True)

    tint = (232, 238, 245)
    hf_tint = (155, 242, 195)   # Subtle emerald-bright highlight on articulated hands & feet!
    acc = (120, 225, 165)

    def shade(c, z):
        f = float(np.clip(1.22 - (z - 2.2) * 0.12, 0.55, 1.15))
        return tuple(int(np.clip(v * f, 0, 255)) for v in c)

    for zv, kind, pl in prims:
        if kind == "poly":
            poly = np.round(uv[pl]).astype(np.int32)
            cv2.fillConvexPoly(img, poly, shade(tint, zv), lineType=cv2.LINE_AA)
            cv2.polylines(img, [poly], True, shade(acc, zv), 2, lineType=cv2.LINE_AA)
        elif kind in ("limb", "handfoot"):
            a, b, rad = pl
            pa, pb = tuple(np.round(uv[a]).astype(int)), tuple(np.round(uv[b]).astype(int))
            r = max(3, int(round(FOCAL * rad / max(0.5, zv))))
            col = shade(hf_tint if kind == "handfoot" else tint, zv)
            cv2.line(img, pa, pb, col, r * 2, lineType=cv2.LINE_AA)
            cv2.circle(img, pa, r, col, -1, lineType=cv2.LINE_AA)
            cv2.circle(img, pb, max(2, int(r * 0.85)), col, -1, lineType=cv2.LINE_AA)
            cv2.circle(img, pa, max(2, r // 3), shade(acc, zv), -1, lineType=cv2.LINE_AA)
        elif kind == "head":
            p = tuple(np.round(uv[pl]).astype(int))
            rx = max(6, int(round(FOCAL * 0.092 / max(0.5, zv))))
            ry = max(8, int(round(FOCAL * 0.115 / max(0.5, zv))))
            cv2.ellipse(img, p, (rx, ry), 0, 0, 360, shade((246, 248, 252), zv), -1, lineType=cv2.LINE_AA)


# 4 dramatic flyover camera recipes
def cam_crane_flyover(u):
    eu = u * u * (3.0 - 2.0 * u)
    arc = math.sin(math.pi * u)
    return (-65.0 + 130.0 * eu, -4.0 + 62.0 * (arc ** 1.2), 3.6 - 0.75 * arc)

def cam_reverse_swoop(u):
    eu = u * u * (3.0 - 2.0 * u)
    arc = math.sin(math.pi * u)
    return (70.0 - 140.0 * eu, 48.0 - 54.0 * (u ** 1.2) + 18.0 * arc, 3.9 - 1.15 * eu)

def cam_orbit_360_low_high(u):
    eu = u * u * (3.0 - 2.0 * u)
    return (-110.0 + 220.0 * eu, -5.0 + 50.0 * math.sin(math.pi * u), 3.7 - 0.85 * math.sin(math.pi * u))

def cam_beat_dive_rise(u):
    t = u * 5.0
    bp = math.exp(-((t % (60.0 / TARGET_BPM)) / 0.08) ** 2)
    return (-55.0 + 125.0 * (u ** 1.2), 54.0 * (1.0 - math.sin(math.pi * u * 0.85)) - 6.0, 4.1 - 1.35 * math.sin(math.pi * u * 0.7) - 0.14 * bp)


def main():
    import argparse

    ap = argparse.ArgumentParser(description="Render four SMPL waacking flyover clips over a 5s song slice")
    ap.add_argument("--out-dir", required=True, help="e.g. projects/<slug>/mocap_clips")
    ap.add_argument("--song", required=True, help="5s song slice muxed under each clip")
    ap.add_argument("--motions-dir", default=str(ROOT / "shared/mocap/aistpp/motions"), help="AIST++ SMPL motions directory")
    args = ap.parse_args()
    mot_dir = Path(args.motions_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    song_5s = Path(args.song)
    DUR, FPS = 5.0, 24
    N = int(round(DUR * FPS))

    # Score all 36 SMPL gWA (Waacking) clips for the 4 MOST dynamic Tecktonik-like around-head arm-roll & footwork windows!
    pkls = sorted(mot_dir.glob("gWA_*.pkl"))
    scored = []
    for pkl in pkls:
        try:
            j60 = load_smpl_joints24(pkl)
            if len(j60) < 340:
                continue
            parts = pkl.stem.split("_")
            mcode = next((p for p in parts if p.startswith("m") and len(p) == 4), "mWA3")
            src_bpm = AIST_MUSIC_BPM.get(mcode, 110)
            # Pick best start window
            best_w = None
            for st in (0.5, 2.5, 5.0, 8.0):
                f0, f1 = int(st * 60), int((st + 5.0) * 60)
                if f1 >= len(j60):
                    continue
                w = j60[f0:f1]
                hand_v = float(np.mean(np.linalg.norm(np.diff(w[:, [20, 21, 22, 23], :], axis=0), axis=-1)))
                foot_v = float(np.mean(np.linalg.norm(np.diff(w[:, [7, 8, 10, 11], :], axis=0), axis=-1)))
                high_h = float(np.mean((w[:, 22, 1] > w[:, 15, 1] - 0.25) | (w[:, 23, 1] > w[:, 15, 1] - 0.25)))
                sc = hand_v * (1.0 + 1.8 * high_h) + 0.55 * foot_v
                # Slight bonus for native faster BPM (less time-stretch needed!)
                sc *= (1.15 if src_bpm >= 110 else 0.95)
                if best_w is None or sc > best_w[0]:
                    best_w = (sc, st, src_bpm, j60)
            if best_w:
                scored.append((best_w[0], pkl, best_w[1], best_w[2], best_w[3]))
        except Exception:
            continue

    scored.sort(key=lambda x: x[0], reverse=True)
    # Pick 4 diverse clips (different dancers/choreographies)
    picks = []
    seen_ch = set()
    for item in scored:
        ch = item[1].stem.split("_")[-1]
        if ch in seen_ch and len(picks) < 4:
            continue
        seen_ch.add(ch)
        picks.append(item)
        if len(picks) == 4:
            break

    cam_recipes = [
        ("smpl_waack_01_flyover", cam_crane_flyover, "WAACKING 24-JOINT #1 (Hands+Feet) · Low-to-Overhead Crane Flyover"),
        ("smpl_waack_02_swoop",   cam_reverse_swoop, "WAACKING 24-JOINT #2 (Hands+Feet) · High-to-Low Reverse Swoop"),
        ("smpl_waack_03_220arc",  cam_orbit_360_low_high, "WAACKING 24-JOINT #3 (Hands+Feet) · 220° Dramatic Matrix Flyaround"),
        ("smpl_waack_04_dive",    cam_beat_dive_rise, "WAACKING 24-JOINT #4 (Hands+Feet) · Beat-Punched Dive & Rise"),
    ]

    new_items = []
    for (sc, pkl, st, src_bpm, j60), (slug, cam_fn, title) in zip(picks, cam_recipes):
        j24 = resample_j24(j60, src_bpm, TARGET_BPM, start_s=st, dur_s=DUR, fps=FPS)[:N]
        j24[:, :, 0] -= float(np.mean(j24[:, 0, 0]))
        j24[:, :, 2] -= float(np.mean(j24[:, 0, 2]))

        out_mp4 = out_dir / f"{slug}.mp4"
        raw = out_mp4.with_suffix(".raw.mp4")
        proc = subprocess.Popen(
            ["ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-s", f"{W}x{H}",
             "-pix_fmt", "bgr24", "-r", str(FPS), "-i", "-",
             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "19", "-movflags", "+faststart", str(raw)],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        assert proc.stdin is not None
        for fi in range(N):
            u = fi / max(1, N - 1)
            az, el, rad = cam_fn(u)
            tgt = (float(j24[fi, 0, 0]) * 0.5, 0.95, float(j24[fi, 0, 2]) * 0.5)
            cam, right, up, fwd = make_lookat(az, el, rad, target=tgt)
            img = np.full((H, W, 3), (10, 14, 12), dtype=np.uint8)
            draw_env(img, cam, right, up, fwd)
            draw_smpl24_dancer(img, j24[fi], cam, right, up, fwd)
            cv2.rectangle(img, (16, 14), (1140, 52), (10, 14, 18), -1)
            cv2.putText(img, f"{title} [{pkl.stem}]", (26, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (153, 211, 52), 2, cv2.LINE_AA)
            proc.stdin.write(img.tobytes())
        proc.stdin.close()
        proc.wait()
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(raw), "-i", str(song_5s), "-map", "0:v:0", "-map", "1:a:0",
             "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "-shortest", str(out_mp4)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        raw.unlink(missing_ok=True)
        new_items.append({
            "slug": slug,
            "title": title,
            "source": f"SMPL 24-Joint (wrists+hands+feet) · {pkl.stem}@{st}s ({src_bpm}->{TARGET_BPM} BPM)",
            "src_bpm": src_bpm,
            "file": out_mp4.name,
        })
        print(f"[OK] {out_mp4.name} <- {pkl.stem}@{st}s ({src_bpm} BPM, {out_mp4.stat().st_size/1024:.0f} KB)")

    cat_p = out_dir / "catalog.json"
    old = [x for x in (json.loads(cat_p.read_text()) if cat_p.exists() else []) if not x["slug"].startswith("smpl_waack_")]
    cat_p.write_text(json.dumps(new_items + old, indent=2))
    print("Pinned 4 articulated 24-joint SMPL Waacking flyover clips to top of tablet viewer!")


if __name__ == "__main__":
    main()
