#!/usr/bin/env python3
"""
Reusable JSON-Driven Blender 5.x 3D Previs & Director Blockout Engine.

Supports two visual styles:
  1. `striped_capsule` (RECOMMENDED for directed AI scenes / Seedance 2.5 / MAGI-2):
     - Flat/vivid diagonal-striped color-coded capsules (encodes 3D yaw/roll & actor identity)
     - Crisp white eye dots showing exact facing / sightline
     - Optional minimal rod limbs (`none`, `arms_only`, `arms_legs`) so AI invents natural human motion
     - Color-coded primitive props (glasses, weapon, vehicle, set blocks) on neutral flat grey set
     - Seated poses, scene-defined poses, leaning, head turns and nods (eyelines), lying down
     - Props that hinge (`pivot`), rotate, scale, appear and disappear (`visible`), or show a still image (`screen`)
     - Multi-shot camera cuts via Blender Timeline Markers (smear-free motion blur across cuts!)
     - Baked real camera Depth of Field (DOF) + Motion Blur
     - Auto-generates `seedance_prompt.txt` with Colour Key + Translation Directive!
  2. `mannequin` (legacy articulated 24-joint SMPL matte-clay mannequins for AIST++ dance mocap).

Run headless via Blender:
  ~/.local/bin/blender --background --python tools/blender_previs.py -- \
      --scene shared/previs_demos/demo_striped_blockout.json \
      --out-dir shared/previs_demos/out_striped \
      --engine cycles

Outputs:
  - scene.blend          (open & tweak interactively in Blender GUI!)
  - frame0_clay.png      (1280x720 Frame 0)
  - previs_720p.mp4      (1280x720 24fps blockout video for Seedance/MAGI-2 @Video1)
  - qc_strip.jpg         (6-frame contact sheet for fast visual QC)
  - seedance_prompt.txt  (auto-generated Colour Key + director prompt ready for gen_seedance.py)
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import bpy
from mathutils import Euler, Matrix, Vector
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

# High-contrast saturated palette for striped-capsule actors (maps cleanly to Seedance Colour Key)
STRIPE_PALETTE: dict[str, tuple[float, float, float]] = {
    "yellow":  (1.00, 0.90, 0.04),
    "cyan":    (0.05, 0.90, 0.96),
    "purple":  (0.62, 0.12, 0.98),
    "green":   (0.10, 0.92, 0.24),
    "blue":    (0.10, 0.34, 1.00),
    "red":     (0.96, 0.10, 0.12),
    "orange":  (1.00, 0.48, 0.04),
    "magenta": (0.98, 0.12, 0.68),
}
PALETTE_ORDER = ["yellow", "cyan", "purple", "green", "blue", "orange", "magenta", "red"]

# Standard SMPL 24-joint hierarchy & T-pose offsets (meters, Y-up, +Z forward)
SMPL_PARENTS = [
    -1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8,
    9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21,
]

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
    [ 0.020, -0.060,  0.145],  # 10: L_Foot
    [-0.020, -0.060,  0.145],  # 11: R_Foot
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
    [ 0.105, -0.005,  0.010],  # 22: L_Hand
    [-0.105, -0.005,  0.010],  # 23: R_Hand
], dtype=np.float32)

# Bone segments (joint_a, joint_b, radius_m, region_tag) for anatomical matte-clay mannequin
MANNEQUIN_BONES = [
    (0,  3, 0.118, "lower"),
    (0,  1, 0.088, "lower"),
    (0,  2, 0.088, "lower"),
    (3,  6, 0.128, "upper"),
    (6,  9, 0.138, "upper"),
    (9, 12, 0.056, "skin"),
    (12, 15, 0.052, "skin"),
    (9, 16, 0.072, "upper"),
    (9, 17, 0.072, "upper"),
    (16, 18, 0.054, "upper"),
    (18, 20, 0.044, "upper"),
    (20, 22, 0.036, "skin"),
    (17, 19, 0.054, "upper"),
    (19, 21, 0.044, "upper"),
    (21, 23, 0.036, "skin"),
    (1,  4, 0.078, "lower"),
    (4,  7, 0.056, "lower"),
    (7, 10, 0.046, "shoe"),
    (2,  5, 0.078, "lower"),
    (5,  8, 0.056, "lower"),
    (8, 11, 0.046, "shoe"),
]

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


def smoothstep(u: float) -> float:
    u = max(0.0, min(1.0, u))
    return u * u * (3.0 - 2.0 * u)


def lerp_angle_deg(a0: float, a1: float, u: float) -> float:
    diff = ((a1 - a0 + 180.0) % 360.0) - 180.0
    return a0 + diff * u


def is_visible(spans, t: float) -> bool:
    """`spans` is a list of [t0, t1] second ranges; None means always visible."""
    return spans is None or any(float(a) <= t < float(b) for a, b in spans)


def resolve_color(val, fallback: tuple[float, float, float]) -> tuple[float, float, float]:
    if val is None:
        return fallback
    if isinstance(val, str):
        return STRIPE_PALETTE.get(val.lower(), fallback)
    return (float(val[0]), float(val[1]), float(val[2]))


def rodrigues_batch(aa: np.ndarray) -> np.ndarray:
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
    return I + st * K + (1.0 - ct) * (K @ K)


def smpl_to_blender_coords(J_smpl: np.ndarray) -> np.ndarray:
    """Right-handed 90deg X-rotation: SMPL (X=left, Y=up, Z=fwd) -> Blender (X=left, Y=-fwd, Z=up)."""
    out = np.empty_like(J_smpl)
    out[..., 0] = J_smpl[..., 0]
    out[..., 1] = -J_smpl[..., 2]
    out[..., 2] = J_smpl[..., 1]
    return out


def infer_aist_bpm(pkl_path: Path) -> float:
    for token in pkl_path.stem.split("_"):
        if token in AIST_MUSIC_BPM:
            return float(AIST_MUSIC_BPM[token])
    return 100.0


def load_smpl_blender_j24(pkl_path: Path) -> np.ndarray:
    """Load AIST++ SMPL pkl and return (N, 24, 3) at 60 FPS in Blender Z-up meters, feet grounded at Z=0."""
    with pkl_path.open("rb") as f:
        d = pickle.load(f)
    poses = np.asarray(d["smpl_poses"], dtype=np.float32).reshape(-1, 24, 3)
    trans = np.asarray(d["smpl_trans"], dtype=np.float32)
    scale = float(np.asarray(d["smpl_scaling"]).reshape(-1)[0])
    if scale > 10.0:
        trans = trans / scale

    N = len(poses)
    R_local = rodrigues_batch(poses)
    R_glob = np.zeros((N, 24, 3, 3), dtype=np.float32)
    J = np.zeros((N, 24, 3), dtype=np.float32)
    R_glob[:, 0] = R_local[:, 0]
    J[:, 0] = trans
    for j in range(1, 24):
        p = SMPL_PARENTS[j]
        R_glob[:, j] = R_glob[:, p] @ R_local[:, j]
        J[:, j] = J[:, p] + np.einsum("nij,j->ni", R_glob[:, p], SMPL_OFFSETS[j])

    Jb = smpl_to_blender_coords(J)
    Jb[:, :, 0] -= float(Jb[0, 0, 0])
    Jb[:, :, 1] -= float(Jb[0, 0, 1])
    floor_z = float(np.percentile(np.minimum(Jb[:, 10, 2], Jb[:, 11, 2]), 2))
    Jb[:, :, 2] -= floor_z
    return Jb


def estimate_heading_yaw(frame_j24: np.ndarray) -> float:
    left_v = (frame_j24[16, :2] - frame_j24[17, :2]) + 0.5 * (frame_j24[1, :2] - frame_j24[2, :2])
    return float(math.atan2(left_v[1], left_v[0]))


def rotate_xy_z(J: np.ndarray, yaw_rad: float, pivot_xy: np.ndarray | None = None) -> np.ndarray:
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    out = J.copy()
    if pivot_xy is not None:
        out[..., 0] -= pivot_xy[0]
        out[..., 1] -= pivot_xy[1]
    x = out[..., 0] * c - out[..., 1] * s
    y = out[..., 0] * s + out[..., 1] * c
    out[..., 0] = x
    out[..., 1] = y
    if pivot_xy is not None:
        out[..., 0] += pivot_xy[0]
        out[..., 1] += pivot_xy[1]
    return out


def make_neutral_j24() -> np.ndarray:
    J0 = np.zeros((24, 3), dtype=np.float32)
    for j in range(1, 24):
        J0[j] = J0[SMPL_PARENTS[j]] + SMPL_OFFSETS[j]
    Jb = smpl_to_blender_coords(J0[None, :, :])[0]
    floor_z = min(Jb[10, 2], Jb[11, 2])
    Jb[:, 2] -= floor_z
    return Jb


# Scene-defined poses, filled by register_custom_poses() from the scene JSON `poses` block.
CUSTOM_POSES: dict[str, np.ndarray] = {}

# Joints that move with the upper body when an actor leans from the hips.
UPPER_BODY = [3, 6, 9, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23]


def make_seated_j24(arms: str = "lap", seat_h: float = 0.46) -> np.ndarray:
    """Sitting on a seat `seat_h` above the floor: pelvis over the actor origin, knees toward -Y.

    arms: 'lap' (hands on thighs) or 'table' (forearms resting on a 0.75m table in front).
    """
    Jb = make_neutral_j24()
    pelvis_z = seat_h + 0.09
    Jb[[0] + UPPER_BODY, 2] -= float(Jb[0, 2]) - pelvis_z
    for side, hip, knee, ankle, foot in ((1.0, 1, 4, 7, 10), (-1.0, 2, 5, 8, 11)):
        Jb[hip] = Jb[0] + np.array([side * 0.095, 0.0, -0.065], dtype=np.float32)
        Jb[knee] = Jb[hip] + np.array([side * 0.03, -0.42, 0.0], dtype=np.float32)
        Jb[ankle] = [Jb[knee][0], Jb[knee][1] - 0.03, 0.07]
        Jb[foot] = Jb[ankle] + np.array([side * 0.02, -0.14, -0.045], dtype=np.float32)
    chest_z = float(Jb[6, 2]) + 0.06
    if arms == "table":
        Jb[18] = [ 0.29, -0.16, 0.86]; Jb[20] = [ 0.17, -0.44, 0.80]; Jb[22] = [ 0.10, -0.52, 0.80]
        Jb[19] = [-0.29, -0.16, 0.86]; Jb[21] = [-0.17, -0.44, 0.80]; Jb[23] = [-0.10, -0.52, 0.80]
    else:
        Jb[18] = [ 0.25, -0.03, chest_z - 0.24]; Jb[20] = [ 0.17, -0.27, pelvis_z + 0.10]; Jb[22] = [ 0.14, -0.36, pelvis_z + 0.09]
        Jb[19] = [-0.25, -0.03, chest_z - 0.24]; Jb[21] = [-0.17, -0.27, pelvis_z + 0.10]; Jb[23] = [-0.14, -0.36, pelvis_z + 0.09]
    return Jb


def register_custom_poses(poses_cfg: dict) -> None:
    """Scene JSON `poses`: {"name": {"base": "<built-in or earlier custom pose>", "joints": {"19": [x, y, z], ...}}}.

    Joint positions are meters in the actor's own frame: +X is the actor's left, -Y is forward,
    Z is height above the floor, the origin is on the floor under the pelvis. Joint numbers are
    the SMPL-24 indices listed at the top of this file (18/19 elbows, 20/21 wrists, 22/23 hands).
    """
    CUSTOM_POSES.clear()
    for name, spec in (poses_cfg or {}).items():
        J = make_pose_j24(spec.get("base", "relaxed"))
        for jid, xyz in spec.get("joints", {}).items():
            J[int(jid)] = xyz
        CUSTOM_POSES[name] = J


def add_head_markers(J: np.ndarray, head_yaw_deg: float = 0.0, head_pitch_deg: float = 0.0) -> np.ndarray:
    """Return (26, 3): the 24 joints plus two markers left/right of the head that carry its facing.

    head_yaw_deg turns the head toward the actor's left (+) or right (-); head_pitch_deg nods it
    down (+) or up (-). Without the markers the head would always face where the shoulders face.
    """
    J = J.copy()
    neck, head = J[12].copy(), J[15].copy()
    up = head - neck
    left = J[16] - J[17]
    left = left - up * float(np.dot(left, up) / max(1e-8, float(np.dot(up, up))))
    left /= max(1e-6, float(np.linalg.norm(left)))
    if abs(head_pitch_deg) > 1e-3:
        fwd = np.cross(left, up / max(1e-6, float(np.linalg.norm(up))))
        a = math.radians(head_pitch_deg)
        up = up * math.cos(a) + fwd * float(np.linalg.norm(up)) * math.sin(a)
        J[15] = neck + up
    if abs(head_yaw_deg) > 1e-3:
        axis = up / max(1e-6, float(np.linalg.norm(up)))
        a = math.radians(head_yaw_deg)
        left = left * math.cos(a) + np.cross(axis, left) * math.sin(a)
    return np.concatenate([J, (J[15] + left * 0.1)[None, :], (J[15] - left * 0.1)[None, :]], axis=0)


def make_pose_j24(pose: str = "relaxed") -> np.ndarray:
    """Build clean canonical poses in Blender Z-up meters (facing -Y) for waypoint-driven blocking."""
    if pose in CUSTOM_POSES:
        return CUSTOM_POSES[pose].copy()
    if pose == "seated":
        return make_seated_j24("lap")
    if pose == "seated_table":
        return make_seated_j24("table")
    Jb = make_neutral_j24()
    # Slight natural stance
    Jb[1, 0] += 0.02; Jb[4, 0] += 0.04; Jb[7, 0] += 0.05; Jb[10, 0] += 0.05
    Jb[2, 0] -= 0.02; Jb[5, 0] -= 0.04; Jb[8, 0] -= 0.05; Jb[11, 0] -= 0.05
    chest_z = Jb[6, 2] + 0.06

    if pose == "arms_crossed":
        Jb[18] = [ 0.24, -0.06, chest_z - 0.14]
        Jb[20] = [-0.04, -0.18, chest_z - 0.02]
        Jb[22] = [-0.14, -0.15, chest_z + 0.01]
        Jb[19] = [-0.24, -0.06, chest_z - 0.12]
        Jb[21] = [ 0.04, -0.20, chest_z + 0.01]
        Jb[23] = [ 0.15, -0.16, chest_z + 0.02]
    elif pose == "point_right":
        # Left relaxed, right arm aiming/pointing forward (-Y)
        Jb[18] = [ 0.24,  0.00, chest_z - 0.16]
        Jb[20] = [ 0.23, -0.04, chest_z - 0.40]
        Jb[22] = [ 0.23, -0.06, chest_z - 0.48]
        Jb[19] = [-0.20, -0.22, chest_z + 0.03]
        Jb[21] = [-0.18, -0.46, chest_z + 0.05]
        Jb[23] = [-0.17, -0.56, chest_z + 0.05]
    elif pose == "plead_open":
        # Both arms open / gesturing forward (nervous explanation)
        Jb[18] = [ 0.28, -0.12, chest_z - 0.12]
        Jb[20] = [ 0.36, -0.34, chest_z - 0.04]
        Jb[22] = [ 0.40, -0.42, chest_z + 0.00]
        Jb[19] = [-0.28, -0.12, chest_z - 0.12]
        Jb[21] = [-0.36, -0.34, chest_z - 0.04]
        Jb[23] = [-0.40, -0.42, chest_z + 0.00]
    elif pose == "hands_up":
        Jb[18] = [ 0.30, -0.06, chest_z + 0.08]
        Jb[20] = [ 0.32, -0.14, chest_z + 0.32]
        Jb[22] = [ 0.32, -0.16, chest_z + 0.42]
        Jb[19] = [-0.30, -0.06, chest_z + 0.08]
        Jb[21] = [-0.32, -0.14, chest_z + 0.32]
        Jb[23] = [-0.32, -0.16, chest_z + 0.42]
    else:
        # Relaxed arms down at sides
        Jb[18] = [ 0.23,  0.01, chest_z - 0.16]
        Jb[20] = [ 0.24, -0.04, chest_z - 0.40]
        Jb[22] = [ 0.24, -0.05, chest_z - 0.48]
        Jb[19] = [-0.23,  0.01, chest_z - 0.16]
        Jb[21] = [-0.24, -0.04, chest_z - 0.40]
        Jb[23] = [-0.24, -0.05, chest_z - 0.48]
    return Jb


def make_static_arms_crossed(n_frames: int) -> np.ndarray:
    Jb = make_pose_j24("arms_crossed")
    seq = np.repeat(Jb[None, :, :], n_frames, axis=0)
    t = np.arange(n_frames, dtype=np.float32) / 24.0
    breath = 0.008 * np.sin(2.0 * math.pi * 0.28 * t)
    for j in (6, 9, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23):
        seq[:, j, 2] += breath
    return seq


def build_waypoint_motion(actor_cfg: dict, n_frames: int, fps: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build smooth keyframed blocking from JSON `waypoints`:
      [{"t": 0.0, "pos": [0, 0, 0], "yaw_deg": 0, "pose": "relaxed", "head_yaw_deg": 0, "head_pitch_deg": 0,
        "lean_deg": 0, "pitch_deg": 0}, ...]
      pose            a built-in pose, `seated` / `seated_table`, or a scene-defined pose (see register_custom_poses)
      lean_deg        upper body leans forward (+) or back (-) from the hips
      head_yaw_deg    head turns to the actor's left (+) or right (-); head_pitch_deg nods down (+)
      pitch_deg       whole body tips forward (+, face down) or backward (-, on the back)
    Returns:
      - traj: (n_frames, 26, 3) the 24 joints plus two head-facing markers
      - root_pos: (n_frames, 3) actor ground root position
      - root_yaw: (n_frames,) actor heading yaw in radians (0 = facing -Y)
    """
    wps = sorted(actor_cfg.get("waypoints", []), key=lambda w: float(w["t"]))
    if not wps:
        wps = [{
            "t": 0.0,
            "pos": actor_cfg.get("start_pos", [0.0, 0.0, 0.0]),
            "yaw_deg": actor_cfg.get("yaw_deg", 0.0),
            "pose": actor_cfg.get("static_pose", "relaxed"),
        }]
    sc = float(actor_cfg.get("scale", 1.0))
    traj = np.zeros((n_frames, 26, 3), dtype=np.float32)
    root_pos = np.zeros((n_frames, 3), dtype=np.float32)

    def blend(key: str, w0: dict, w1: dict, u: float) -> float:
        return float(w0.get(key, 0.0)) * (1.0 - u) + float(w1.get(key, 0.0)) * u
    root_yaw = np.zeros((n_frames,), dtype=np.float32)

    pose_cache: dict[str, np.ndarray] = {}

    def get_pose(name: str) -> np.ndarray:
        if name not in pose_cache:
            pose_cache[name] = make_pose_j24(name)
        return pose_cache[name]

    for fi in range(n_frames):
        t = fi / float(fps)
        # Find bracketing waypoints
        if t <= float(wps[0]["t"]):
            w0 = w1 = wps[0]
            u = 0.0
        elif t >= float(wps[-1]["t"]):
            w0 = w1 = wps[-1]
            u = 0.0
        else:
            w0, w1 = wps[0], wps[-1]
            u = 0.0
            for k in range(len(wps) - 1):
                t0, t1 = float(wps[k]["t"]), float(wps[k + 1]["t"])
                if t0 <= t <= t1:
                    w0, w1 = wps[k], wps[k + 1]
                    u = smoothstep((t - t0) / max(1e-5, t1 - t0))
                    break

        p0 = np.asarray(w0.get("pos", [0.0, 0.0, 0.0]), dtype=np.float32)
        p1 = np.asarray(w1.get("pos", [0.0, 0.0, 0.0]), dtype=np.float32)
        pos = p0 * (1.0 - u) + p1 * u
        yaw_deg = lerp_angle_deg(float(w0.get("yaw_deg", 0.0)), float(w1.get("yaw_deg", 0.0)), u)
        pose0 = get_pose(w0.get("pose", "relaxed"))
        pose1 = get_pose(w1.get("pose", "relaxed"))
        J = (pose0 * (1.0 - u) + pose1 * u) * sc

        # Subtle alive gesture/breathing so actor isn't dead-frozen without looking robotic
        breath = 0.008 * math.sin(2.0 * math.pi * 0.35 * t)
        J[6:, 2] += breath
        if w0.get("pose") == "plead_open" or w1.get("pose") == "plead_open":
            gest = 0.05 * math.sin(2.0 * math.pi * 1.4 * t)
            J[[18, 20, 22], 2] += gest
            J[[19, 21, 23], 2] -= gest * 0.6

        # Lean from the hips: the upper body rotates about the pelvis, legs stay planted
        lean_deg = blend("lean_deg", w0, w1, u)
        if abs(lean_deg) > 1e-3:
            lr = math.radians(lean_deg)
            cl, sl = math.cos(lr), math.sin(lr)
            dy = J[UPPER_BODY, 1] - J[0, 1]
            dz = J[UPPER_BODY, 2] - J[0, 2]
            J[UPPER_BODY, 1] = J[0, 1] + dy * cl - dz * sl
            J[UPPER_BODY, 2] = J[0, 2] + dy * sl + dz * cl

        J = add_head_markers(J, blend("head_yaw_deg", w0, w1, u), blend("head_pitch_deg", w0, w1, u))

        # Optional lie_down pitch (e.g., captive on ground)
        pitch_deg = blend("pitch_deg", w0, w1, u)
        if abs(pitch_deg) > 1e-3:
            pr = math.radians(pitch_deg)
            cp, sp = math.cos(pr), math.sin(pr)
            y_old = J[:, 1].copy()
            z_old = J[:, 2].copy()
            J[:, 1] = y_old * cp - z_old * sp
            J[:, 2] = y_old * sp + z_old * cp
            # Rest the lowest joint on the surface; the body thickness (0.14) eases in so a fall does not pop
            J[:, 2] -= float(J[:, 2].min()) - 0.14 * min(1.0, abs(pitch_deg) / 45.0)

        yaw_rad = math.radians(yaw_deg)
        J = rotate_xy_z(J, yaw_rad)
        J[:, 0] += pos[0]
        J[:, 1] += pos[1]
        J[:, 2] += pos[2]
        traj[fi] = J
        root_pos[fi] = pos
        root_yaw[fi] = yaw_rad

    return traj, root_pos, root_yaw


def build_actor_motion(actor_cfg: dict, n_frames: int, fps: int) -> np.ndarray:
    """Build (n_frames, 24, 3) Blender Z-up trajectory from waypoints, static_pose, or SMPL clips."""
    if "waypoints" in actor_cfg:
        traj, _, _ = build_waypoint_motion(actor_cfg, n_frames, fps)
        return traj

    if actor_cfg.get("static_pose"):
        if actor_cfg["static_pose"] == "arms_crossed":
            seq = make_static_arms_crossed(n_frames)
        else:
            Jb = make_pose_j24(actor_cfg["static_pose"])
            seq = np.repeat(Jb[None, :, :], n_frames, axis=0)
    else:
        clips = actor_cfg["clips"]
        segs = []
        for ci, c in enumerate(clips):
            pkl = Path(c["pkl"])
            if not pkl.is_absolute():
                pkl = ROOT / pkl
            j60 = load_smpl_blender_j24(pkl)
            src_bpm = float(c.get("src_bpm") or infer_aist_bpm(pkl))
            target_bpm = float(c.get("target_bpm", src_bpm))
            rate = float(c.get("speed", target_bpm / src_bpm))
            start_s = float(c.get("start_s", 0.0))
            blend_f = int(c.get("blend_frames", 12)) if ci > 0 else 0
            dur_s = float(c["dur_s"])
            n_seg = int(round(dur_s * fps)) + blend_f
            t_out = np.arange(n_seg, dtype=np.float32) / float(fps)
            sf = np.clip((start_s + t_out * rate) * 60.0, 0.0, len(j60) - 1.001)
            i0 = np.floor(sf).astype(np.int32)
            fr = (sf - i0)[:, None, None]
            seg = j60[i0] * (1.0 - fr) + j60[i0 + 1] * fr
            if c.get("mirror", False):
                seg[..., 0] *= -1.0
            segs.append((seg, blend_f))

        seq = segs[0][0]
        for seg, bf in segs[1:]:
            if bf <= 0 or bf >= min(len(seq), len(seg)):
                seq = np.concatenate([seq, seg], axis=0)
                continue
            ref_frame = seq[-bf]
            yaw_ref = estimate_heading_yaw(ref_frame)
            yaw_seg = estimate_heading_yaw(seg[0])
            seg_aligned = rotate_xy_z(seg, yaw_ref - yaw_seg, pivot_xy=seg[0, 0, :2])
            dxy = ref_frame[0, :2] - seg_aligned[0, 0, :2]
            seg_aligned[..., 0] += dxy[0]
            seg_aligned[..., 1] += dxy[1]
            u = np.linspace(0.0, 1.0, bf, dtype=np.float32)
            w = (u * u * (3.0 - 2.0 * u))[:, None, None]
            blended = seq[-bf:] * (1.0 - w) + seg_aligned[:bf] * w
            seq = np.concatenate([seq[:-bf], blended, seg_aligned[bf:]], axis=0)

        if len(seq) >= n_frames:
            seq = seq[:n_frames]
        else:
            pad = np.repeat(seq[-1:], n_frames - len(seq), axis=0)
            seq = np.concatenate([seq, pad], axis=0)

        seg_floor = float(np.percentile(np.minimum(seq[:, 10, 2], seq[:, 11, 2]), 2))
        seq[..., 2] -= (seg_floor - 0.042)

    sc = float(actor_cfg.get("scale", 1.0))
    seq = seq * sc
    yaw_deg = float(actor_cfg.get("yaw_deg", 0.0))
    if abs(yaw_deg) > 1e-3:
        seq = rotate_xy_z(seq, math.radians(yaw_deg))
    pos = np.asarray(actor_cfg.get("start_pos", [0.0, 0.0, 0.0]), dtype=np.float32)
    seq[..., 0] += pos[0]
    seq[..., 1] += pos[1]
    seq[..., 2] += pos[2]
    return seq


def make_mat(name: str, rgb: tuple[float, float, float], roughness: float = 0.78, metallic: float = 0.0, emit: float = 0.0):
    m = bpy.data.materials.new(name)
    bsdf = m.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*rgb, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if emit > 0.0:
        bsdf.inputs["Emission Color"].default_value = (*rgb, 1.0)
        bsdf.inputs["Emission Strength"].default_value = emit
    m.diffuse_color = (*rgb, 1.0)
    return m


def make_image_mat(name: str, image_path: Path, emit_strength: float = 1.0):
    """Flat self-lit material showing a still image (a monitor, a photo, a sign)."""
    m = bpy.data.materials.new(name)
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emit = nt.nodes.new("ShaderNodeEmission")
    emit.inputs["Strength"].default_value = emit_strength
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(str(image_path.resolve()))
    nt.links.new(tex.outputs["Color"], emit.inputs["Color"])
    nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
    return m


def make_striped_mat(name: str, rgb: tuple[float, float, float], stripe_scale: float = 1.15, emit_strength: float = 1.0):
    """
    Create Lundstrom-style vivid high-contrast diagonal-striped material.
    Diagonal jet-black + saturated color bands make 3D body yaw/roll unmistakable for Seedance/MAGI-2
    and render noise-free in Cycles GPU even with real Depth of Field and Motion Blur!
    """
    m = bpy.data.materials.new(name)
    nt = m.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emit = nt.nodes.new("ShaderNodeEmission")
    emit.inputs["Strength"].default_value = emit_strength

    tc = nt.nodes.new("ShaderNodeTexCoord")
    wave = nt.nodes.new("ShaderNodeTexWave")
    wave.wave_type = "BANDS"
    wave.bands_direction = "DIAGONAL"
    wave.wave_profile = "SAW"
    wave.inputs["Scale"].default_value = stripe_scale
    wave.inputs["Distortion"].default_value = 0.0

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.interpolation = "CONSTANT"
    ramp.color_ramp.elements[0].position = 0.0
    ramp.color_ramp.elements[0].color = (0.012, 0.012, 0.015, 1.0)
    ramp.color_ramp.elements[1].position = 0.48
    ramp.color_ramp.elements[1].color = (*rgb, 1.0)

    nt.links.new(tc.outputs["Object"], wave.inputs["Vector"])
    nt.links.new(wave.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], emit.inputs["Color"])
    nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
    m.diffuse_color = (*rgb, 1.0)
    return m


def create_capsule_mesh(name: str, radius: float = 1.0) -> bpy.types.Mesh:
    bpy.ops.mesh.primitive_cylinder_add(vertices=20, radius=radius, depth=1.0, location=(0, 0, 0.5))
    obj = bpy.context.active_object
    bpy.ops.object.transform_apply(location=True, rotation=False, scale=False)
    bpy.ops.object.shade_smooth()
    mesh = obj.data
    mesh.name = name
    bpy.data.objects.remove(obj, do_unlink=True)
    return mesh


def create_rounded_capsule_mesh(name: str, radius: float = 0.21, total_height: float = 1.32) -> bpy.types.Mesh:
    """Create a clean pill/capsule mesh from Z=0 to Z=total_height with hemispherical ends."""
    cyl_h = max(0.05, total_height - 2.0 * radius)
    # Build via UV sphere stretched into a smooth pill (clean UVs & object-space stripes!)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=16, radius=radius, location=(0, 0, 0))
    obj = bpy.context.active_object
    for v in obj.data.vertices:
        if v.co.z > 0.0:
            v.co.z += cyl_h * 0.5
        elif v.co.z < 0.0:
            v.co.z -= cyl_h * 0.5
        v.co.z += total_height * 0.5
    obj.data.update()
    bpy.ops.object.shade_smooth()
    mesh = obj.data
    mesh.name = name
    bpy.data.objects.remove(obj, do_unlink=True)
    return mesh


def frame_head_basis(pts: np.ndarray) -> tuple[Vector, Vector, Vector, Vector, Matrix]:
    """Compute orthonormal head basis (left=+X, fwd=-Y, up=+Z) and head center from SMPL J24."""
    p_neck = Vector(pts[12].tolist())
    p_head = Vector(pts[15].tolist())
    up_v = p_head - p_neck
    if up_v.length < 1e-4:
        up_v = Vector((0, 0, 1))
    up_v.normalize()
    # Waypoint actors carry two head-facing markers (joints 24/25); mocap clips fall back to the shoulders.
    left_v = Vector(((pts[24] - pts[25]) if len(pts) > 24 else (pts[16] - pts[17])).tolist())
    if left_v.length < 1e-4:
        left_v = Vector((1, 0, 0))
    left_v.normalize()
    fwd_v = left_v.cross(up_v)
    if fwd_v.length < 1e-4:
        fwd_v = Vector((0, -1, 0))
    fwd_v.normalize()
    left_v = up_v.cross(fwd_v).normalized()
    rot_m = Matrix((
        (left_v.x, -fwd_v.x, up_v.x),
        (left_v.y, -fwd_v.y, up_v.y),
        (left_v.z, -fwd_v.z, up_v.z),
    ))
    h_center = p_head + up_v * 0.055
    return h_center, left_v, fwd_v, up_v, rot_m


def build_striped_capsule_actor(actor_cfg: dict, traj: np.ndarray, actor_idx: int, collection: bpy.types.Collection) -> dict:
    """
    Build a Lundstrom-style coarse diagonal-striped capsule actor:
      - Striped torso capsule (pelvis->neck)
      - Striped head sphere + 2 bright white eye dots (facing direction)
      - Optional minimal solid-color rod limbs (`limbs`: 'none' | 'arms_only' | 'arms_legs')
      - Optional color-coded signature props (`head_prop`, `hand_prop`, `foot_prop`)
    Returns summary metadata dict for auto-generating the Seedance Colour Key!
    """
    name = actor_cfg["name"]
    color_name = actor_cfg.get("color_name") or PALETTE_ORDER[actor_idx % len(PALETTE_ORDER)]
    rgb = resolve_color(actor_cfg.get("stripe_color", color_name), STRIPE_PALETTE[PALETTE_ORDER[actor_idx % len(PALETTE_ORDER)]])

    m_stripe = make_striped_mat(f"{name}_stripe", rgb, stripe_scale=float(actor_cfg.get("stripe_scale", 1.15)))
    m_head_stripe = make_striped_mat(f"{name}_head_stripe", rgb, stripe_scale=float(actor_cfg.get("head_stripe_scale", 0.36)))
    m_limb = make_mat(f"{name}_limb", rgb, roughness=0.90, emit=0.95)
    m_eye = make_mat(f"{name}_eye", (0.98, 0.98, 0.98), roughness=0.3, emit=1.0)

    # Torso capsule mesh (unit height 0..1 along local +Z, scaled to body height per frame)
    torso_radius = float(actor_cfg.get("capsule_radius", 0.21))
    torso_mesh = create_rounded_capsule_mesh(f"{name}_torso_mesh", radius=torso_radius, total_height=1.0)
    torso_o = bpy.data.objects.new(f"{name}_torso", torso_mesh)
    torso_o.data.materials.append(m_stripe)
    torso_o.rotation_mode = "QUATERNION"
    collection.objects.link(torso_o)

    # Head sphere (diagonal striped with matching chunky stripe width)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=22, ring_count=14, radius=1.0)
    sp = bpy.context.active_object
    bpy.ops.object.shade_smooth()
    unit_sph = sp.data
    unit_sph.name = f"{name}_unit_sph"
    bpy.data.objects.remove(sp, do_unlink=True)

    head_r = float(actor_cfg.get("head_radius", 0.165))
    head_o = bpy.data.objects.new(f"{name}_head", unit_sph.copy())
    head_o.data.materials.append(m_head_stripe)
    head_o.scale = (head_r, head_r * 1.02, head_r * 1.12)
    head_o.rotation_mode = "QUATERNION"
    collection.objects.link(head_o)

    # Two crisp white eye dots (facing cue!)
    eye_objs = []
    for side_tag in ("L", "R"):
        eo = bpy.data.objects.new(f"{name}_eye_{side_tag}", unit_sph.copy())
        eo.data.materials.append(m_eye)
        eo.scale = (0.032, 0.018, 0.032)
        eo.rotation_mode = "QUATERNION"
        collection.objects.link(eo)
        eye_objs.append((eo, 1.0 if side_tag == "L" else -1.0))

    # Optional minimal rod limbs (default: "arms_only" to avoid robotic leg walk transfer!)
    limbs_mode = actor_cfg.get("limbs", "arms_only")
    rod_specs = []
    if limbs_mode in ("arms_only", "arms_legs"):
        rod_specs.extend([
            (16, 18, 0.055), (18, 20, 0.048),
            (17, 19, 0.055), (19, 21, 0.048),
        ])
    if limbs_mode == "arms_legs":
        rod_specs.extend([
            (1, 4, 0.072), (4, 7, 0.062),
            (2, 5, 0.072), (5, 8, 0.062),
        ])

    rod_objs = []
    if rod_specs:
        unit_rod = create_capsule_mesh(f"{name}_unit_rod", radius=1.0)
        for ri, (ja, jb, rad) in enumerate(rod_specs):
            ro = bpy.data.objects.new(f"{name}_rod_{ri:02d}", unit_rod.copy())
            ro.data.materials.append(m_limb)
            ro.rotation_mode = "QUATERNION"
            collection.objects.link(ro)
            rod_objs.append((ro, ja, jb, rad))

    # Optional signature color-coded primitive props (glasses, duct tape, weapon/prop block)
    prop_notes: list[str] = []
    head_prop_obj = None
    head_prop_cfg = actor_cfg.get("head_prop")
    if head_prop_cfg:
        hp_col = resolve_color(head_prop_cfg.get("color", "red"), (0.95, 0.08, 0.08))
        hp_mat = make_mat(f"{name}_hprop_mat", hp_col, roughness=0.5, emit=0.85)
        hp_kind = head_prop_cfg.get("kind", "sunglasses")
        if hp_kind == "sunglasses":
            # Two crisp rectangular lens blocks joined across the bridge
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, 0))
            hp_obj = bpy.context.active_object
            hp_obj.name = f"{name}_head_prop"
            hp_obj.scale = (0.24, 0.045, 0.075)
            hp_obj.data.materials.append(hp_mat)
            bpy.context.scene.collection.objects.unlink(hp_obj)
            collection.objects.link(hp_obj)
            hp_obj.rotation_mode = "QUATERNION"
            head_prop_obj = (hp_obj, 0.025)
        else:
            # Generic band/strip (e.g., duct tape across mouth, headband)
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, 0))
            hp_obj = bpy.context.active_object
            hp_obj.name = f"{name}_head_prop"
            hp_obj.scale = tuple(head_prop_cfg.get("scale", [0.18, 0.04, 0.05]))
            hp_obj.data.materials.append(hp_mat)
            bpy.context.scene.collection.objects.unlink(hp_obj)
            collection.objects.link(hp_obj)
            hp_obj.rotation_mode = "QUATERNION"
            head_prop_obj = (hp_obj, float(head_prop_cfg.get("z_offset", -0.045)))
        if head_prop_cfg.get("description"):
            prop_notes.append(head_prop_cfg["description"])

    hand_prop_obj = None
    hand_prop_cfg = actor_cfg.get("hand_prop")
    if hand_prop_cfg:
        wp_col = resolve_color(hand_prop_cfg.get("color", [0.05, 0.05, 0.06]), (0.05, 0.05, 0.06))
        wp_mat = make_mat(f"{name}_wprop_mat", wp_col, roughness=0.45, emit=0.35)
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, 0))
        wp_o = bpy.context.active_object
        wp_o.name = f"{name}_hand_prop"
        wp_o.scale = tuple(hand_prop_cfg.get("scale", [0.05, 0.24, 0.09]))
        wp_o.data.materials.append(wp_mat)
        bpy.context.scene.collection.objects.unlink(wp_o)
        collection.objects.link(wp_o)
        wp_o.rotation_mode = "QUATERNION"
        hand_side = 21 if hand_prop_cfg.get("hand", "right") == "right" else 20
        elbow_side = 19 if hand_side == 21 else 18
        hand_prop_obj = (wp_o, elbow_side, hand_side)
        if hand_prop_cfg.get("description"):
            prop_notes.append(hand_prop_cfg["description"])

    # Props can be on screen for part of the scene only: `"visible": [[t0, t1], ...]` in seconds.
    fps = float(actor_cfg.get("_fps", 24))
    timed_props = []
    for cfg_p, obj_p in ((head_prop_cfg, head_prop_obj[0] if head_prop_obj else None),
                         (hand_prop_cfg, hand_prop_obj[0] if hand_prop_obj else None)):
        if cfg_p and obj_p is not None and cfg_p.get("visible") is not None:
            timed_props.append((obj_p, tuple(obj_p.scale), cfg_p["visible"]))

    # Keyframe every frame cleanly (frames 1..N)
    z_axis = Vector((0.0, 0.0, 1.0))
    n_f = len(traj)
    for fi in range(n_f):
        fr = fi + 1
        pts = traj[fi]

        for obj_p, base_scale, spans in timed_props:
            obj_p.scale = base_scale if is_visible(spans, fi / fps) else (0.0, 0.0, 0.0)
            obj_p.keyframe_insert(data_path="scale", frame=fr)

        # Torso capsule runs from feet-mid (or pelvis if legs enabled) up to neck
        p_neck = Vector(pts[12].tolist())
        p_foot_mid = 0.5 * (Vector(pts[10].tolist()) + Vector(pts[11].tolist()))
        p_pelvis = Vector(pts[0].tolist())
        p_base = p_pelvis if limbs_mode == "arms_legs" else p_foot_mid
        body_v = p_neck - p_base
        body_len = max(0.35, body_v.length)
        body_up = body_v.normalized()

        h_center, left_v, fwd_v, head_up, rot_m = frame_head_basis(pts)
        # Orthonormal body basis from the shoulders, so the stripes follow the body's yaw
        # and stay put when only the head turns.
        sh_left = Vector((pts[16] - pts[17]).tolist())
        b_left = sh_left - body_up * sh_left.dot(body_up)
        if b_left.length < 1e-4:
            b_left = left_v.copy()
        b_left.normalize()
        b_fwd = b_left.cross(body_up).normalized()
        body_rot_m = Matrix((
            (b_left.x, -b_fwd.x, body_up.x),
            (b_left.y, -b_fwd.y, body_up.y),
            (b_left.z, -b_fwd.z, body_up.z),
        ))
        torso_o.location = p_base
        torso_o.rotation_quaternion = body_rot_m.to_quaternion()
        torso_o.scale = (1.0, 1.0, body_len)
        torso_o.keyframe_insert(data_path="location", frame=fr)
        torso_o.keyframe_insert(data_path="rotation_quaternion", frame=fr)
        torso_o.keyframe_insert(data_path="scale", frame=fr)

        hq = rot_m.to_quaternion()
        head_pos = p_neck + head_up * (head_r * 0.92)
        head_o.location = head_pos
        head_o.rotation_quaternion = hq
        head_o.keyframe_insert(data_path="location", frame=fr)
        head_o.keyframe_insert(data_path="rotation_quaternion", frame=fr)

        for eo, sign in eye_objs:
            eo.location = head_pos + fwd_v * (head_r * 0.94) + left_v * (sign * 0.058) + head_up * 0.025
            eo.rotation_quaternion = hq
            eo.keyframe_insert(data_path="location", frame=fr)
            eo.keyframe_insert(data_path="rotation_quaternion", frame=fr)

        if head_prop_obj is not None:
            hp_o, z_off = head_prop_obj
            hp_o.location = head_pos + fwd_v * (head_r * 1.04) + head_up * z_off
            hp_o.rotation_quaternion = hq
            hp_o.keyframe_insert(data_path="location", frame=fr)
            hp_o.keyframe_insert(data_path="rotation_quaternion", frame=fr)

        for ro, ja, jb, rad in rod_objs:
            pa = Vector(pts[ja].tolist())
            pb = Vector(pts[jb].tolist())
            v = pb - pa
            ro.location = pa
            ro.rotation_quaternion = z_axis.rotation_difference(v.normalized()) if v.length > 1e-4 else hq
            ro.scale = (rad, rad, max(0.02, v.length))
            ro.keyframe_insert(data_path="location", frame=fr)
            ro.keyframe_insert(data_path="rotation_quaternion", frame=fr)
            ro.keyframe_insert(data_path="scale", frame=fr)

        if hand_prop_obj is not None:
            wp_o, j_elb, j_wri = hand_prop_obj
            pe = Vector(pts[j_elb].tolist())
            pw = Vector(pts[j_wri].tolist())
            aim = (pw - pe)
            if aim.length < 1e-4:
                aim = fwd_v
            aim = aim.normalized()
            wp_o.location = pw + aim * 0.12
            wp_o.rotation_quaternion = aim.to_track_quat("-Y", "Z")
            wp_o.keyframe_insert(data_path="location", frame=fr)
            wp_o.keyframe_insert(data_path="rotation_quaternion", frame=fr)

    return {
        "name": name,
        "color_name": color_name,
        "ref_tag": actor_cfg.get("ref_tag", f"@Image{actor_idx + 1}"),
        "role": actor_cfg.get("role", name),
        "limbs": limbs_mode,
        "prop_notes": prop_notes,
    }


def build_mannequin_actor(actor_cfg: dict, traj: np.ndarray, collection: bpy.types.Collection):
    """Create articulated matte-clay mannequin objects and keyframe all frames cleanly."""
    name = actor_cfg["name"]
    m_upper = make_mat(f"{name}_upper", tuple(actor_cfg.get("upper_color", [0.85, 0.87, 0.90])), roughness=0.78)
    m_lower = make_mat(f"{name}_lower", tuple(actor_cfg.get("lower_color", [0.16, 0.18, 0.22])), roughness=0.80)
    m_skin  = make_mat(f"{name}_skin",  tuple(actor_cfg.get("head_color",  [0.72, 0.62, 0.56])), roughness=0.72)
    m_shoe  = make_mat(f"{name}_shoe",  tuple(actor_cfg.get("shoe_color",  [0.09, 0.10, 0.12])), roughness=0.70)
    m_acc   = make_mat(f"{name}_accent",tuple(actor_cfg.get("accent_color",[0.88, 0.36, 0.14])), roughness=0.65)
    mat_map = {"upper": m_upper, "lower": m_lower, "skin": m_skin, "shoe": m_shoe}

    unit_cyl = create_capsule_mesh(f"{name}_unit_cyl", radius=1.0)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=18, ring_count=12, radius=1.0)
    sp_obj = bpy.context.active_object
    bpy.ops.object.shade_smooth()
    unit_sph = sp_obj.data
    unit_sph.name = f"{name}_unit_sph"
    bpy.data.objects.remove(sp_obj, do_unlink=True)

    limb_objs = []
    for idx, (ja, jb, rad, tag) in enumerate(MANNEQUIN_BONES):
        o = bpy.data.objects.new(f"{name}_bone_{idx:02d}", unit_cyl)
        o.data = unit_cyl.copy()
        o.data.materials.append(mat_map[tag])
        o.rotation_mode = "QUATERNION"
        collection.objects.link(o)
        limb_objs.append((o, ja, jb, rad))

    joint_specs = [
        (0, 0.120, "lower"), (1, 0.082, "lower"), (2, 0.082, "lower"),
        (3, 0.122, "upper"), (6, 0.132, "upper"), (9, 0.126, "upper"), (12, 0.056, "skin"),
        (16, 0.068, "upper"), (17, 0.068, "upper"),
        (18, 0.050, "upper"), (19, 0.050, "upper"),
        (20, 0.040, "skin"),  (21, 0.040, "skin"),
        (4, 0.064, "lower"),  (5, 0.064, "lower"),
        (7, 0.048, "shoe"),   (8, 0.048, "shoe"),
        (10, 0.046, "shoe"),  (11, 0.046, "shoe"),
    ]
    joint_objs = []
    for jid, rad, tag in joint_specs:
        o = bpy.data.objects.new(f"{name}_joint_{jid:02d}", unit_sph.copy())
        o.data.materials.append(mat_map[tag])
        o.scale = (rad, rad, rad)
        collection.objects.link(o)
        joint_objs.append((o, jid))

    head_o = bpy.data.objects.new(f"{name}_head", unit_sph.copy())
    head_o.data.materials.append(m_skin)
    head_o.scale = (0.095, 0.108, 0.122)
    head_o.rotation_mode = "QUATERNION"
    collection.objects.link(head_o)

    visor_o = bpy.data.objects.new(f"{name}_visor", unit_sph.copy())
    visor_o.data.materials.append(m_acc)
    visor_o.scale = (0.072, 0.032, 0.024)
    visor_o.rotation_mode = "QUATERNION"
    collection.objects.link(visor_o)

    z_axis = Vector((0.0, 0.0, 1.0))
    n_f = len(traj)
    for fi in range(n_f):
        fr = fi + 1
        pts = traj[fi]
        for o, ja, jb, rad in limb_objs:
            pa = Vector(pts[ja].tolist())
            pb = Vector(pts[jb].tolist())
            v = pb - pa
            length = max(0.01, v.length)
            o.location = pa
            o.rotation_quaternion = z_axis.rotation_difference(v.normalized())
            o.scale = (rad, rad, length)
            o.keyframe_insert(data_path="location", frame=fr)
            o.keyframe_insert(data_path="rotation_quaternion", frame=fr)
            o.keyframe_insert(data_path="scale", frame=fr)

        for o, jid in joint_objs:
            o.location = Vector(pts[jid].tolist())
            o.keyframe_insert(data_path="location", frame=fr)

        h_center, _, fwd_v, up_v, rot_m = frame_head_basis(pts)
        hq = rot_m.to_quaternion()
        head_o.location = h_center
        head_o.rotation_quaternion = hq
        head_o.keyframe_insert(data_path="location", frame=fr)
        head_o.keyframe_insert(data_path="rotation_quaternion", frame=fr)

        visor_o.location = h_center + fwd_v * 0.095 + up_v * 0.015
        visor_o.rotation_quaternion = hq
        visor_o.keyframe_insert(data_path="location", frame=fr)
        visor_o.keyframe_insert(data_path="rotation_quaternion", frame=fr)


def build_set(set_cfg: dict, n_frames: int, fps: int, style: str) -> list[dict]:
    """Build static or keyframed grey set + color-coded primitive props. Returns prop metadata for Colour Key."""
    default_preset = "neutral_blockout" if style == "striped_capsule" else "brutalist_hall"
    preset = set_cfg.get("preset", default_preset)

    if preset == "neutral_blockout":
        floor_rgb = tuple(set_cfg.get("floor_color", [0.46, 0.46, 0.48]))
        wall_rgb  = tuple(set_cfg.get("wall_color",  [0.28, 0.28, 0.30]))
        amb_rgb   = tuple(set_cfg.get("ambient_color", [0.84, 0.85, 0.87]))
        amb_str   = float(set_cfg.get("ambient_strength", 1.15))
    else:
        floor_rgb = tuple(set_cfg.get("floor_color", [0.06, 0.08, 0.10]))
        wall_rgb  = tuple(set_cfg.get("wall_color",  [0.12, 0.14, 0.17]))
        amb_rgb   = tuple(set_cfg.get("ambient_color", [0.015, 0.024, 0.038]))
        amb_str   = float(set_cfg.get("ambient_strength", 1.0))

    m_floor = make_mat("Set_Floor", floor_rgb, roughness=0.92 if preset == "neutral_blockout" else 0.38)
    m_wall  = make_mat("Set_Wall",  wall_rgb,  roughness=0.90)
    m_stone = make_mat("Set_Prop",  tuple(set_cfg.get("prop_color", [0.22, 0.22, 0.24])), roughness=0.85)
    m_beam  = make_mat("Set_Neon",  tuple(set_cfg.get("neon_color", [0.25, 0.72, 1.0])), roughness=0.2, emit=6.0)

    # Large ground plane so horizon reads cleanly
    bpy.ops.mesh.primitive_plane_add(size=160 if preset == "neutral_blockout" else 30, location=(0, 2, 0))
    bpy.context.active_object.name = "Floor"
    bpy.context.active_object.data.materials.append(m_floor)

    if preset == "brutalist_hall":
        bpy.ops.mesh.primitive_plane_add(size=30, location=(0, 8.5, 6), rotation=(math.pi / 2, 0, 0))
        bpy.context.active_object.name = "BackWall"
        bpy.context.active_object.data.materials.append(m_wall)
        for y in (-1.5, 2.5, 6.5):
            for x in (-4.8, 4.8):
                bpy.ops.mesh.primitive_cube_add(size=1.0, location=(x, y, 3.2), scale=(0.65, 0.65, 6.4))
                bpy.context.active_object.data.materials.append(m_wall)
        for y in (0.5, 4.5):
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, y, 5.6), scale=(10.0, 0.25, 0.25))
            bpy.context.active_object.data.materials.append(m_stone)
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, y, 5.42), scale=(8.5, 0.08, 0.06))
            bpy.context.active_object.data.materials.append(m_beam)

    # Custom props (static OR animated via `waypoints`, optionally color-coded!)
    prop_summaries: list[dict] = []
    for pi, pr in enumerate(set_cfg.get("props", [])):
        kind = pr.get("type", "box")
        loc = tuple(pr.get("loc", [0, 0, 0]))
        sc = tuple(pr.get("scale", [1, 1, 1]))
        rot_deg = tuple(pr.get("rot_deg", [0, 0, 0]))

        p_col_val = pr.get("color")
        if pr.get("image"):
            pmat = make_image_mat(f"PropImg_{pi}", Path(pr["image"]), float(pr.get("emit", 1.0)))
        elif p_col_val is not None:
            prgb = resolve_color(p_col_val, (0.25, 0.25, 0.27))
            pmat = make_mat(f"PropMat_{pi}", prgb, roughness=0.75,
                            emit=float(pr.get("emit", 0.55 if style == "striped_capsule" else 0.0)))
        else:
            pmat = m_wall if preset == "neutral_blockout" else m_stone

        if kind == "car":
            # Simple coarse block car (lower body + cabin + 4 dark wheel cylinders) parented to an Empty!
            parent = bpy.data.objects.new(pr.get("name", f"Car_{pi}"), None)
            parent.location = loc
            parent.rotation_euler = tuple(math.radians(a) for a in rot_deg)
            bpy.context.scene.collection.objects.link(parent)
            m_wheel = make_mat(f"WheelMat_{pi}", (0.05, 0.05, 0.06), roughness=0.8)
            L, W, H = sc[0], sc[1], sc[2]
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, H * 0.42), scale=(L, W, H * 0.50))
            body = bpy.context.active_object; body.data.materials.append(pmat); body.parent = parent
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=(-L * 0.08, 0, H * 0.80), scale=(L * 0.54, W * 0.86, H * 0.38))
            cab = bpy.context.active_object; cab.data.materials.append(pmat); cab.parent = parent
            for wx in (-L * 0.30, L * 0.30):
                for wy in (-W * 0.48, W * 0.48):
                    bpy.ops.mesh.primitive_cylinder_add(vertices=18, radius=H * 0.25, depth=W * 0.14, location=(wx, wy, H * 0.25), rotation=(math.pi / 2, 0, 0))
                    wh = bpy.context.active_object; wh.data.materials.append(m_wheel); wh.parent = parent
            o = parent
        else:
            if kind == "box":
                bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc, scale=sc)
            elif kind == "cylinder":
                bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=1.0, depth=1.0, location=loc, scale=sc)
            elif kind == "boulder":
                bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=1.0, location=loc, scale=sc)
                bpy.ops.object.shade_flat()
            elif kind == "screen":
                # Upright flat panel facing -Y, `scale` = [width, _, height]; made for `image` textures
                bpy.ops.mesh.primitive_plane_add(size=1.0, location=loc, rotation=(math.pi / 2, 0, 0))
                bpy.ops.object.transform_apply(location=False, rotation=True, scale=False)
                bpy.context.active_object.scale = (sc[0], 1.0, sc[2])
            else:
                bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc, scale=sc)
            o = bpy.context.active_object
            o.name = pr.get("name", f"Prop_{pi}")
            o.rotation_euler = tuple(math.radians(a) for a in rot_deg)
            o.data.materials.append(pmat)

        # A hinge: the prop is parented to an empty at `pivot` and the waypoints move that empty
        # (a door swings about its edge instead of spinning about its middle).
        if pr.get("pivot") is not None:
            hinge = bpy.data.objects.new(f"{o.name}_pivot", None)
            hinge.location = tuple(pr["pivot"])
            bpy.context.scene.collection.objects.link(hinge)
            bpy.context.view_layer.update()
            world = o.matrix_world.copy()
            o.parent = hinge
            o.matrix_parent_inverse = hinge.matrix_world.inverted()
            o.matrix_world = world
            animated = hinge
        else:
            animated = o

        # Optional animation: `waypoints` move/rotate/scale the prop, `visible` shows it for part of the scene.
        #   waypoint keys: pos (required), yaw_deg or rot_deg [x, y, z], scale [x, y, z]
        if "waypoints" in pr or pr.get("visible") is not None:
            wps = sorted(pr.get("waypoints", [{"t": 0.0, "pos": list(animated.location)}]), key=lambda w: float(w["t"]))
            base_scale = Vector(animated.scale)
            base_rot = tuple(animated.rotation_euler)
            for fi in range(n_frames):
                t = fi / float(fps)
                if t <= float(wps[0]["t"]):
                    w0 = w1 = wps[0]; u = 0.0
                elif t >= float(wps[-1]["t"]):
                    w0 = w1 = wps[-1]; u = 0.0
                else:
                    w0, w1, u = wps[0], wps[-1], 0.0
                    for k in range(len(wps) - 1):
                        t0, t1 = float(wps[k]["t"]), float(wps[k + 1]["t"])
                        if t0 <= t <= t1:
                            w0, w1 = wps[k], wps[k + 1]
                            u = smoothstep((t - t0) / max(1e-5, t1 - t0))
                            break
                p0 = Vector(w0["pos"]); p1 = Vector(w1["pos"])
                animated.location = p0.lerp(p1, u)
                if "rot_deg" in w0 or "rot_deg" in w1:
                    r0 = w0.get("rot_deg", [0.0, 0.0, 0.0]); r1 = w1.get("rot_deg", r0)
                    animated.rotation_euler = tuple(math.radians(lerp_angle_deg(float(a), float(b), u)) for a, b in zip(r0, r1))
                elif "yaw_deg" in w0 or "yaw_deg" in w1:
                    yaw = lerp_angle_deg(float(w0.get("yaw_deg", 0.0)), float(w1.get("yaw_deg", 0.0)), u)
                    animated.rotation_euler = (0.0, 0.0, math.radians(yaw))
                else:
                    animated.rotation_euler = base_rot
                s0 = Vector(w0.get("scale", base_scale)); s1 = Vector(w1.get("scale", s0))
                scale_now = s0.lerp(s1, u)
                animated.scale = scale_now if is_visible(pr.get("visible"), t) else (0.0, 0.0, 0.0)
                animated.keyframe_insert(data_path="location", frame=fi + 1)
                animated.keyframe_insert(data_path="rotation_euler", frame=fi + 1)
                animated.keyframe_insert(data_path="scale", frame=fi + 1)

        if pr.get("colour_key") or pr.get("ref_tag"):
            prop_summaries.append({
                "name": pr.get("name", f"Prop_{pi}"),
                "colour_key": pr.get("colour_key", f"{pr.get('color', 'grey')} {kind}"),
                "ref_tag": pr.get("ref_tag", ""),
                "description": pr.get("description", ""),
            })

    # Lights (clean bright sun + soft fill for neutral_blockout if none specified)
    lights = set_cfg.get("lights", [])
    if not lights and preset == "neutral_blockout":
        lights = [
            {"name": "KeySun", "type": "SUN", "loc": [8, -8, 12], "energy": 2.4, "color": [1.0, 0.99, 0.96], "look_at": [0, 0, 0]},
        ]
    for li, lt in enumerate(lights):
        ltype = lt.get("type", "AREA")
        bpy.ops.object.light_add(type=ltype, location=tuple(lt["loc"]))
        lo = bpy.context.active_object
        lo.name = lt.get("name", f"Light_{li}")
        lo.data.energy = float(lt.get("energy", 500))
        lo.data.color = tuple(lt.get("color", [1.0, 1.0, 1.0]))
        if ltype == "AREA":
            lo.data.size = float(lt.get("size", 3.0))
        if "look_at" in lt:
            direction = Vector(lt["look_at"]) - lo.location
            lo.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()

    world = bpy.data.worlds.new("PrevisWorld")
    bpy.context.scene.world = world
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (*amb_rgb, 1.0)
    bg.inputs["Strength"].default_value = amb_str
    return prop_summaries


def _eval_camera_shot_pose(shot_cfg: dict, u: float, fr_idx: int, actor_trajs: dict[str, np.ndarray]) -> tuple[Vector, Vector]:
    mode = shot_cfg.get("mode", "dolly_push")
    ue = smoothstep(u)
    p0 = Vector(shot_cfg.get("pos_start", [-2.2, -4.6, 1.5]))
    p1 = Vector(shot_cfg.get("pos_end", shot_cfg.get("pos_start", [-2.2, -4.6, 1.5])))
    arc_pull = float(shot_cfg.get("arc_pull", 0.55))

    if mode == "crane_arc":
        pos = p0.lerp(p1, ue)
        pos.y -= arc_pull * math.sin(math.pi * max(0.0, min(1.0, u)))
        pos.z += 0.25 * math.sin(math.pi * max(0.0, min(1.0, u)))
    elif mode in ("dolly_push", "handheld"):
        pos = p0.lerp(p1, ue)
        if mode == "handheld":
            amp = float(shot_cfg.get("handheld_amp", 0.025))
            pos.x += amp * math.sin(fr_idx * 0.41)
            pos.z += amp * 0.7 * math.cos(fr_idx * 0.57)
    else:
        pos = p0.copy()

    tgt_actor = shot_cfg.get("target_actor")
    if tgt_actor and tgt_actor in actor_trajs:
        tr = actor_trajs[tgt_actor]
        idx = max(0, min(len(tr) - 1, fr_idx))
        joint = int(shot_cfg.get("target_joint", 12))  # default Neck/Chest height
        tgt = Vector(tr[idx, joint].tolist()) + Vector(shot_cfg.get("target_offset", [0.0, 0.0, 0.08]))
    else:
        t0 = Vector(shot_cfg.get("target_start", [0.0, 1.0, 1.2]))
        t1 = Vector(shot_cfg.get("target_end", shot_cfg.get("target_start", [0.0, 1.0, 1.2])))
        tgt = t0.lerp(t1, ue)
    return pos, tgt


def build_cameras(cfg: dict, n_frames: int, fps: int, actor_trajs: dict[str, np.ndarray], dof_cfg: dict) -> dict[int, bpy.types.Object]:
    """
    Build either a single legacy `camera` or a multi-shot `shots` cut list using Blender Timeline Markers.
    Separate camera objects per cut prevent motion-blur smears across hard edit cuts!
    Returns frame->Camera map for deterministic headless rendering.
    """
    scene = bpy.context.scene
    shots = cfg.get("shots")
    if not shots:
        cam_cfg = cfg.get("camera", {})
        shots = [dict(cam_cfg, start_s=0.0, end_s=n_frames / float(fps), name="Shot_01")]

    use_dof_global = bool(dof_cfg.get("enabled", False))
    default_fstop = float(dof_cfg.get("fstop", 2.4))

    frame_cam_map: dict[int, bpy.types.Object] = {}
    for si, scfg in enumerate(shots):
        f_start = max(1, int(round(float(scfg.get("start_s", 0.0)) * fps)) + 1)
        f_end = min(n_frames, int(round(float(scfg.get("end_s", n_frames / float(fps))) * fps)))
        if f_end < f_start:
            continue

        bpy.ops.object.camera_add(location=(0, -5, 1.5))
        cam = bpy.context.active_object
        cam.name = scfg.get("name", f"Cam_Shot_{si + 1:02d}")
        cam.data.lens = float(scfg.get("lens_mm", 35.0))
        cam.data.sensor_width = float(scfg.get("sensor_width_mm", 36.0))
        cam.data.clip_end = 250.0

        shot_dof = scfg.get("dof", use_dof_global)
        if shot_dof:
            cam.data.dof.use_dof = True
            cam.data.dof.aperture_fstop = float(scfg.get("fstop", default_fstop))

        # Bind camera to Blender timeline marker (clean cuts in Blender GUI too!)
        mk = scene.timeline_markers.new(cam.name, frame=f_start)
        mk.camera = cam

        span = max(1, f_end - f_start)
        # Keyframe [f_start - 1 .. f_end + 1] so motion blur at cut boundaries extrapolates smoothly along THIS shot!
        for fr in range(f_start - 1, f_end + 2):
            u = (fr - f_start) / float(span)
            pos, tgt = _eval_camera_shot_pose(scfg, u, fr - 1, actor_trajs)
            cam.location = pos
            cam.rotation_euler = (tgt - pos).to_track_quat("-Z", "Y").to_euler()
            cam.keyframe_insert(data_path="location", frame=fr)
            cam.keyframe_insert(data_path="rotation_euler", frame=fr)
            if shot_dof:
                cam.data.dof.focus_distance = max(0.3, (tgt - pos).length)
                cam.data.dof.keyframe_insert(data_path="focus_distance", frame=fr)

        for fr in range(f_start, f_end + 1):
            frame_cam_map[fr] = cam

    # Fill any gaps cleanly with last/first valid camera
    first_cam = next(iter(frame_cam_map.values()))
    last_cam = first_cam
    for fr in range(1, n_frames + 1):
        if fr in frame_cam_map:
            last_cam = frame_cam_map[fr]
        else:
            frame_cam_map[fr] = last_cam
    scene.camera = frame_cam_map[1]
    return frame_cam_map


def configure_render(engine: str, width: int, height: int, fps: int, n_frames: int, samples: int, motion_blur_cfg: dict, style: str = "mannequin"):
    scene = bpy.context.scene
    scene.frame_start = 1
    scene.frame_end = n_frames
    scene.render.fps = fps
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.use_persistent_data = True
    if style == "striped_capsule":
        # Preserve vivid saturated character & prop colors (avoid AgX pastel desaturation!)
        scene.view_settings.view_transform = "Standard"
        scene.view_settings.look = "None"

    mb_enabled = bool(motion_blur_cfg.get("enabled", False))
    scene.render.use_motion_blur = mb_enabled
    if mb_enabled:
        scene.render.motion_blur_shutter = float(motion_blur_cfg.get("shutter", 0.5))

    if engine == "workbench":
        scene.render.engine = "BLENDER_WORKBENCH"
        scene.display.shading.light = "FLAT"
        scene.display.shading.color_type = "MATERIAL"
        scene.display.shading.show_shadows = False
    else:
        scene.render.engine = "CYCLES"
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = "CUDA"
        prefs.get_devices()
        for d in prefs.devices:
            d.use = (d.type == "CUDA")
        scene.cycles.device = "GPU"
        scene.cycles.samples = samples
        scene.cycles.use_denoising = True
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
        try:
            scene.cycles.denoising_use_gpu = True
        except Exception:
            pass
        if mb_enabled:
            try:
                scene.cycles.motion_blur_position = "CENTER"
            except Exception:
                pass
        scene.cycles.max_bounces = 2
        scene.cycles.diffuse_bounces = 1
        scene.cycles.glossy_bounces = 1


def write_seedance_prompt(
    out_dir: Path,
    cfg: dict,
    actor_summaries: list[dict],
    prop_summaries: list[dict],
    dur_s: float,
) -> Path:
    """Emit Lundstrom-style Colour Key + Translation Directive prompt ready for gen_seedance.py."""
    lines = [
        "@Video1 is a coarse 3D blockout of this exact sequence. Follow it exactly for camera position, "
        "camera movement, lens perspective and cut timing, and for where each subject is, how large it is "
        "in frame, which way it faces and when it moves. Do not copy how it looks: every striped capsule "
        "is a real person, every block a real object, the grey set the real location.",
        "",
        "Colour key for @Video1:",
    ]
    for a in actor_summaries:
        entry = f"- {a['color_name'].capitalize()} and black striped capsule = {a['ref_tag']}, {a['role']}."
        if a["prop_notes"]:
            entry += " " + " ".join(a["prop_notes"])
        lines.append(entry)

    for p in prop_summaries:
        ref_part = f"{p['ref_tag']}" if p["ref_tag"] else p["name"]
        desc_part = f" ({p['description']})" if p["description"] else ""
        lines.append(f"- {p['colour_key'].capitalize()} = {ref_part}{desc_part}.")

    loc_ref = cfg.get("location_ref")
    if loc_ref:
        lines.append(f"- Grey ground and grey set geometry = {loc_ref}.")

    any_limbs = any(a["limbs"] != "none" for a in actor_summaries)
    limb_clause = " The rods are arms and legs; they show where the limbs go and when." if any_limbs else ""
    lines.append(
        f"- The white dots on a capsule are its eyes and show which way that person faces.{limb_clause} "
        "The real people move like people."
    )

    look_note = cfg.get("cinematography")
    if look_note:
        lines.extend(["", f"Cinematography & look: {look_note}"])

    shots = cfg.get("shots", [])
    if any(s.get("action") for s in shots):
        lines.extend(["", "Sequence beats:"])
        for si, s in enumerate(shots, start=1):
            if s.get("action"):
                lines.append(
                    f"- Shot {si} ({float(s.get('start_s', 0)):.1f}s-{float(s.get('end_s', dur_s)):.1f}s, "
                    f"{int(round(float(s.get('lens_mm', 35))))}mm): {s['action']}"
                )

    prompt_text = "\n".join(lines).strip() + "\n"
    prompt_path = out_dir / "seedance_prompt.txt"
    prompt_path.write_text(prompt_text, encoding="utf-8")

    # Also write machine-readable manifest for gen_seedance.py / audit tools
    manifest = {
        "duration_s": dur_s,
        "recommended_seedance_duration": max(4, min(30, math.ceil(dur_s - 0.05))),
        "exceeds_30s_cap": dur_s > 30.0,
        "warn_split_recommended": dur_s > 17.0,
        "video_blockout": str(out_dir / "previs_720p.mp4"),
        "prompt_file": str(prompt_path),
        "actors": actor_summaries,
        "props": prop_summaries,
    }
    (out_dir / "blockout_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return prompt_path


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True, help="Path to scene JSON")
    ap.add_argument("--out-dir", required=True, help="Output directory")
    ap.add_argument("--style", choices=("auto", "striped_capsule", "mannequin"), default="auto")
    ap.add_argument("--engine", choices=("cycles", "workbench"), default="cycles")
    ap.add_argument("--samples", type=int, default=6)
    ap.add_argument("--dof", action="store_true", help="Enable camera Depth of Field (overrides JSON)")
    ap.add_argument("--motion-blur", action="store_true", help="Enable Cycles Motion Blur (overrides JSON)")
    ap.add_argument("--no-render", action="store_true", help="Only save .blend + frame0_clay.png + prompt")
    return ap.parse_args(argv)


def main():
    args = parse_args()
    cfg = json.loads(Path(args.scene).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    style = cfg.get("style", "mannequin") if args.style == "auto" else args.style
    fps = int(cfg.get("fps", 24))
    dur_s = float(cfg.get("duration_s", 5.0))
    n_frames = int(round(dur_s * fps))
    w = int(cfg.get("width", 1280))
    h = int(cfg.get("height", 720))

    if dur_s > 30.0:
        print(f"[WARN] duration_s={dur_s}s exceeds Seedance 2.5 30s hard cap! Split into <=17s sections.", flush=True)
    elif dur_s > 17.0:
        print(f"[TIP] duration_s={dur_s}s > 17s: consider splitting into 10-17s sections for tighter AI continuity.", flush=True)
    if abs(dur_s - round(dur_s)) > 0.05:
        print(f"[WARN] duration_s={dur_s}s is not a whole number of seconds. Seedance only generates whole seconds, so "
              f"gen_seedance.py will request {math.ceil(dur_s)}s and you pay for a tail you trim away. Prefer whole seconds.", flush=True)

    dof_cfg = dict(cfg.get("dof", {}))
    if args.dof or (style == "striped_capsule" and "enabled" not in dof_cfg):
        dof_cfg["enabled"] = True
    mb_cfg = dict(cfg.get("motion_blur", {}))
    if args.motion_blur or (style == "striped_capsule" and "enabled" not in mb_cfg):
        mb_cfg["enabled"] = True

    bpy.ops.wm.read_factory_settings(use_empty=True)
    register_custom_poses(cfg.get("poses", {}))
    configure_render(args.engine, w, h, fps, n_frames, args.samples, mb_cfg, style=style)
    prop_summaries = build_set(cfg.get("set", {}), n_frames, fps, style)

    actors_col = bpy.data.collections.new("Actors")
    bpy.context.scene.collection.children.link(actors_col)
    actor_trajs: dict[str, np.ndarray] = {}
    actor_summaries: list[dict] = []
    for ai, acfg in enumerate(cfg.get("actors", [])):
        acfg["_fps"] = fps
        traj = build_actor_motion(acfg, n_frames, fps)
        actor_trajs[acfg["name"]] = traj
        if style == "striped_capsule":
            summary = build_striped_capsule_actor(acfg, traj, ai, actors_col)
            actor_summaries.append(summary)
        else:
            build_mannequin_actor(acfg, traj, actors_col)
        print(f"[actor] Built '{acfg['name']}' ({style}, {n_frames} frames)", flush=True)

    frame_cam_map = build_cameras(cfg, n_frames, fps, actor_trajs, dof_cfg)

    if style == "striped_capsule":
        p_path = write_seedance_prompt(out_dir, cfg, actor_summaries, prop_summaries, dur_s)
        print(f"[prompt] Saved Colour Key prompt -> {p_path}", flush=True)

    blend_path = out_dir / "scene.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
    print(f"[blend] Saved {blend_path}", flush=True)

    scene = bpy.context.scene
    scene.camera = frame_cam_map[1]
    scene.frame_set(1)
    scene.render.image_settings.file_format = "PNG"
    f0_path = out_dir / "frame0_clay.png"
    scene.render.filepath = str(f0_path)
    bpy.ops.render.render(write_still=True)
    print(f"[frame0] Saved {f0_path}", flush=True)

    if args.no_render:
        return

    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="bprev_") as td:
        tdp = Path(td)
        scene.render.image_settings.file_format = "JPEG"
        scene.render.image_settings.quality = 92
        for fr in range(1, n_frames + 1):
            scene.camera = frame_cam_map[fr]
            scene.frame_set(fr)
            scene.render.filepath = str(tdp / f"f_{fr:04d}.jpg")
            bpy.ops.render.render(write_still=True)
        elapsed = time.time() - t0
        print(f"[render] Rendered {n_frames} frames ({args.engine}, {style}, dof={dof_cfg.get('enabled')}, mb={mb_cfg.get('enabled')}) in {elapsed:.1f}s ({elapsed/n_frames:.3f}s/f)", flush=True)

        mp4_path = out_dir / "previs_720p.mp4"
        subprocess.run([
            "ffmpeg", "-y", "-loglevel", "error",
            "-framerate", str(fps), "-i", str(tdp / "f_%04d.jpg"),
            "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(mp4_path),
        ], check=True)
        print(f"[mp4] Saved {mp4_path}", flush=True)

        idxs = [max(1, min(n_frames, int(round(1 + (n_frames - 1) * q)))) for q in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)]
        qc_dir = tdp / "qc"
        qc_dir.mkdir()
        for k, fr in enumerate(idxs):
            shutil.copy2(tdp / f"f_{fr:04d}.jpg", qc_dir / f"q_{k}.jpg")
        qc_path = out_dir / "qc_strip.jpg"
        subprocess.run([
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(qc_dir / "q_%d.jpg"),
            "-vf", "scale=426:240,tile=3x2",
            str(qc_path),
        ], check=True)
        print(f"[qc] Saved {qc_path}", flush=True)


if __name__ == "__main__":
    main()
