#!/usr/bin/env python3
"""
Lift `measured_3d_tracks.json` (extracted from ANY real video via Depth-Anything-V2 + Keypoint R-CNN)
directly into 3D Blender Cycles CUDA matte-clay mannequins + editable `.blend` file!

Every single tracked actor gets temporally smoothed 3D anatomical clay limbs rendered from the exact
matching camera perspective — zero original pixels, zero copyright likeness, 100% real stunt timing!

Run:
  ~/.local/bin/blender --background --python tools/render_measured_blender.py -- \
      --tracks shared/previs_demos/out_300_measured/measured_3d_tracks.json \
      --out-dir shared/previs_demos/out_300_measured
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import bpy
from mathutils import Vector
import numpy as np

# COCO 17-joint anatomical bone map: (ja, jb, radius_m, region)
# 0=nose, 5=Lsh, 6=Rsh, 7=Lelb, 8=Relb, 9=Lwri, 10=Rwri, 11=Lhip, 12=Rhip, 13=Lkn, 14=Rkn, 15=Lank, 16=Rank
COCO_BONES = [
    (5,  6,  0.080, "upper"),  # Shoulders
    (11, 12, 0.088, "lower"),  # Hips
    (5,  11, 0.095, "upper"),  # L torso side
    (6,  12, 0.095, "upper"),  # R torso side
    (5,  7,  0.056, "skin"),   # L upper arm
    (7,  9,  0.046, "skin"),   # L forearm
    (6,  8,  0.056, "skin"),   # R upper arm
    (8,  10, 0.046, "skin"),   # R forearm
    (11, 13, 0.074, "lower"),  # L thigh
    (13, 15, 0.054, "lower"),  # L shin
    (12, 14, 0.074, "lower"),  # R thigh
    (14, 16, 0.054, "lower"),  # R shin
]

TRACK_PALETTES = [
    # (upper, lower, skin)
    ((0.85, 0.22, 0.18), (0.14, 0.10, 0.08), (0.76, 0.56, 0.44)),  # Track 0: crimson-accented hero
    ((0.18, 0.22, 0.28), (0.11, 0.13, 0.16), (0.52, 0.44, 0.38)),  # Track 1: dark warrior
    ((0.26, 0.22, 0.18), (0.12, 0.11, 0.10), (0.58, 0.48, 0.40)),  # Track 2: bronze warrior
    ((0.22, 0.28, 0.24), (0.12, 0.14, 0.12), (0.55, 0.46, 0.40)),  # Track 3
    ((0.30, 0.20, 0.26), (0.14, 0.11, 0.13), (0.54, 0.44, 0.38)),  # Track 4
    ((0.40, 0.38, 0.36), (0.18, 0.18, 0.18), (0.60, 0.52, 0.46)),  # Track 5+
]


def make_mat(name: str, rgb: tuple[float, float, float], rough: float = 0.75):
    m = bpy.data.materials.new(name)
    bsdf = m.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*rgb, 1.0)
    bsdf.inputs["Roughness"].default_value = rough
    return m


def make_unit_cyl(name: str):
    bpy.ops.mesh.primitive_cylinder_add(vertices=14, radius=1.0, depth=1.0, location=(0, 0, 0.5))
    o = bpy.context.active_object
    bpy.ops.object.transform_apply(location=True, rotation=False, scale=False)
    bpy.ops.object.shade_smooth()
    me = o.data; me.name = name
    bpy.data.objects.remove(o, do_unlink=True)
    return me


def make_unit_sph(name: str):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=14, ring_count=10, radius=1.0)
    o = bpy.context.active_object
    bpy.ops.object.shade_smooth()
    me = o.data; me.name = name
    bpy.data.objects.remove(o, do_unlink=True)
    return me


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracks", required=True)
    ap.add_argument("--out-dir", required=True)
    return ap.parse_args(argv)


def main():
    args = parse_args()
    meta = json.loads(Path(args.tracks).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    W_src, H_src = int(meta["width"]), int(meta["height"])
    FPS = int(meta["fps"])
    N = int(meta["n_frames"])
    focal_px = float(meta["focal_px"])
    frames = meta["frames"]

    # Collect per-track presence across all frames & keep tracks appearing in >= 5 frames
    track_frames: dict[int, dict[int, np.ndarray]] = {}
    for fi, acts in enumerate(frames):
        for a in acts:
            tid = int(a["tid"])
            track_frames.setdefault(tid, {})[fi] = np.asarray(a["j3d"], dtype=np.float32)

    valid_tids = [tid for tid, d in sorted(track_frames.items(), key=lambda kv: -len(kv[1])) if len(d) >= 5][:10]
    print(f"[blender-measured] Building {len(valid_tids)} persistent 3D actors across {N} frames...", flush=True)

    # Temporally smooth each valid track over contiguous active spans (3-frame moving average -> eliminates pose jitter!)
    smooth_tracks: dict[int, dict[int, np.ndarray]] = {}
    for tid in valid_tids:
        raw_d = track_frames[tid]
        out_d = {}
        for fi, pts in raw_d.items():
            acc = pts.copy() * 0.56
            w_sum = 0.56
            if (fi - 1) in raw_d:
                acc += raw_d[fi - 1] * 0.22; w_sum += 0.22
            if (fi + 1) in raw_d:
                acc += raw_d[fi + 1] * 0.22; w_sum += 0.22
            out_d[fi] = acc / w_sum
        smooth_tracks[tid] = out_d

    # Setup Blender scene (matching exact 16:9 camera intrinsics of source video!)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.frame_start = 1
    scene.frame_end = N
    scene.render.fps = FPS
    scene.render.resolution_x = 1280
    scene.render.resolution_y = 720
    scene.render.use_persistent_data = True
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "CUDA"
    prefs.get_devices()
    for d in prefs.devices:
        d.use = (d.type == "CUDA")
    scene.cycles.device = "GPU"
    scene.cycles.samples = 6
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    try:
        scene.cycles.denoising_use_gpu = True
    except Exception:
        pass
    scene.cycles.max_bounces = 2

    # Camera at origin looking straight along +Y with exact focal_px matching source!
    bpy.ops.object.camera_add(location=(0.0, 0.0, 0.0), rotation=(math.pi / 2.0, 0.0, 0.0))
    cam = bpy.context.active_object
    cam.data.sensor_width = 36.0
    cam.data.lens = float(focal_px / W_src * 36.0)
    cam.data.clip_end = 100.0
    scene.camera = cam

    # Subtle neutral warm studio lighting + clean backdrop (100% @Video1 hygienic!)
    bpy.ops.object.light_add(type="AREA", location=(-3.0, 0.5, 4.5))
    l1 = bpy.context.active_object
    l1.data.energy = 1200; l1.data.color = (1.0, 0.72, 0.40); l1.data.size = 5.0
    l1.rotation_euler = (Vector((0, 4.5, 0)) - l1.location).to_track_quat("-Z", "Y").to_euler()

    bpy.ops.object.light_add(type="AREA", location=(4.0, 6.0, 3.0))
    l2 = bpy.context.active_object
    l2.data.energy = 1500; l2.data.color = (1.0, 0.55, 0.25); l2.data.size = 4.0
    l2.rotation_euler = (Vector((0, 4.0, 0)) - l2.location).to_track_quat("-Z", "Y").to_euler()

    world = bpy.data.worlds.new("MeasuredWorld")
    scene.world = world
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0.06, 0.05, 0.04, 1.0)
    bg.inputs["Strength"].default_value = 0.8

    # Ground plane below average lowest foot Z
    all_fz = [float(min(pts[15, 2], pts[16, 2])) for d in smooth_tracks.values() for pts in d.values()]
    ground_z = float(np.percentile(all_fz, 8)) if all_fz else -1.1
    m_fl = make_mat("Ground", (0.14, 0.11, 0.08), rough=0.88)
    bpy.ops.mesh.primitive_plane_add(size=40, location=(0, 6, ground_z))
    bpy.context.active_object.data.materials.append(m_fl)

    # Build 3D clay mannequins for each tracked warrior
    u_cyl = make_unit_cyl("m_cyl")
    u_sph = make_unit_sph("m_sph")
    z_ax = Vector((0, 0, 1))
    col = bpy.data.collections.new("MeasuredActors")
    scene.collection.children.link(col)

    for rank, tid in enumerate(valid_tids):
        pal = TRACK_PALETTES[rank % len(TRACK_PALETTES)]
        mats = {
            "upper": make_mat(f"t{tid}_u", pal[0]),
            "lower": make_mat(f"t{tid}_l", pal[1]),
            "skin":  make_mat(f"t{tid}_s", pal[2]),
        }
        bones_o = []
        for bi, (ja, jb, rad, tag) in enumerate(COCO_BONES):
            o = bpy.data.objects.new(f"A{tid}_b{bi:02d}", u_cyl.copy())
            o.data.materials.append(mats[tag])
            o.rotation_mode = "QUATERNION"
            col.objects.link(o)
            bones_o.append((o, ja, jb, rad))
        # Torso core fill + head + key joints
        torso_o = bpy.data.objects.new(f"A{tid}_torso", u_cyl.copy())
        torso_o.data.materials.append(mats["upper"])
        torso_o.rotation_mode = "QUATERNION"
        col.objects.link(torso_o)

        head_o = bpy.data.objects.new(f"A{tid}_head", u_sph.copy())
        head_o.data.materials.append(mats["skin"])
        col.objects.link(head_o)

        joint_os = []
        for jid, rad, tag in [(5, 0.068, "upper"), (6, 0.068, "upper"), (7, 0.052, "skin"), (8, 0.052, "skin"),
                              (11, 0.072, "lower"), (12, 0.072, "lower"), (13, 0.060, "lower"), (14, 0.060, "lower")]:
            o = bpy.data.objects.new(f"A{tid}_j{jid:02d}", u_sph.copy())
            o.data.materials.append(mats[tag])
            col.objects.link(o)
            joint_os.append((o, jid, rad))

        d_frames = smooth_tracks[tid]
        for fi in range(N):
            fr = fi + 1
            if fi not in d_frames:
                # Hide cleanly when actor is not visible in this frame!
                for o, *_ in bones_o:
                    o.scale = (0.0001, 0.0001, 0.0001); o.keyframe_insert("scale", frame=fr)
                torso_o.scale = (0.0001, 0.0001, 0.0001); torso_o.keyframe_insert("scale", frame=fr)
                head_o.scale = (0.0001, 0.0001, 0.0001); head_o.keyframe_insert("scale", frame=fr)
                for o, *_ in joint_os:
                    o.scale = (0.0001, 0.0001, 0.0001); o.keyframe_insert("scale", frame=fr)
                continue

            pts = d_frames[fi]
            # Scale limb radii smoothly to actor's apparent torso height so proportions stay realistic
            sh_mid = (pts[5] + pts[6]) * 0.5
            hip_mid = (pts[11] + pts[12]) * 0.5
            torso_len = float(np.linalg.norm(sh_mid - hip_mid))
            s_fac = float(np.clip(torso_len / 0.50, 0.55, 1.45))

            for o, ja, jb, rad in bones_o:
                pa, pb = Vector(pts[ja].tolist()), Vector(pts[jb].tolist())
                v = pb - pa
                L = max(0.01, min(1.2, v.length))
                o.location = pa
                o.rotation_quaternion = z_ax.rotation_difference(v.normalized() if v.length > 1e-4 else z_ax)
                o.scale = (rad * s_fac, rad * s_fac, L)
                o.keyframe_insert("location", frame=fr)
                o.keyframe_insert("rotation_quaternion", frame=fr)
                o.keyframe_insert("scale", frame=fr)

            # Solid torso cylinder connecting hip_mid -> sh_mid
            pa_t, pb_t = Vector(hip_mid.tolist()), Vector(sh_mid.tolist())
            vt = pb_t - pa_t
            torso_o.location = pa_t
            torso_o.rotation_quaternion = z_ax.rotation_difference(vt.normalized() if vt.length > 1e-4 else z_ax)
            torso_o.scale = (0.14 * s_fac, 0.11 * s_fac, max(0.05, vt.length))
            torso_o.keyframe_insert("location", frame=fr)
            torso_o.keyframe_insert("rotation_quaternion", frame=fr)
            torso_o.keyframe_insert("scale", frame=fr)

            head_o.location = Vector(pts[0].tolist())
            head_o.scale = (0.11 * s_fac, 0.11 * s_fac, 0.13 * s_fac)
            head_o.keyframe_insert("location", frame=fr)
            head_o.keyframe_insert("scale", frame=fr)

            for o, jid, rad in joint_os:
                o.location = Vector(pts[jid].tolist())
                r = rad * s_fac
                o.scale = (r, r, r)
                o.keyframe_insert("location", frame=fr)
                o.keyframe_insert("scale", frame=fr)

    blend_p = out_dir / "measured_300.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_p))
    print(f"[blend] Saved {blend_p}", flush=True)

    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="bm300_") as td:
        tdp = Path(td)
        scene.render.image_settings.file_format = "JPEG"
        scene.render.image_settings.quality = 90
        for fr in range(1, N + 1):
            scene.frame_set(fr)
            scene.render.filepath = str(tdp / f"f_{fr:04d}.jpg")
            bpy.ops.render.render(write_still=True)
        el = time.time() - t0
        print(f"[render] Rendered {N} measured 3D clay frames in {el:.1f}s ({el/N:.3f}s/f)", flush=True)

        mp4_p = out_dir / "blender_measured_300.mp4"
        subprocess.run([
            "ffmpeg", "-y", "-loglevel", "error",
            "-framerate", str(FPS), "-i", str(tdp / "f_%04d.jpg"),
            "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(mp4_p),
        ], check=True)
        print(f"[mp4] Saved {mp4_p}", flush=True)


if __name__ == "__main__":
    main()
