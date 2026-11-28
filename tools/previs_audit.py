#!/usr/bin/env python3
"""
Reusable 3D Geometric Telemetry & Blocking Auditor for Blender Previs Scenes.

Runs inside Blender headless on ANY `.blend` file produced by our previs tools:
  ~/.local/bin/blender --background scene.blend --python tools/previs_audit.py -- \
      --out-dir <dir> --hero Leonidas --targets Persian_1,Persian_2,Persian_3 \
      --impact-frames 42,126

Measures objective, un-fakeable 3D metrics BEFORE the visual Critic subagent grades the pixels:
  1. Head/Crest & Body Frustum Framing (detects cropped helmets/heads or off-screen heroes)
  2. Impact Contact Distance (exact 3D distance between hero weapon/foot and target torso at impact frames)
  3. Airborne / Foot-Float & Floor-Sink Anomalies (catches trampoline-jump or floating-feet mocap bugs)
  4. Hero Silhouette Angle vs. Camera (detects camera drifting behind cape/back instead of clean 3/4 side profile)
  5. Weapon Self-Clipping (checks if sword/shield intersects owner's own thigh/torso)
  6. Focal-Length & Speed-Ramp Sharpness (measures lens punch-in range & ramp speed)
  7. Renders a clean Top-Down 2D Blocking Diagram (`blocking_topdown.png`) showing exact actor & camera paths!
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector
import numpy as np


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--hero", default="Leonidas")
    ap.add_argument("--targets", default="Persian_1,Persian_2,Persian_3")
    ap.add_argument("--impact-frames", default="")
    return ap.parse_args(argv)


def get_obj(name: str):
    return bpy.data.objects.get(name)


def world_pos(obj) -> Vector:
    return obj.matrix_world.translation.copy()


def main():
    args = parse_args()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    scene = bpy.context.scene
    cam = scene.camera
    assert cam is not None, "No active camera in .blend!"

    hero = args.hero
    targets = [t.strip() for t in args.targets.split(",") if t.strip()]
    impact_frames = [int(x) for x in args.impact_frames.split(",") if x.strip()]

    f_start, f_end = scene.frame_start, scene.frame_end
    n_f = f_end - f_start + 1

    hero_head = get_obj(f"{hero}_head")
    hero_crest = get_obj(f"{hero}_crest")
    hero_pelvis = get_obj(f"{hero}_j00")
    hero_sword = get_obj(f"{hero}_sword")
    hero_lfoot = get_obj(f"{hero}_j04")
    hero_rfoot = get_obj(f"{hero}_j08")
    hero_lsh = get_obj(f"{hero}_j14")
    hero_rsh = get_obj(f"{hero}_j18")

    # Metrics accumulators
    head_clipped_frames = []
    head_margin_min = 1.0
    back_turned_frames = []
    lenses = []
    hero_xy, cam_xy = [], []
    target_xy = {t: [] for t in targets}
    target_float_anomalies = {t: [] for t in targets}
    hero_float_anomalies = []
    self_clip_frames = []

    impact_reports = {}

    for fr in range(f_start, f_end + 1):
        scene.frame_set(fr)
        lenses.append(float(cam.data.lens))
        c_pos = world_pos(cam)
        cam_xy.append((float(c_pos.x), float(c_pos.y)))

        if hero_pelvis:
            hp = world_pos(hero_pelvis)
            hero_xy.append((float(hp.x), float(hp.y)))

        # 1. Head/Crest framing inside 16:9 camera frustum [0..1] x [0..1]
        check_pt = world_pos(hero_crest) + Vector((0, 0, 0.06)) if hero_crest else (world_pos(hero_head) + Vector((0, 0, 0.12)) if hero_head else None)
        if check_pt is not None:
            ndc = world_to_camera_view(scene, cam, check_pt)
            margin = min(ndc.x, 1.0 - ndc.x, ndc.y, 1.0 - ndc.y)
            head_margin_min = min(head_margin_min, float(margin))
            if ndc.z <= 0 or ndc.x < 0.03 or ndc.x > 0.97 or ndc.y < 0.03 or ndc.y > 0.96:
                head_clipped_frames.append({"frame": fr, "u": round(float(ndc.x), 3), "v": round(float(ndc.y), 3)})

        # 2. Hero silhouette readability vs camera (dot product of hero forward vector vs camera-to-hero vector)
        # If dot > 0.65, hero is facing AWAY from camera (we are staring at his back/cape!)
        if hero_lsh and hero_rsh and hero_pelvis:
            left_v = (world_pos(hero_lsh) - world_pos(hero_rsh))
            left_v.z = 0
            if left_v.length > 1e-4:
                left_v.normalize()
                # Right-handed: left x up = forward
                fwd_v = left_v.cross(Vector((0, 0, 1))).normalized()
                cam_to_hero = (world_pos(hero_pelvis) - c_pos)
                cam_to_hero.z = 0
                cam_to_hero.normalize()
                away_dot = float(fwd_v.dot(cam_to_hero))
                if away_dot > 0.58:
                    back_turned_frames.append({"frame": fr, "away_dot": round(away_dot, 3)})

        # 3. Hero foot height check
        if hero_lfoot and hero_rfoot:
            min_fz = min(float(world_pos(hero_lfoot).z), float(world_pos(hero_rfoot).z))
            if min_fz > 0.25 or min_fz < -0.05:
                hero_float_anomalies.append({"frame": fr, "min_foot_z": round(min_fz, 3)})

        # 4. Sword self-clipping check (distance from sword center to hero's own knees/thighs)
        if hero_sword and hero_pelvis:
            sw_p = world_pos(hero_sword)
            for jnm in (f"{hero}_j02", f"{hero}_j06", f"{hero}_j10"):
                jo = get_obj(jnm)
                if jo and (sw_p - world_pos(jo)).length < 0.16:
                    self_clip_frames.append({"frame": fr, "joint": jnm, "dist_m": round(float((sw_p - world_pos(jo)).length), 3)})
                    break

        # 5. Targets: track XY + airborne/trampoline anomalies (both feet > 0.35m off ground!)
        for t in targets:
            tp = get_obj(f"{t}_j00")
            tlf = get_obj(f"{t}_j04")
            trf = get_obj(f"{t}_j08")
            if tp:
                p = world_pos(tp)
                target_xy[t].append((float(p.x), float(p.y)))
            if tlf and trf:
                mfz = min(float(world_pos(tlf).z), float(world_pos(trf).z))
                if mfz > 0.32 or mfz < -0.05:
                    target_float_anomalies[t].append({"frame": fr, "min_foot_z": round(mfz, 3)})

        # 6. Impact frame contact & framing audit
        if fr in impact_frames and hero_pelvis:
            hp = world_pos(hero_pelvis)
            nearest_t, nearest_d = None, 999.0
            for t in targets:
                tp = get_obj(f"{t}_j10") or get_obj(f"{t}_j00")
                if not tp:
                    continue
                tp_v = world_pos(tp)
                # Best striker point: sword tip, sword center, right foot, right toe, or left shield
                strikers_pts = []
                sw_o = get_obj(f"{hero}_sword")
                if sw_o is not None:
                    sw_c = world_pos(sw_o)
                    sw_z = sw_o.matrix_world.to_3x3() @ Vector((0, 0, 1))
                    sw_z.normalize()
                    strikers_pts.extend([sw_c, sw_c + sw_z * 0.36, sw_c - sw_z * 0.20])
                for nm_s in (f"{hero}_j07", f"{hero}_j08", f"{hero}_j20", f"{hero}_shield"):
                    so = get_obj(nm_s)
                    if so is not None:
                        strikers_pts.append(world_pos(so))
                dmin = min((pt - tp_v).length for pt in strikers_pts) if strikers_pts else 999.0
                if dmin < nearest_d:
                    nearest_d = float(dmin)
                    nearest_t = t
            # Check target head inside camera frame AND horizontal silhouette separation from hero!
            t_head = get_obj(f"{nearest_t}_head") if nearest_t else None
            t_pelv = get_obj(f"{nearest_t}_j00") if nearest_t else None
            t_ndc = world_to_camera_view(scene, cam, world_pos(t_head) + Vector((0, 0, 0.12))) if t_head else None
            h_ndc = world_to_camera_view(scene, cam, world_pos(hero_head)) if hero_head else None
            root_sep = float((world_pos(t_pelv) - hp).length) if t_pelv else 0.0
            impact_reports[str(fr)] = {
                "nearest_target": nearest_t,
                "min_strike_to_torso_m": round(nearest_d, 3),
                "root_separation_m": round(root_sep, 3),
                "screen_u_gap_target_minus_hero": round(float(t_ndc.x - h_ndc.x), 3) if (t_ndc and h_ndc) else None,
                "lens_mm": round(float(cam.data.lens), 1),
                "target_head_in_frame": bool(t_ndc and 0.03 <= t_ndc.x <= 0.97 and 0.03 <= t_ndc.y <= 0.97 and t_ndc.z > 0),
                "target_head_uv": [round(float(t_ndc.x), 3), round(float(t_ndc.y), 3)] if t_ndc else None,
            }

    # Measure lens ramp sharpness (max mm change per frame)
    lens_arr = np.array(lenses, dtype=np.float32)
    lens_diff = np.abs(np.diff(lens_arr)) if len(lens_arr) > 1 else np.array([0.0])

    report = {
        "n_frames": n_f,
        "hero": hero,
        "head_clipped_count": len(head_clipped_frames),
        "head_clipped_pct": round(100.0 * len(head_clipped_frames) / max(1, n_f), 1),
        "head_margin_min": round(head_margin_min, 3),
        "head_clipped_samples": head_clipped_frames[:6],
        "back_turned_count": len(back_turned_frames),
        "back_turned_pct": round(100.0 * len(back_turned_frames) / max(1, n_f), 1),
        "self_clip_count": len(self_clip_frames),
        "self_clip_samples": self_clip_frames[:5],
        "hero_airborne_or_sink_frames": len(hero_float_anomalies),
        "target_airborne_anomalies": {
            t: {"count": len(v), "max_foot_z_m": round(max((x["min_foot_z"] for x in v), default=0.0), 3)}
            for t, v in target_float_anomalies.items()
        },
        "lens_mm_range": [round(float(lens_arr.min()), 1), round(float(lens_arr.max()), 1)],
        "max_lens_mm_per_frame": round(float(lens_diff.max()), 2),
        "impacts": impact_reports,
    }
    audit_path = out_dir / "previs_audit.json"
    audit_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[audit] Saved {audit_path}")
    print(json.dumps(report, indent=2))

    # Save clean Top-Down 2D Blocking Data & render PNG via .venv PIL helper (zero deps in Blender Python!)
    W, H = 960, 480
    topdown_data = {
        "hero": hero, "hero_xy": hero_xy, "cam_xy": cam_xy, "target_xy": target_xy,
        "impact_frames": impact_frames, "f_start": f_start,
        "summary": f"TOP-DOWN BLOCKING | head_clip={report['head_clipped_pct']}% | back_turned={report['back_turned_pct']}% | self_clip={report['self_clip_count']}f",
    }
    td_json = out_dir / "blocking_data.json"
    td_json.write_text(json.dumps(topdown_data), encoding="utf-8")
    map_path = out_dir / "blocking_topdown.png"
    venv_py = Path(__file__).resolve().parent.parent / ".venv/bin/python"
    if venv_py.exists():
        helper = f"""
import json, math
from PIL import Image, ImageDraw
d = json.load(open({str(td_json)!r}))
W, H = 960, 480
im = Image.new("RGB", (W, H), (14, 16, 20))
dr = ImageDraw.Draw(im)
all_pts = d["hero_xy"] + d["cam_xy"] + [p for pts in d["target_xy"].values() for p in pts]
xs = [p[0] for p in all_pts] or [-2, 12]
ys = [p[1] for p in all_pts] or [-6, 5]
x0, x1 = min(xs) - 1.5, max(xs) + 1.5
y0, y1 = min(ys) - 1.5, max(ys) + 1.5
def to_px(pt):
    return (int((pt[0]-x0)/max(1e-4,x1-x0)*(W-80)+40), int(H-((pt[1]-y0)/max(1e-4,y1-y0)*(H-80)+40)))
for gx in range(int(math.floor(x0)), int(math.ceil(x1))+1, 2):
    dr.line([to_px((gx,y0)), to_px((gx,y1))], fill=(28,32,38), width=1)
for gy in range(int(math.floor(y0)), int(math.ceil(y1))+1, 2):
    dr.line([to_px((x0,gy)), to_px((x1,gy))], fill=(28,32,38), width=1)
def draw_path(pts, col, label):
    if len(pts) < 2: return
    pxs = [to_px(p) for p in pts]
    dr.line(pxs, fill=col, width=3)
    dr.ellipse([pxs[0][0]-5, pxs[0][1]-5, pxs[0][0]+5, pxs[0][1]+5], fill=col)
    dr.ellipse([pxs[-1][0]-6, pxs[-1][1]-6, pxs[-1][0]+6, pxs[-1][1]+6], outline=(255,255,255), width=2)
    dr.text((pxs[0][0]+8, pxs[0][1]-10), label, fill=col)
draw_path(d["cam_xy"], (80,210,255), "CAMERA")
draw_path(d["hero_xy"], (255,80,75), d["hero"])
cols = [(255,195,70), (240,145,50), (190,120,220)]
for ti, (t, pts) in enumerate(d["target_xy"].items()):
    draw_path(pts, cols[ti%len(cols)], t)
for fr in d["impact_frames"]:
    idx = fr - d["f_start"]
    if 0 <= idx < len(d["hero_xy"]):
        p = to_px(d["hero_xy"][idx])
        dr.ellipse([p[0]-10, p[1]-10, p[0]+10, p[1]+10], outline=(255,255,120), width=3)
        dr.text((p[0]+12, p[1]-14), f"IMP@{{fr}}", fill=(255,255,120))
dr.text((16, 12), d["summary"], fill=(210,230,240))
im.save({str(map_path)!r})
"""
        subprocess.run([str(venv_py), "-c", helper], check=True)
        print(f"[audit] Saved {map_path}")


if __name__ == "__main__":
    main()
