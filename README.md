# AI Video Studio

Reusable end-to-end pipeline for AI music videos and directed narrative shorts (**Blender 5.x Striped-Capsule Previs + Lyria 3.5 + Seedream 5.5 + Seedance 2.5 + AIST++ 3D SMPL Mocap + HyperFrames + Demucs + faster-whisper + FFmpeg**), kept separate from individual projects.

This repository holds the workflow and the tools. Projects (audio, plates, clips, renders) live under `projects/`, which is not tracked.

- **[WORKFLOW.md](WORKFLOW.md)** — the seven phases from idea to video, the stage-by-stage production playbook, the money rules, and the `project.json` / shot-list reference.
- **[phases/](phases/)** — the brief each creative phase is run from (so far: the Idea and the Lyrics).

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu124
npm install                      # HyperFrames, only for studio/ overlays
echo 'OPENROUTER_API_KEY=sk-or-...' > .env
.venv/bin/python -m pytest tests -q
```

Also needed on the machine: `ffmpeg` + `ffprobe`, `cloudflared` (serves audio/video references to Seedance over a temporary HTTPS URL), and Blender 5.x for the previs tools. Gemini tools read `GEMINI_API_KEY`. The AIST++ mocap dataset goes in `shared/mocap/aistpp/` (not tracked; download it from the AIST++ project).

## Directory Layout

```text
├── WORKFLOW.md                # Production playbook + project reference
├── phases/                    # Briefs for the creative phases (idea, lyrics, ...)
├── requirements.txt           # Pinned Python dependencies
├── tools/                     # The pipeline (table below)
├── tests/                     # Offline tests for resume, spend cap, sync decisions, timeline
├── studio/                    # HyperFrames project for motion graphics / tracked screens
├── shared/
│   ├── previs_demos/          # Example Blender scene JSONs
│   └── mocap/aistpp/          # AIST++ dataset (not tracked)
└── projects/<slug>/           # One self-contained project each (not tracked)
```

## Tools

| Stage | Tool | What it does |
|---|---|---|
| Scaffold | `init_project.py` | New project skeleton (`--narrative` for Track B) |
| Idea, lyrics | `creative.py` | Check that every beat and line traces to its source, write the readable view, record approvals |
| | `prosody.py` | Syllables, stress and end rhymes of a lyrics file (English) |
| Audio | `gen_music.py` | Lyria 3.5 song takes |
| | `analyze_audio.py` | Demucs stems + beatmap + Whisper word timestamps (`--project`) |
| | `gate_vocals.py` | Word-gated vocal slice for one window |
| | `phone_preview.py` | Temporary HTTPS page to review takes or renders on a phone |
| Look-dev | `gen_plates.py` | Plates and reference sheets (Seedream / Gemini) |
| | `prep_plates.py` | Depth maps + object boxes for plates |
| Previs | `blender_previs.py` | Striped-capsule / mannequin Blender blockouts + Colour Key prompt |
| | `previs_audit.py` | Geometric framing and blocking audit of a `.blend` scene |
| | `render_mocap_dance.py`, `render_smpl_flyovers.py` | AIST++ dance mannequin clips for `@Video1` |
| | `extract_video_pose.py`, `extract_scene_motion.py`, `render_measured_blender.py` | Lift pose and motion from real footage into mannequin previs |
| Generate | `gen_clips.py` | **Track A:** every clip of a project from its shot list |
| | `gen_seedance.py` | One Seedance clip or draft takes (`@Video1` blockouts, voice refs); resume + spend cap |
| | `gen_video.py` | Gemini Omni clips |
| | `select_take.py` | Choose or splice takes into the edit clip; records the choice |
| Lip-sync | `avsync.py` | Spectrogram sync timeline of one clip |
| | `lipsync_local.py` | Local LatentSync pass over singing clips |
| | `sync_dub.py` | Sync.so video-to-video dubbing |
| QC | `flashscan.py` | Find and fix single-frame brightness flashes |
| Assemble | `assemble_project.py` | The gate (`--check`) and the frame-locked master (+ `--upscale-1080p`) |
| | `sync_to_hyperframes.py` | Link a project's media into `studio/` |
| Shared | `project.py` | The project contract: shot ids, windows, clip paths |

## Quick Start — Music Video (Track A)

```bash
.venv/bin/python tools/init_project.py my_next_track
.venv/bin/python tools/gen_music.py --prompt-file projects/my_next_track/audio/prompt.txt --takes 2 --out projects/my_next_track/audio/track.mp3
# keep the winner as projects/my_next_track/audio/master.mp3, then:
.venv/bin/python tools/analyze_audio.py --project projects/my_next_track

# write the shot list (config/shots.json), generate plates, then:
.venv/bin/python tools/gen_clips.py --project projects/my_next_track --dry-run
.venv/bin/python tools/gen_clips.py --project projects/my_next_track --max-spend 60

.venv/bin/python tools/assemble_project.py --project projects/my_next_track --check
.venv/bin/python tools/assemble_project.py --project projects/my_next_track --upscale-1080p
```

## Quick Start — Directed Blockout (Track B)

```bash
.venv/bin/python tools/init_project.py my_short --narrative

# 1. Render a local striped-capsule multi-shot blockout ($0.00)
blender --background --python tools/blender_previs.py -- \
  --scene shared/previs_demos/demo_striped_blockout.json \
  --out-dir projects/my_short/blockouts/sec01

# 2. Two cheap 480p drafts from the auto-generated Colour Key prompt (add --dry-run to see the cost first)
.venv/bin/python tools/gen_seedance.py --draft --takes 2 --max-spend 3 \
  --video projects/my_short/blockouts/sec01/previs_720p.mp4 --match-video-duration \
  --prompt-file projects/my_short/blockouts/sec01/seedance_prompt.txt \
  --out projects/my_short/clips_480p/sec01.mp4

# 3. Pick the take, gate, assemble
.venv/bin/python tools/select_take.py --project projects/my_short --shot sec01 --take clips_480p/sec01_t2.mp4
.venv/bin/python tools/assemble_project.py --project projects/my_short --check
.venv/bin/python tools/assemble_project.py --project projects/my_short
```
