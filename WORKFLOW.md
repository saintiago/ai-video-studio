# Reusable AI Video Studio Playbook

Battle-tested workflow combining **Project #1 (`SEV-1: PUSH THE STONE`)** and the **Striped-Capsule Blender Directing** methodology (inspired by Thomas Lundström's Claude + Blender → Seedance 2.5 pipeline).

Supports two tracks:
- **Track A — Music Videos:** Lyria 3.5 → Demucs stems + beatmap → 2K Seedream 5.5 plates + AIST++ SMPL mocap → Seedance 2.5 (`gen_clips.py`) → gated, frame-locked FFmpeg assembly.
- **Track B — Directed Narrative / Commercials:** ShotDeck look-dev → Multi-angle Seedream 5.5 sheets + phonetic pangram voice refs → Coarse Striped-Capsule Blender multi-shot blockouts → `480p` Flash drafts (`--draft --takes 2`) → pick or splice takes (`select_take.py`) → `720p/1080p` Flagship / MAGI-2 → FFmpeg + optional HyperFrames VFX tracking.

Every tool takes explicit paths or a `--project`; nothing is tied to one machine or one project. The project and shot-list format is at the [end of this file](#project-reference).

---

## From Idea to Video: the Seven Phases

A music video starts from an idea, not from a shot list. Each phase is written by an agent, argued with by a critic, and approved by the owner where marked. The phases are *what gets decided, in which order*; the Stages further down are the machinery phases 3, 6 and 7 run on.

| Phase | Produces | Built on | Owner approves | Brief |
|---|---|---|---|---|
| 1. Idea | Research pool; the song's premise, conflict, progression, message, motifs | The owner's `creative/brief.md` | Yes | [phases/01_idea.md](phases/01_idea.md) |
| 2. Lyrics | Verses in which every line names its source in the pool | Idea | Yes | [phases/02_lyrics.md](phases/02_lyrics.md) |
| 3. Song | The owner's sound references and the tool that matches them, a range of music prompts, takes (generated here, or by the owner in a tool with no API), the chosen master; the words reconciled with what was recorded; then stems and beatmap (Stage 1) | Lyrics | Yes, by ear; what is heard reopens phase 2 | [phases/03_song.md](phases/03_song.md) |
| 4. Story | Pitches for the owner to pick from, then the chosen one developed: the lead, a few locations, and one scene per part of the song that runs beside the words instead of acting them out | Idea, Song | Yes, at the pitch and at the end | [phases/04_story.md](phases/04_story.md) |
| 5. Screenplay | The song mapped bar by bar, then the shot list **placed on its beats**: each shot traced to a story scene, tagged by how it is made (performance, action, still, graphic), what the model hears, its overlay and its risk. No prompts. The two or three riskiest shots are tried as paid drafts before approval | Story, beatmap | Yes, after the tests | [phases/05_screenplay.md](phases/05_screenplay.md) |
| 6. Storyboard | The lead cast and locked in `shared/characters/`, the look book (wardrobe and places, each with its context), the animatic of the whole song with HyperFrames overlays, then **plates composed to match the animatic** | Screenplay | Yes: the lead, the look book, the animatic | [phases/06_storyboard.md](phases/06_storyboard.md) |
| 7. Video | `480p` drafts of every shot, finals only of approved shots, the gate, the master | Storyboard | Yes, on the drafts | not written yet |

Until a later phase has its brief, follow the Stages below for it.

### The loop every phase runs
1. **Several candidates, not one.** Round 1 writes three that differ in substance (another side of the conflict, another voice, another structure), not in wording.
2. **Check before critique.** `tools/creative.py check <phase> --candidate <folder>` must pass. It verifies the trace (below) and writes the readable view.
3. **The critic is a fresh agent.** It receives the candidate, the pool and the phase's rubric: never the writer's reasoning, never earlier rounds. It scores each rubric item 1 to 5, quotes the evidence for each score, names the three weakest places, and says which direction a fix lies in. It does not rewrite.
4. **The writer revises**, and may keep something against the critic by writing the reason in the round's `notes.md`.
5. **Specifics beat polish.** If a revision made a line or beat safer or more general, it is reverted. The critic flags every such change.
6. **Stop rule.** Three rounds at most. Stop sooner when no rubric item of the leading candidate scores below 4, or when a round moves its total by less than 2: two fresh critics differ by a point or two on the same text, so that is a plateau. The later version stands unless its total fell by 2 or more.
7. **The owner chooses.** The two leading candidates go to the owner with a paragraph on how they differ and every unresolved disagreement between writer and critic. The owner picks, edits or sends it back.
8. **Say when none is good enough.** If the leading candidate averages under 4 a rubric item when the rounds end, the agent says so first, in plain words, and recommends starting the phase again from a different direction. It does not present the best of a weak set as a choice between two options.

Rounds are kept: `creative/rounds/<phase>/r<N>/<a|b|c>/` holds each candidate's files and its `review.json` (`{"scores": {"<item>": {"score": 4, "evidence": "…", "fix": "…"}}, "weakest": ["…"], "total": 27}`), and `r<N>/notes.md` the writer's replies.

### The trace
Everything names what it was built from, as data: pool entries are `P001…`, the idea's beats `B1…`, its motifs `M1…`, and every beat, motif and lyric line carries a `draws` list. `creative.py check` fails on anything that draws on nothing or on an id that does not exist, and reports beats with no section and motifs never used. References are studied for what they do and never copied: a quotation in the pool keeps 15 words at most, and no line or title is taken from a reference work.

### Approvals
```bash
.venv/bin/python tools/creative.py --project projects/<slug> status
.venv/bin/python tools/creative.py --project projects/<slug> approve idea --candidate creative/rounds/idea/r2/b --note "b, with the ending of a"
```
`approve` is run only on the owner's word. It copies the chosen candidate into `creative/`, and pins its hash in `creative/state.json`. From then on `status` reads `approved`; `changed` once the file is edited; `stale` when a phase it was built on has changed since. A later phase is never approved on top of one that is not `approved`.

---

## Money Rules (apply to every paid step)

1. **Dry-run first.** `--dry-run` prints the redacted payload and the estimated cost and calls nothing.
2. **Cap every run.** `--max-spend USD` on `gen_seedance.py` and `gen_clips.py` stops submitting once that much is committed (finished jobs at their real cost plus an estimate for jobs in flight). The estimate starts from the measured `720p` Flagship price (`~$0.23/s`) and switches to the real `$/s` as soon as one clip of that model and resolution finishes, so the first clip of a new model is estimated conservatively.
3. **Never pay twice.** The job id is written to `<clip>.job.json` the moment OpenRouter accepts the job. If the run crashes or the poll times out, run the same command again: it resumes that job. `--overwrite` is the only thing that abandons it.
4. **Every finished clip keeps its recipe.** `<clip>.gen.json` holds the full prompt, seed, model, resolution, duration, the path and SHA-256 of every input, the job id and the real cost. Keep it next to the clip.
5. **Low balance:** concurrency drops to `1` automatically when the API key reports less than `$10` left (keys without a limit report nothing; set `--concurrency 1` yourself).

---

## Stage 1 — Project Scaffold & Audio / Voice Lock

1. **Scaffold:**
   - Track A: `.venv/bin/python tools/init_project.py <slug>`
   - Track B: `.venv/bin/python tools/init_project.py <slug> --narrative`
   - Creates `config/`, `refs/`, `plates/`, `clips_480p/`, `clips_720p/`, `renders/`, `thumbnails/`, `scripts/`, plus `audio/stems/` + `mocap_clips/` (Track A) or `voice_refs/` + `blockouts/` (Track B), a starter `project.json` and `config/shots.json`. Track A also gets `creative/brief.md`, where phase 1 starts.
2. **Track A (Music Video Audio — `$0.08` / song):**
   - Generate 2–3 takes with `tools/gen_music.py` (`lyria-3.5`) and save the winner as `audio/master.mp3`.
   - Run `tools/analyze_audio.py --project projects/<slug>`: Demucs stems (`vocals`, `drums`, `bass`, `other`, `no_vocals`) land in `audio/stems/htdemucs/` and the beatmap in `config/beatmap_clean.json`.
   - **Correct `lines[].text` in the beatmap to the real lyrics before storyboarding.** Whisper mishears sung words; the subtitles and the gate's sung-word check both read those lines. (`analyze_audio.py` refuses to overwrite an existing beatmap for that reason.)
3. **Track B (Dialogue / Voice Refs):**
   - Generate a **phonetic pangram** (a short script covering every English phoneme) in each character's voice **performed with the exact target emotional energy** (e.g. cold/commanding vs. panicked/terrified), save to `voice_refs/<char>.mp3`, and feed it via `--audio voice_refs/<char>.mp3 --audio-full` so Seedance preserves vocal identity & emotion across cuts.
   - Leave extra breathing room in Blender shot timing for spoken lines so dialogue doesn't feel rushed.

---

## Stage 2 — Look-Dev & Reference Sheets (`Seedream 5.5`)

1. **Cinematography Specs First (ShotDeck / Visual Refs):**
   - Lock exact color palette, lens language, lighting ratio, and film texture before generating sheets. Bake those cinematography specs into both location plates and video prompts.
2. **Multi-Angle Character, Vehicle & Location Sheets (`refs/`):**
   - Never settle for Gen 1 — iterate 2–3 rounds with visual feedback until costume silhouette, props, and lighting are locked.
   - Generate multi-angle grids for key props/vehicles (front, 3/4, rear, side) as well as character sheets and hero location plates.
   - `tools/gen_plates.py --provider seedream` (single `--prompt ... --out`, or batch `--shots ... --out-dir`).
3. **Seedance Provenance Rule (CRITICAL):**
   - Generate `refs/` and `plates/` with pure text-to-image (`refs: []`) and rich canonical descriptors (no real celebrity names, no external celebrity face refs) to avoid moderation false positives.
4. **Beat-Snapped Shot Lists (Music Videos):**
   - Typical singing shot length: `3.4s – 4.6s`. Always **cut right on vocal onset** (never leave `0.4s+` of leading silence, which causes `-400ms` to `-650ms` early lip-sync drift).
   - A window may overhang whole seconds by up to `0.15s` before `gen_clips.py` requests (and bills) one more second: a `4.1s` shot costs `4s`, a `4.2s` shot costs `5s`.

---

## Stage 3 — Directing in Blender (`$0.00` Local on RTX 4070 Ti)

### Rule #1 — Less Realism in Blender = Better Realism in AI Video
- **Default for directed scenes (`--style striped_capsule`):** Do **NOT** sculpt or over-animate realistic limbs in Blender — video models copy stiff/robotic limb motion literally.
- Use `tools/blender_previs.py --style striped_capsule`:
  - **High-contrast diagonal-striped capsules** (`yellow`, `cyan`, `purple`, `green`, `blue`, `orange`) encode 3D body yaw/roll and map 1-to-1 to `@ImageN` character sheets via an auto-generated **Colour Key**.
  - **Two white eye dots** on each capsule head anchor exact gaze/facing direction.
  - **Keep limbs minimal (`"limbs": "none"` or `"arms_only"`):** Only add rod limbs when a specific gesture or prop hand-off matters; avoid robotic walk cycles on legs and let Seedance make *"the real people move like people."*
  - **Color-coded primitive props** (e.g. red aviator boxes, grey duct-tape strip, black revolver block, red block car) on a **plain flat-grey set** (`"preset": "neutral_blockout"`).
- **Bake Real Camera Optics Into the Blockout:**
  - Lock explicit focal lengths (`lens_mm`: e.g. `24mm`, `35mm`, `50mm`, `85mm`) per shot.
  - Keep **Depth of Field (`dof`)** and **Motion Blur (`motion_blur`)** enabled in Cycles (`--samples 6` renders clean noise-free frames in `~0.12s/f` on RTX 4070 Ti). Infinite-DOF sharp CG makes AI video look flat and gamey; baked optical blur transfers directly into cinematic lens feel.
- **Multi-Shot Cut Blocks (`10s – 17s`, Hard Cap `30s`):**
  - Define `"shots": [...]` in the scene JSON. `blender_previs.py` assigns a dedicated camera per shot via Blender Timeline Markers so cuts are razor-clean with zero motion-blur smearing across edits.
  - Never exceed `30s` (Seedance 2.5 hard cap on clip + video ref length). Prefer **`10s – 17s` multi-cut chunks** so the video model tracks fewer cuts/variables.
  - **Author blockouts in whole seconds.** Seedance only generates whole seconds. A `12.4s` blockout is requested as `13s` (rounded up so the cuts stay aligned to the blockout) and you pay for a tail the edit trims off; `blender_previs.py` warns when `duration_s` is fractional.
- **Session Hygiene for Long Projects:**
  - Split `60s+` films into separate `10–17s` sections and iterate each section in a fresh agent/subagent context — long single-thread chats degrade spatial Blender edits.
- **Auto-Generated Director Prompt:**
  - `blender_previs.py` automatically outputs `seedance_prompt.txt` containing the proven **Translation Directive + Colour Key** + `blockout_manifest.json`.

### What a scene JSON can express
World units are metres, Z up; an actor at `yaw_deg: 0` faces `-Y`. The demo scenes in `shared/previs_demos/` show the overall shape.

| Where | Key | Meaning |
|---|---|---|
| actor waypoint | `pos`, `yaw_deg`, `pose` | Where the actor stands, which way the body faces, and the pose. Built-in poses: `relaxed`, `arms_crossed`, `point_right`, `plead_open`, `hands_up`, `seated` (hands in lap), `seated_table` (forearms on a table) |
| | `lean_deg` | Upper body leans forward (+) or back (-) from the hips |
| | `head_yaw_deg`, `head_pitch_deg` | Head turns left (+) / right (-) and nods down (+) / up (-) without turning the body: eyelines |
| | `pitch_deg` | Whole body tips forward (+, face down) or backward (-, on its back); raise `pos` Z to lay it on a table |
| scene | `poses` | Your own poses: `{"name": {"base": "seated", "joints": {"19": [x, y, z], ...}}}`. Joint positions are in the actor's frame (+X its left, -Y forward, Z above the floor); 18/19 elbows, 20/21 wrists, 22/23 hands |
| actor | `limbs` | `none`, `arms_only`, `arms_legs`. Seated or lying actors need `arms_legs`, otherwise the body capsule stretches from the feet |
| | `head_prop`, `hand_prop` | A block on the face (`sunglasses`, or a generic band) or in a hand. `"visible": [[t0, t1], ...]` shows it for part of the scene (glasses coming off, an object handed over) |
| set prop | `type` | `box`, `cylinder`, `boulder`, `car`, `screen` (an upright panel for `image`) |
| | `waypoints` | Animate `pos`, `yaw_deg` or `rot_deg: [x, y, z]`, and `scale` |
| | `pivot` | Hinge point: the waypoints then turn the prop about that point (a door, a book cover, a lid) |
| | `visible` | `[[t0, t1], ...]` seconds the prop exists |
| | `image`, `emit` | A still picture on the prop (a monitor showing another camera's view), and how brightly a prop glows. A glowing ceiling slab lights an enclosed room |
| shot | `mode` | `static`, `dolly_push`, `handheld`, `crane_arc`; `target_actor` + `target_joint` keeps a joint framed |

**What a blockout cannot express** (say it in the shot's `action` text instead, which goes into the prompt): fingers and faces, cloth, anything that changes shape, walk cycles (actors glide), and contact (hands do not grip, bodies pass through each other). Capsule heads are large, so frame close-ups from about `1.2m` with `45–70mm`; a tighter lens shows only stripes. Each section is its own scene: where everyone stands at the end of one must be typed in as the start of the next.

### Dance / Mocap Mode (`--style mannequin` + AIST++ SMPL)
- For choreographed dance music-video cuts, slice **one unbroken** `30s–45s` AIST++ `sFM` routine at non-overlapping wall-clock offsets (half-time `~65 BPM` popping/hip-hop looks heaviest on `125–135 BPM` electronic tracks).
- `tools/render_mocap_dance.py` and `tools/render_smpl_flyovers.py` render mannequin clips into `mocap_clips/`; name the chosen clip in the shot's `video_ref`.
- Run `tools/previs_audit.py` + an independent `vfx-previs-critic-v2` subagent to check geometric framing and strict `@Video1` silhouette hygiene (zero decorative capes/particles occluding silhouettes).

---

## Stage 4 — Draft Cheap (`480p`), Select, Finalize (`720p` / `1080p`)

### Track A — the whole shot list in one command
```bash
# What would be sent, and what it would cost ($0)
.venv/bin/python tools/gen_clips.py --project projects/<slug> --dry-run

# Cheap 480p Flash drafts of a few shots (into clips_480p/)
.venv/bin/python tools/gen_clips.py --project projects/<slug> --draft --only p_s03 p_s05 --max-spend 2

# The full-quality pass into clips_dir (finished clips are skipped, in-flight jobs resume)
.venv/bin/python tools/gen_clips.py --project projects/<slug> --max-spend 60
```
`gen_clips.py` reads each shot's `video_prompt`, `audio_mode` and optional `video_ref`, builds the audio the model hears, and writes `<clips_dir>/<shot>_raw.mp4`. The audio-slice rules below are what it applies:
- **Singing shots (`audio_mode: vocals`):** word-gated `vocals.wav` slice (`@Audio1`): everything between words is muted so mouths do not flap on instrumental bleed. Write a verbatim lip-sync prompt. For a quiet or spoken line that word timestamps miss, set `vocal_gate` on the shot.
- **Sustained notes spanning a cut:** set the shot's `duration` so the vocal runs `1.0s+` past the edit cut and lips stay open cleanly through the cut.
- **Non-singing shots:** the instrumental stem (`drums` or `no_vocals`), so people move on the beat without phantom mouth movement.
- **Silent / atmospheric rooms:** list the shot in `silent_clips`: no audio is sent and `generate_audio` is off.
- **Expression control:** Avoid `"belts"` / `"fierce"` for cool personas; specify exact relaxed facial state.
- A clean vocal slice is sometimes rejected as copyrighted audio; `gen_clips.py` retries up to twice with a fresh seed.

### Track B — one section at a time
```bash
.venv/bin/python tools/gen_seedance.py \
  --draft --takes 2 --max-spend 3 \
  --video projects/<slug>/blockouts/sec01/previs_720p.mp4 \
  --match-video-duration \
  --prompt-file projects/<slug>/blockouts/sec01/seedance_prompt.txt \
  --ref projects/<slug>/refs/char_boss.png \
  --ref projects/<slug>/refs/char_courier.png \
  --ref projects/<slug>/refs/loc_desert.png \
  --audio projects/<slug>/voice_refs/boss_pangram.mp3 --audio-full \
  --out projects/<slug>/clips_480p/sec01.mp4
```
- Always pass `--match-video-duration` so the clip covers the whole Blender blockout.
- Generating **2 cheap `480p` drafts (`--takes 2`)** lets you cherry-pick the best acting OR splice the best first half of Take 1 with the best second half of Take 2.
- Only re-render winning prompts/blockouts at `720p` (`bytedance/seedance-2.5` Flagship) or `1080p`.

### Select the take that goes into the edit
The assembler reads exactly one file per shot: `<clips_dir>/<shot>_raw.mp4`. `select_take.py` creates it from your choice and records the choice in `config/selects.json`:
```bash
# One take as it is
.venv/bin/python tools/select_take.py --project projects/<slug> --shot sec01 --take clips_480p/sec01_t2.mp4 --note "better eye line"

# First 6.2s of take 1, then take 2 from 6.2s to its end (cut on a camera cut or a still moment)
.venv/bin/python tools/select_take.py --project projects/<slug> --shot sec01 \
    --splice clips_480p/sec01_t1.mp4:0:6.2 clips_480p/sec01_t2.mp4:6.2:

.venv/bin/python tools/select_take.py --project projects/<slug> --list
```

### Cost Watchlist — `MAGI-2` (Sand.ai)
Open-weights 480B video+audio model (`~6×` cheaper than Seedance 2.5 at `1080p`, supports up to `30s` and coarse Blender blockouts). Track API availability on OpenRouter/fal for future high-volume renders.

---

## Stage 5 — Gate, Post-VFX (`HyperFrames`), Assembly & Mastering (`$0.00`)

1. **The gate** (exits `1` on any FAIL; report in `renders/check_report.json`):
   ```bash
   .venv/bin/python tools/assemble_project.py --project projects/<slug> --check
   ```
   | Check | FAIL when | WARN when |
   |---|---|---|
   | Coverage | a shot has no clip, or its job is still in flight | |
   | Timeline | shots leave a gap or overlap | |
   | Clip length | the clip is more than `0.2s` shorter than its window (the last frame would freeze) | |
   | Lip-sync lag (singing shots) | a trusted lag leaves more than `120ms` after the fix | the lag is over `120ms` but the correlation is too weak to trust |
   | Sung words (singing shots, faster-whisper `medium`) | under `25%` of the lyric words are heard | under `50%` are heard |

   **How lag is fixed.** The clip's audio is correlated against the master vocal stem in `10ms` steps. A **late** clip is trimmed at its head (up to `550ms`). An **early** clip holds its first frame (up to `300ms`); the cut stays on the beat. A lag is trusted only when the best correlation is at least `0.58` and clearly better than no shift.
   **When the gate is wrong or you accept a shot,** record the decision instead of bypassing the gate: `"sync_shift_ms": {"p_s36": 190}` in `project.json` (positive trims the head, negative holds the first frame, `0` accepts the clip as it is). `--strict` turns WARN into FAIL; `--no-words` skips the Whisper check; thresholds can be changed per project in a `sync` block.
2. **Optional Motion Graphics / Tracked Screens (`HyperFrames` in `studio/`):**
   - For HUDs, animated typography/lyrics, or tracked UI overlays (e.g. an iPhone screen tracked onto AI footage), link the project media with `tools/sync_to_hyperframes.py --project projects/<slug>`, author the overlay in `studio/` (HTML/CSS/GSAP), verify with `npm run check` + `npx hyperframes snapshot`, and render via HyperFrames before final mastering.
3. **Assembly & `1080p` Mastering:**
   - `tools/assemble_project.py --project projects/<slug> --upscale-1080p` runs the gate, then enforces exact frame-locked cuts and writes the native master (`CRF 15`) + upscaled `1080p` (`Lanczos + mild unsharp + subtle 35mm temporal grain`, `CRF 16`). It refuses to render while the gate fails (`--force` overrides).
   - Track A lays the clips over the master track. Track B plays the shots back to back with each clip's own sound; a shot lasts its `duration`, else the length of the blockout it was generated from, else the clip's length.
4. **Visual QC:** scan for single-frame brightness flashes (a known Seedance artifact) with `tools/flashscan.py --frames-dir <frames>` on extracted frames, and review a contact sheet before release.
5. **Thumbnails & Release Pack:**
   - Compose `1280×720` high-contrast JPG thumbnails (`< 300 KB`) directly from `2K` source plates with zero text overlapping faces.

---

## Project Reference

### `project.json`
| Key | Track | Meaning |
|---|---|---|
| `name`, `output_name` | both | Display name; basename of rendered files |
| `shots_meta` | both | Path of the shot list |
| `clips_dir`, `renders_dir` | both | Where the edit clips are read and masters written |
| `fps`, `width`, `height` | both | Master format |
| `audio` | A | Master track. **Its presence makes the project a music video** |
| `vocals_stem` | A | Vocal stem; the other stems sit next to it (`drums.wav`, `no_vocals.wav`, ...) |
| `beatmap` | A | Beats, corrected lyric `lines`, word timestamps |
| `cut_overrides` | A | `{"shot": [t0, t1]}` replaces a shot's `time` |
| `silent_clips` | A | Shots generated and audited without audio |
| `sync_shift_ms` | A | Per-shot lip-sync decision that overrides the measurement |
| `sync` | A | Gate thresholds (defaults in `tools/assemble_project.py`) |
| `subtitles` | A | `false`, or `{"prefix": "> ", "color": [r,g,b], "size": 28}` to burn in the lyric lines |
| `beat_fx` | A | Beat-reactive zoom / shake / bloom: `{"default": {...}, "groups": [{"shots": [...], "zoom": 0.013, "shake": 1.6, "bloom": 0.11, "subtitle_color": [r,g,b]}]}`. The first group listing a shot wins |
| `flash_frames` | A | `{"shot": [r,g,b]}` tints the first three frames of a shot |
| `outro` | A | `null`, or `{"type": "crt_snapoff", "start_s": 176.65}` |

### Shot list entry
| Field | Track | Meaning |
|---|---|---|
| `plate` | A | Shot id and start frame: `plates/<plate>.png` (`@Image1`). The edit clip is `<plate>_raw.mp4` |
| `id` | B | Shot id. The edit clip is `<id>_raw.mp4` |
| `time` | A | `"m:ss.s-m:ss.s"` window in the song; windows must tile the song |
| `audio_mode` | A | Stem the model hears: `vocals`, `drums`, `no_vocals`, `bass`, `other` |
| `prompt` | A | Plate (Seedream) prompt |
| `video_prompt` | A | Seedance prompt against `@Image1` / `@Audio1` / `@Video1` |
| `video_ref` | A | Motion reference relative to the project (`@Video1`) |
| `duration` | both | A: whole seconds to request instead of the rounded window. B: seconds the shot plays |
| `vocal_gate` | A | `{"start_s", "end_s", "gain_db"}` hand-set vocal window |
| `in` | B | Seconds to skip at the head of the clip |

### Files next to a clip
| File | Written by | Meaning |
|---|---|---|
| `<clip>.job.json` | generator, on submit | A paid job is in flight; re-run to resume |
| `<clip>.gen.json` | generator / `select_take.py` | The recipe: prompt, seed, inputs, cost; or the takes a splice was made from |
| `<clip>.sync.json` | generator | Spectrogram sync timeline of a singing clip |
