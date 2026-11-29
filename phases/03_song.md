# Phase 3 — The Song

Find the sound for the approved lyrics and settle on one recording with the owner. The loop, the trace and
the approval commands are in [WORKFLOW.md](../WORKFLOW.md#from-idea-to-video-the-seven-phases); this file
holds what is specific to the phase.

- **Reads:** `creative/lyrics.json` (approved), `creative/idea.json`, `creative/pool.json`
- **Writes:** `creative/song.json`, takes in `audio/takes/`, the chosen recording as `audio/master.mp3`
- **Owner approves:** yes, by ear. What is heard may reopen phase 2.

This phase differs from the two before it: no critic can hear. The loop is the owner listening. What the
agent can do is make the range worth listening to, measure what can be measured, and keep the record.

## 1. Research: references and the model

Two threads, added to the pool like any other research:
- **Reference tracks.** For each: tempo, key, the sounds, the vocal casting and treatment, the section
  order, and the one move that makes it recognisable. References are for describing a sound. No prompt
  names an artist or a song.
- **The model.** What the music model can be told and what it ignores: tags, voices, tempo, length, limits,
  price. Read its current documentation; do not rely on memory of an earlier version.

## 2. Build a range of prompts

A prompt is a style paragraph, then the lyrics under section tags. Write four to six that differ along axes
named in advance, one axis per prompt, so that the owner's reaction says something:

| Axis | Examples |
|---|---|
| Tempo and hardness | the genre's centre, its fast edge |
| Vocal casting | who raps, who sings, how the crowd sounds |
| Finish | glossy and hollow, or rough |
| The song's own device | how its central move is asked for (a key change, a drop, a speed-up) |

Each prompt goes into `creative/song.json` with what it varies and the pool entries its style is built from:

```json
{
  "prompts": [{"id": "A", "axis": "the genre's centre", "style": "…", "draws": ["P134", "P135"]}],
  "takes": [{"file": "audio/takes/A_take01.mp3", "prompt": "A", "measured": {}, "owner": ""}],
  "chosen": {"file": "", "why": ""},
  "master": "audio/master.mp3"
}
```
The prompt files themselves are `audio/prompts/<id>.txt`. What the model cannot do is done outside it and
said so here (a speed-up, for instance, is made the way the genre makes it: by resampling the finished
recording).

## 3. Previews, then full takes

Money rules apply (WORKFLOW.md). Start with the cheapest thing that answers the question:
1. One 30-second preview per prompt (`tools/gen_music.py --preview`). The owner hears the range and cuts it.
2. Two full takes of each surviving prompt (`--takes 2`).
3. Screen every take before the owner listens:
   ```bash
   .venv/bin/python tools/screen_takes.py --lyrics projects/<slug>/creative/lyrics.json projects/<slug>/audio/takes/*.mp3
   ```
   It reports length, tempo and how much of the lyric is sung, section by section. A take that drops a
   section or invents its own words is marked, not hidden. It hears words, not music.
4. The owner listens (`tools/phone_preview.py` serves takes to a phone) and says what to keep, what to
   change, or which to choose. Their words go into the take's `owner` field.

Repeat from step 2 with prompts revised from what the owner said. Stop when the owner chooses.

## 4. From the chosen take to the master

- Any post-production the song's device needs, with the recipe recorded.
- Save the result as `audio/master.mp3`, set `chosen` and `master` in `song.json`.
- If the recording departs from the written lyrics in a way the owner likes, change `lyrics.json` to match
  and have phase 2 approved again; if in a way they do not, that is a reason to take again.
- Then Stage 1: `tools/analyze_audio.py --project projects/<slug>`, and correct the beatmap's lines to the
  real lyrics. The beatmap is the timeline the screenplay is written against.

```bash
.venv/bin/python tools/creative.py --project projects/<slug> approve song --note "take B2, owner's words"
```
