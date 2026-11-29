# Phase 3 — The Song

Find the sound for the approved lyrics and settle on one recording with the owner. The loop, the trace and
the approval commands are in [WORKFLOW.md](../WORKFLOW.md#from-idea-to-video-the-seven-phases); this file
holds what is specific to the phase.

- **Reads:** `creative/lyrics.json` (approved), `creative/idea.json`, `creative/pool.json`
- **Writes:** `creative/song.json`, takes in `audio/takes/`, the chosen recording as `audio/master.mp3`
- **Owner approves:** yes, by ear. What is heard may reopen phase 2.

This phase differs from the two before it: no critic can hear, and neither can the agent. The loop is the
owner listening. What the agent can do is ask the right question first, make the range worth listening to,
measure what can be measured, and keep the record.

## The principle: comfort and twist

Music plays with what the listener expects. The expected development is the comfort; a twist in it is the
excitement; too much twist throws the listener out of the flow. So every song names two things before any
prompt is written:
- **The anchor:** what never moves and lets the listener settle (the tempo, the kick, the hook's melody).
- **The twists:** the few places where expectation is beaten, each changing one thing while the anchor holds
  (a chorus that arrives a bar early, a verse at double time, a key lift, a line the voice finishes for you).

A literal change of tempo or a hard cut to a different beat moves the anchor. Use it only if the owner asks.

## 1. Ask for the sound before guessing it

Before any prompt is written, ask the owner two things and record the answers in the pool:
- **Which tracks does this sound like?** Two or three links are worth more than any brief. A genre word in
  the brief may name a scene the agent does not know: look it up, and say back what it was taken to mean.
- **Has an earlier project already sounded right?** If so, start from that project's prompt and tool.

Then research two threads:
- **The references.** For each: tempo, key, the sounds, the vocal casting and treatment, the section order,
  and the one move that makes it recognisable. Look for the style prompt its maker published; reviews and
  tags are the fallback. The agent cannot listen: do not open a player to "check" a track. References are
  for describing a sound; no prompt names an artist or a song.
- **The tool.** Which music tool the references were made with, and what it can be told: tags, voices,
  tempo, length, limits, price. Read its current documentation; do not rely on memory of an earlier version.

## 2. Choose the tool by trying it

The same style line and lyrics can be right in one tool and wrong in another. When the references were made
in a tool other than the default, give the identical prompt to both before building a range in either.

- **Lyria** (`tools/gen_music.py`) is called from here and is cheap.
- **Suno** has no public API. The owner generates in their own account, and the agent's job is to hand over
  two blocks that can be pasted as they are, every time anything changes: **Style**, and the **full lyrics**
  with section tags. Never a fragment, never a description of an edit.

## 3. Build a range of prompts

A prompt is a short style line or paragraph, then the lyrics under section tags.

- **Keep the style short** (about sixty words). Say what is wanted; a list of things to avoid, where the
  tool has a field for it, goes in that field and nowhere else.
- **With references,** start from the published style closest to them and vary one thing at a time.
- **Without references,** the first round spans unrelated genres, so that one listen says which family to
  work in. Do not spend a round on four shades of one guess.
- **Name the axis** each prompt varies, in advance, so that the owner's reaction says something.

Each prompt goes into `creative/song.json` with what it varies and the pool entries its style is built from:

```json
{
  "prompts": [{"id": "A", "axis": "the genre's centre", "style": "…", "draws": ["P134", "P135"]}],
  "takes": [{"file": "audio/takes/A_take01.mp3", "prompt": "A", "measured": {}, "owner": ""}],
  "chosen": {"file": "", "why": ""},
  "master": "audio/master.mp3"
}
```
The prompt files themselves are `audio/prompts/<id>.txt`.

## 4. Takes and the owner's ear

Money rules apply (WORKFLOW.md). With a tool called from here:
1. One 30-second preview per prompt (`tools/gen_music.py --preview`). A preview model is not the full model:
   if the previews miss, try one full take before dropping the prompt.
2. Two full takes of each surviving prompt (`--takes 2`).
3. Screen every take before the owner listens:
   ```bash
   .venv/bin/python tools/screen_takes.py --lyrics projects/<slug>/creative/lyrics.json projects/<slug>/audio/takes/*.mp3
   ```
   It reports length, tempo and how much of the lyric is sung. It hears words, not music, and it mishears
   doubled and sung lines: a low score is a question for the owner, not a finding.
4. The owner listens and says what to keep, change or choose. Their words go into the take's `owner` field.

Stop when the owner chooses. Two rounds rejected outright means the question in step 1 was not answered:
go back and ask it, do not generate a third round.

**The words will move here.** Hearing a line sung changes what the owner wants from it. Work on lines with
the owner in conversation, hand back the full blocks each time, and do not stop to run the lyrics loop on
every change. When the song is chosen, reconcile (below).

## 5. From the chosen take to the master

- Put the take in the project. For a take the owner made elsewhere: the recording and its stems go in
  `audio/<tool>/`; the recording is saved as `audio/master.mp3`.
- **Reconcile the words.** Write the lyrics as recorded into `lyrics.json` as a new lyrics round and have
  the owner's approval recorded; bring `idea.json` into line if the song moved away from it (restating the
  owner's decisions, inventing nothing); approve again in order: idea, lyrics, song.
- Set `chosen` and `master` in `song.json`.
- Stage 1: `tools/analyze_audio.py --project projects/<slug>`. If the song came with stems, rebuild the
  beats from the drum stem and the line times from the lead-vocal stem:
  ```bash
  .venv/bin/python tools/beats_from_stems.py --project projects/<slug> --drums "<drum stem>" --vocals "<lead vocal stem>"
  ```
- **Measure only what something downstream uses.** Our tools need beat times (where cuts land), line times
  (where a shot's audio slice starts and ends, which lyric a scene sits on) and where the drums drop out.
  The video model lip-syncs from the audio slice it is given; it needs no word timings, beat counts or
  description of mouth movement, and they are not written into its prompt.

```bash
.venv/bin/python tools/creative.py --project projects/<slug> approve song --note "take B2, owner's words"
```
