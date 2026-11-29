# Phase 5 — The Screenplay

Turn the approved story into a list of shots placed on the song's beats. The loop, the trace and the approval
commands are in [WORKFLOW.md](../WORKFLOW.md#from-idea-to-video-the-seven-phases); this file holds what is
specific to the phase.

- **Reads:** `creative/story.json` (approved), `creative/lyrics.json`, `config/beatmap_clean.json`
- **Writes:** `creative/screenplay.json`, and `config/bars.json` (the song bar by bar)
- **Owner approves:** yes, after the test shots.

## 1. Map the song by bars first

Before a shot is written, print the song one bar per row: when the bar starts, whether the drums, the lead
voice and the backing voice are playing, and the words that start in it. Everything the screenplay needs is
in that table: where sections really begin, where the drums drop out, where a line is sung with nothing
under it, where the music returns after the last word. Do not place shots from the lyric sheet.

## 2. What a shot says

```json
{
  "grid": {"bpm": 132.0, "first_beat_s": 0.439, "total_beats": 352},
  "how": "how each kind of shot is made in this video",
  "shots": [
    {"id": "x19", "start": 104, "beats": 8, "scene": "S4", "kind": "action", "audio": "drums",
     "sees": "what is in the picture and what happens", "line": "", "overlay": "", "risk": "high"}
  ],
  "tests": [{"shot": "x19", "question": "what this draft has to answer"}]
}
```

- **`start`, `beats`:** whole beats from the first bar. Shots tile the song: each starts where the last ends.
  Times in seconds are derived, never typed.
- **`kind`:** how the shot is made.
  - `performance`: a generated clip in which the lead speaks or sings a `line`.
  - `action`: a generated clip with no lip-sync (a walk, a dance, a thing happening).
  - `still`: one generated picture, moved and dressed in the motion-graphics tool. Use it for anything
    shorter than the video model's shortest clip.
  - `graphic`: built entirely in the motion-graphics tool.
- **`audio`:** what the model hears for this shot: `vocals`, `drums`, `no_vocals` or `none`.
- **`sees`:** what the viewer sees, in a sentence or two. **`overlay`:** what the motion-graphics layer adds.
- **`risk`:** `low`, `medium` or `high`, for the chance the tools get it wrong.

It holds **no prompts**. A prompt is written in the storyboard, from the plate, and stays short: what is
seen, the audio's job in one sentence, the line in quotes, one word of tone. No timestamps, no beat counts,
no description of mouth movement.

## 3. Rules of the cut

- **A charge, not a plot** (phase 4): change the picture often, a world per section, each chorus bigger.
- **Cut on the grid.** A shot starts on a beat; a section starts on a bar.
- **Let the model's limits shape the kinds.** The video model's shortest clip is four seconds and it bills
  whole seconds. A one-second picture is a `still`, not a clip cut down.
- **Keep lip-sync simple.** One speaker, face visible, calm camera. Where she must move a lot while the
  voice plays, show her from behind or wide and carry the words in the overlay.
- **Stillness where the drums stop.** The bar table says where.

## 4. Test before approval

Name the two or three shots everything else depends on, with the question each must answer, and try them as
drafts before the owner approves the screenplay. Give the model the simplest instruction first (the audio
and a short prompt); add a motion reference or a fix in the edit only if the draft fails. A test that fails
changes the screenplay, not just the shot.

```bash
.venv/bin/python tools/creative.py --project projects/<slug> check screenplay --candidate creative/rounds/screenplay/r1/a
.venv/bin/python tools/creative.py --project projects/<slug> approve screenplay --candidate creative/rounds/screenplay/r1/a --note "owner's words"
```

`check` fails on a gap or overlap between shots, on a song that is not covered to its last beat, on a shot
whose scene does not exist, and on a performance with no line. It reports the seconds of video to generate.

## Rubric

| Item | The question |
|---|---|
| Charge | Is there a new strong picture every few seconds, and none that outstays its welcome? |
| On the music | Do cuts, drops and returns sit where the bar table says the music does them? |
| Escalation | Is each chorus visibly bigger than the last? |
| Makeable | Is every shot one of the four kinds, within the model's limits, with lip-sync kept simple? |
| Cost | Are the seconds to generate stated, and is a still used wherever a clip is not needed? |
| Tests | Do the named tests cover what the video cannot work without? |
| Fit | Does it keep the story's layers and the owner's fixed points? |
