# Phase 6 — The Storyboard

Decide how the video looks, see the whole of it move in time to the song before paying for a second of
generated video, then make the pictures every clip starts from. The loop, the trace and the approval commands
are in [WORKFLOW.md](../WORKFLOW.md#from-idea-to-video-the-seven-phases); this file holds what is specific to
the phase.

- **Reads:** `creative/story.json`, `creative/screenplay.json` (approved), `config/beatmap_clean.json`,
  the lead's folder in `shared/characters/`
- **Writes:** the look book (`renders/lookbook*/`), the animatic (`renders/animatic_*.mp4` and its
  composition in `studio/`), `config/shots.json` with a plate and a prompt per generated shot, `plates/`
- **Owner approves:** three times: the lead, the look book, the animatic. Plates are approved with the animatic
  they were composed to.

## 1. Cast the lead before anything else

A lead who appears in more than one project lives in `shared/characters/<id>/` (see its README) and is
decided on her own gallery page, one choice at a time: face, eyes, hair, markers, wardrobe, moves. Nothing in
the storyboard is drawn with her until her `character.json` says `locked`.

- Start from a face the owner already likes; change one thing per round.
- Show every option as a picture on a phone page (`tools/character_gallery.py`, `tools/phone_page.py`).
- Write each choice into `locked` as the exact words that will go into every prompt. Start frames for the
  video model are made from text alone, so the words are what keeps her the same.
- Rejected options leave the gallery and go into `never`.

## 2. The look book

One phone page per project: the looks the lead wears and where, every place with a note on when it is on
screen and what happens there, and the song in order.

- **Sets and dresses before plates.** Show wardrobe on a plain background and each place on its own before
  drawing her in it.
- **A bare picture is not enough.** Each one carries its context: when, what happens, why this look here.
- **The world keeps its own style.** Do not restyle places to match the lead unless the owner asks; a lead who
  is meant to stand out needs something ordinary to stand out from.
- **Draft pictures are cheap; use a tool that costs nothing per picture** (`tools/codex_images.py`) and keep
  paid, text-only plate generation for the frames that will really start a clip.
- When the look book changes what the story or the screenplay says (a place dropped, a walk reinvented), write
  the change back into them and approve them again before going on.

## 3. The animatic

The whole song with a picture for every shot, cut on the screenplay's beats, with the motion-graphics layer in
place. It is built in the motion-graphics studio (`studio/`, HyperFrames) from `creative/screenplay.json`, so
that the same composition later carries the real overlays over the real clips.

- Every shot is on screen for exactly its beats. Stills and graphics are shown as they will be; a generated
  clip is a held draft frame with its shot id, its kind, and the line spoken in it.
- Overlays that carry meaning (lyrics, counters, pop-ups, the lead's effects) are roughed in, on the beat.
- It is watched with the song. What reads as slow, crowded or confusing is fixed in the screenplay, not
  patched in the animatic.

## 4. Plates

Only after the animatic is approved. One start frame per generated shot, composed to match the animatic's
framing, made from text alone by the plate model (Stage 2's provenance rule), with the lead's locked
description pasted in unchanged. Several candidates per plate; the closest to her gallery wins.

Then `config/shots.json` gets, per shot, the plate, the audio the model hears, and a short prompt: what is
seen, the audio's job in one sentence, the line in quotes, one word of tone. No timestamps, no beat counts.

## 5. Tests

The screenplay's named tests are run here, as soon as their plates exist, cheapest first. A failed test
changes the screenplay.

## Rubric

| Item | The question |
|---|---|
| The lead | Is she the locked character in every picture, and does she read at thumbnail size? |
| Contrast | Does she stand out from each place as the story says she should? |
| Charge | Watching the animatic with the song, is there a new strong picture every few seconds? |
| On the music | Do cuts, drops and steps land where the song puts them? |
| Readable | Can each overlay be read in the time it is on screen? |
| Makeable | Does every generated shot have a plate the video model accepts and a prompt under about forty words? |
| Cost | Is the number of seconds to generate stated and unchanged from the screenplay, or explained? |
