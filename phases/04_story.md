# Phase 4 — The Story

Decide what the video is: who is in it, where, and what happens across the song. The loop, the trace and
the approval commands are in [WORKFLOW.md](../WORKFLOW.md#from-idea-to-video-the-seven-phases); this file
holds what is specific to the phase.

- **Reads:** `creative/idea.json`, `creative/lyrics.json`, `creative/song.json` (all approved),
  `config/beatmap_clean.json`, `creative/pool.json`
- **Writes:** `creative/story.json`
- **Owner approves:** yes. The pitch is the owner's choice; the developed story is approved before the
  screenplay is written on it.

## The principle: a charge, not a plot

Nobody watches a music video to follow carefully what changes. The viewer wants a full charge straight to
the eyes: strong pictures, one after another, never three minutes of the same thing. So the "story" of a
video is a ride:
- **Variety per second.** The picture changes often. A list in the lyrics can be a shot per item.
- **A world per section.** Each verse and each chorus has its own place, look and kind of image.
- **Every chorus bigger** than the one before: more of her, more people, more scale, more motion.
- **Stillness is a twist.** Where the music drops out, the picture stops too. Used rarely, it hits hardest.
- **The through-line is an easter egg.** What connects the worlds is there for a second viewing and is
  never explained. The video does not act out the song's meaning.

What keeps it makeable is not a small story but a fixed lead: one character who holds her look through
every world, and performance shots that keep her face visible while she speaks or sings.

## 1. Research

Add to the pool only what the story needs and the pool lacks:
- **The lead's canon** if she is an existing character: look, manner, terms of use.
- **How videos of this kind look** (the owner's references first): settings, how the lead is used, on-screen
  text, how they escalate. Described from written sources; the agent does not watch.
- **The song's shape from the beatmap:** where sections start, where the drums drop out, where it stops.
  These are the places a story can turn.

## 2. Pitch first

Write four to six pitches that differ in kind (another visual universe, another way of filling the verses,
another kind of chorus spectacle), each three lines:
- **The universe:** what every picture has in common, in one sentence.
- **The hits:** what the verses, the choruses and the drop look like.
- **The picture you would remember.**

The owner picks one or two. Do not develop anything before that.

## 3. Develop the chosen pitch

`creative/story.json`:

```json
{
  "title": "…", "logline": "…",
  "world": "where and when, in two sentences",
  "look": "the visual tone: light, colour, texture, what is always in frame",
  "characters": [{"id": "C1", "name": "…", "role": "…", "look": "…", "draws": ["P220"]}],
  "locations": [{"id": "L1", "name": "…", "look": "…", "draws": ["P230"]}],
  "scenes": [
    {"id": "S1", "sections": ["c1"], "beat": "B1", "location": "L1", "characters": ["C1"],
     "what": "what we see happen", "turn": "what is different when the scene ends",
     "motifs": ["M2"], "draws": ["P192"]}
  ],
  "open": "what the video leaves unanswered",
  "avoids": "…"
}
```

A scene sits on one or more sections of the song and on one beat of the idea. It says what is seen and what
changes; it holds no shots, cameras or timings (those are the screenplay's). `creative.py check story`
fails on a scene that names a section, beat, location or character that does not exist, and reports song
sections with no scene and motifs never shown.

## Rubric

| Item | The question |
|---|---|
| Charge | Does every few seconds bring a picture strong enough to stop a thumb? |
| Variety | Does each section have its own world, and does nothing run long enough to go flat? |
| Escalation | Is each chorus bigger than the last, with the drop as the one still point? |
| Images | Is there one picture per scene worth a thumbnail? |
| The lead | Is she recognisable, in character, and doing something in every scene? |
| Makeable | One fixed lead, nothing the video model is known to fail at, simple performance shots |
| Easter eggs | Is there a through-line to find on a second viewing, never explained? |
| Fit | Does it carry the idea's mood and the owner's fixed points? |

```bash
.venv/bin/python tools/creative.py --project projects/<slug> check story --candidate creative/rounds/story/r1/a
.venv/bin/python tools/creative.py --project projects/<slug> approve story --candidate creative/rounds/story/r1/a --note "a, owner's words"
```
