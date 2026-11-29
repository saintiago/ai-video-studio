# Phase 4 — The Story

Decide what the video is: who is in it, where, and what happens across the song. The loop, the trace and
the approval commands are in [WORKFLOW.md](../WORKFLOW.md#from-idea-to-video-the-seven-phases); this file
holds what is specific to the phase.

- **Reads:** `creative/idea.json`, `creative/lyrics.json`, `creative/song.json` (all approved),
  `config/beatmap_clean.json`, `creative/pool.json`
- **Writes:** `creative/story.json`
- **Owner approves:** yes. The pitch is the owner's choice; the developed story is approved before the
  screenplay is written on it.

## The principle: the song already tells its story

The video does not illustrate the lyrics line by line, and it does not explain the song. It runs beside the
song: one situation, one place to start, and a change the viewer can follow with the sound off. Where the
words name a thing, the picture may show it, show its consequence, or show something else that rhymes with
it. A viewer who gets the references is rewarded; nobody is lectured.

The story must be something the tools can make. So it stays small:
- **Few characters.** One lead who holds her look in every shot; others only if the story needs them.
- **Few locations,** each with a look that can be stated in two sentences and reused.
- **What happens is seen,** not said: an action, a change in the room, a thing that appears or is gone.
- **Simple while she speaks or sings.** Performance shots keep the face visible and the camera calm.

## 1. Research

Add to the pool only what the story needs and the pool lacks:
- **The lead's canon** if she is an existing character: look, manner, terms of use.
- **How videos of this kind look** (the owner's references first): settings, how the lead is used, on-screen
  text, how they escalate. Described from written sources; the agent does not watch.
- **The song's shape from the beatmap:** where sections start, where the drums drop out, where it stops.
  These are the places a story can turn.

## 2. Pitch first

Write eight to ten pitches that differ in kind (another world, another role for the lead, another way the
escalation is shown), each three lines:
- **The situation** in one sentence.
- **What we watch change** from first chorus to last.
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
| Pull | Would you watch it to the end, and show it to someone? |
| Beside the song | Does it add to the words instead of acting them out or explaining them? |
| Progression | Sound off, can you tell each scene is bigger than the last, and where it turns? |
| Images | Is there one picture per scene worth a thumbnail? |
| The lead | Is she recognisable, in character, and doing something in every scene? |
| Makeable | Few characters and locations, nothing the video model is known to fail at, simple performance shots |
| Open | Does it leave something for the viewer to finish? |
| Fit | Does it carry the idea's mood and the owner's fixed points? |

```bash
.venv/bin/python tools/creative.py --project projects/<slug> check story --candidate creative/rounds/story/r1/a
.venv/bin/python tools/creative.py --project projects/<slug> approve story --candidate creative/rounds/story/r1/a --note "a, owner's words"
```
