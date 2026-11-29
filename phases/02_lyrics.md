# Phase 2 — The Lyrics

Carry the approved idea into verses: its progression, its conflict and its message, in lines that each
come from the pool. The loop, the critic's rules and the approval commands are in
[WORKFLOW.md](../WORKFLOW.md#from-idea-to-video-the-seven-phases); this file holds what is specific to the phase.

- **Reads:** `creative/idea.json`, `creative/pool.json` (the idea must be approved)
- **Writes:** `creative/lyrics.json` (candidates in `creative/rounds/lyrics/r<N>/<a|b|c>/lyrics.json`)
- **Owner approves:** yes. Hearing the song in phase 3 reopens this phase.

## 1. Plan the form

Before any line: who sings and to whom, which section carries which beat, where the reveal is held back
until, the syllable count and rhyme scheme each section aims for. Write it in `voice` and `form`. The chorus
carries the message without saying it.

## 2. Mine lines

For each beat, write far more lines than the section needs (15 to 20), each built on a named pool entry or
motif. Keep the ones that land hardest. A line that could sit in any other song is not kept, however well it
scans.

## 3. Assemble three drafts

Three drafts that differ in voice or structure, not in polish.

```json
{
  "title": "…",
  "voice": "Who sings, to whom, from where.",
  "form": "Sections against beats; syllables and scheme each section aims for.",
  "sections": [
    {"id": "v1", "kind": "verse", "beat": "B1", "lines": [
      {"text": "…", "draws": ["P010", "M1"]}
    ]},
    {"id": "c1", "kind": "chorus", "beat": "B2", "lines": [{"text": "…", "draws": ["M2"]}]},
    {"id": "c2", "kind": "chorus", "repeat": "c1"}
  ]
}
```
- Every line names what it draws on: pool entries (`P…`), motifs (`M…`) or its beat (`B…`).
- No line, phrase or title is taken from a reference work. The pool is studied, not quoted.

## 4. Measure, then fix

```bash
.venv/bin/python tools/creative.py --project projects/<slug> check lyrics --candidate creative/rounds/lyrics/r1/a
```
The check fails on a line that draws on nothing and warns about a beat with no section or a motif never
used. It writes `lyrics.md` with each line's syllables, stress pattern (`/` stressed, `x` weak) and end rhyme,
and flags lines far off their section's length, lines with no rhyme partner, a word rhymed with itself, and
words it had to guess. Fix what is a mistake; leave what is a choice and say so in the round notes. The
measurements are English only and say nothing final about rhythm: that is settled by ear in phase 3.

## 5. Rubric for the critic

| Item | 5 means |
|---|---|
| Source | Every line is built on its pool entry, and the entry is visible in the line; nothing is filler |
| Punch | Each couplet lands; the weakest line of every section is named and it is still good |
| Progression | The sections follow the beats; what the listener knows changes; the reveal is not spent early |
| Cohesion | One voice throughout; motifs return changed, not repeated |
| Rhyme | The scheme holds; rhymes are unforced and unworn; multi-syllable rhymes where the style wants them |
| Rhythm | Paired lines match in length and stress; a line can be sung in one breath |
| Hook | The chorus stays in the head and carries the message without stating it |
| Own words | Nothing echoes a line of a reference; no stock phrase survives |
| Fit | It keeps every fixed point of the brief and suits the form of the genre: line length, chorus habit, who answers whom |

The critic reads the measurements in `lyrics.md` next to the lines. For Rhyme and Rhythm it cites the table;
for Punch it quotes the line.

## 6. What the owner receives

The two leading drafts as `lyrics.md`, a paragraph on how they differ, and any line the writer kept against
the critic, with the reason. After the owner's choice and edits:

```bash
.venv/bin/python tools/creative.py --project projects/<slug> approve lyrics --candidate creative/rounds/lyrics/r3/a --note "a, second verse from c"
```
