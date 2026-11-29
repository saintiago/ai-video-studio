# Phase 1 — The Idea

Turn the owner's brief into a researched pool of material and one song idea built from it. The loop,
the critic's rules and the approval commands are in [WORKFLOW.md](../WORKFLOW.md#from-idea-to-video-the-seven-phases);
this file holds what is specific to the phase.

- **Reads:** `creative/brief.md`, `creative/refs/`
- **Writes:** `creative/pool.json`, `creative/idea.json` (candidates in `creative/rounds/idea/r<N>/<a|b|c>/idea.json`)
- **Owner approves:** yes

## 1. Research: build the pool

Read the brief and every file in `refs/`. Enter each clue and reference of the owner's in the pool first
(`kind: "given"`, `source: "brief"`), then research these threads, each in its own subagent:

| Thread | Question |
|---|---|
| Roots | Where does this idea come from: the myth, the history, the real event, the origin of its words? |
| Tellings | Who has told it before, in songs, films, books, paintings? What did each do with it, and what did all of them leave out? |
| The owner's references | For each one: what exactly does it do, and by what means? |
| The world | The vocabulary of the setting: its objects, jargon, places, rituals, jobs, sounds |
| Lived detail | First-hand accounts: what it is like from the inside, in specific sensory terms |
| The other side | Who disagrees, what the idea costs, where it fails |

Rules for an entry:
- One finding per entry, in your own words, with the page it came from. A quotation keeps only the phrase
  that matters, 15 words at most.
- `use` says what a song could do with it. An entry nobody can say that about does not go in.
- Anything surprising needs a second source; otherwise mark it `"confidence": "single source"`.
- Prefer the specific and strange over the well known. The well-known facts are what every other song used.
- Stop a thread when three searches in a row add nothing new. A pool usually ends at 40 to 80 entries.

```json
{"entries": [
  {"id": "P001", "kind": "history", "text": "…", "source": "https://…", "use": "…", "confidence": "checked"}
]}
```
`kind`: `given`, `history`, `myth`, `fact`, `work`, `quote`, `term`, `image`, `account`, `counterview`.

## 2. Pitch first

Before any idea is developed, write ten to twelve pitches and show them to the owner. A pitch is three
lines: a title, the hook as it might be sung, and one sentence saying why someone would want to hear this
song. Make them differ wildly: funny, cruel, sincere, stupid, a different speaker, a different genre move.
A pitch that is clever and that nobody would put on twice is not kept.

The owner picks up to three, or says none of them, in which case this step is done again from a different
direction. Nothing is developed, criticised or scored before a pitch has the owner's interest: three rounds
of critique can make a dull idea tidy, not exciting. (Learned on the first run, where three well-sourced
ideas scored 24 to 26 of 35, the best of them was developed through lyrics to song previews, and the owner
then judged the idea lame from the beginning.)

## 3. Develop the chosen pitches

One candidate per chosen pitch, differing in where they stand, not in wording. Each one:

```json
{
  "title": "working title",
  "premise": "What the song is about, in two sentences.",
  "message": "One sentence someone could disagree with.",
  "conflict": {"forces": ["…", "…"], "stakes": "What is lost whichever way it goes.", "draws": ["P003"]},
  "progression": [
    {"id": "B1", "name": "…", "change": "What is different once this beat has passed.", "draws": ["P010"]}
  ],
  "motifs": [
    {"id": "M1", "image": "A concrete thing that can be sung and filmed.", "meaning": "…", "draws": ["P021"]}
  ],
  "mood": "…",
  "roots": "Where the idea comes from, told through the pool.",
  "avoids": "The obvious version of this song, and why this is not it."
}
```
- **Progression:** 3 to 8 beats. Each beat changes something; the last leaves the listener somewhere the
  first did not.
- **Motifs:** at least 3. They are the stock of images the lyrics and the video will both draw on, so each
  must be something a camera can show.
- **Message:** shown by the progression, never stated by it.

Run `tools/creative.py --project <project> check idea --candidate creative/rounds/idea/r1/a` on each before
the critic sees it.

## 4. Rubric for the critic

| Item | 5 means |
|---|---|
| Pull | From the title and the hook alone, someone wants to hear the song. This item is scored first; an idea at 3 or below here is reported as not good enough whatever else it scores |
| Roots | The idea could not have been written without this pool; its best parts come from the strangest findings |
| Conflict | Both forces have weight; neither is a straw man; the stakes hurt either way |
| Progression | Every beat changes something; no beat can be removed; the end is earned by what came before |
| Message | One arguable sentence, carried by events, not announced |
| Images | The motifs are concrete, singable and filmable, and they change meaning as the song moves |
| Freshness | It is not the first version anyone would think of, and `avoids` names that version truthfully |
| Scale | It fits one song of about three minutes without summarising |
| Fit | It keeps every fixed point of the brief and every one of the owner's own words, and suits the form of the genre asked for |

A pool entry's `use` is a note for the researcher's benefit. An idea assembled from `use` notes as given is
the first idea this pool suggests; the critic marks Roots and Freshness down for it.

## 5. What the owner receives

The two leading candidates as `idea.md`, a paragraph on how they differ, any point the writer and the critic
still disagree on, and the ten pool entries that did the most work. After the owner's choice and edits:

```bash
.venv/bin/python tools/creative.py --project projects/<slug> approve idea --candidate creative/rounds/idea/r2/b --note "b, with the ending of a"
```
