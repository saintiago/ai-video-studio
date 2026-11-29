#!/usr/bin/env python3
"""
The creative phases of a project (WORKFLOW.md, "From idea to video"): check that every part
traces back to its source, write the readable view, and record approvals.

  .venv/bin/python tools/creative.py --project projects/<slug> status
  .venv/bin/python tools/creative.py --project projects/<slug> check lyrics
  .venv/bin/python tools/creative.py --project projects/<slug> check lyrics --candidate creative/rounds/lyrics/r2/b
  .venv/bin/python tools/creative.py --project projects/<slug> approve lyrics --candidate creative/rounds/lyrics/r2/b --note "draft b"

Files live in <project>/creative/. `check` exits 1 on errors and writes <phase>.md next to the
file it read. An approval pins the file's hash: edit the file and the phase reads `changed`,
change an approved earlier phase and every later one reads `stale`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prosody  # noqa: E402

# In order. `files` are the phase's own artefacts; `needs` are the phases it is built on.
# The pool is not pinned by an approval: research keeps adding to it, and ids are never reused.
PHASES = {
    "idea": {"files": ["idea.json"], "needs": []},
    "lyrics": {"files": ["lyrics.json"], "needs": ["idea"]},
    "song": {"files": ["song.json"], "needs": ["lyrics"]},
    "story": {"files": ["story.json"], "needs": ["idea", "song"]},
    "screenplay": {"files": ["screenplay.json"], "needs": ["story"]},
}
SHOT_KINDS = {"performance", "action", "still", "graphic"}  # how a shot is made (phases/05_screenplay.md)
SHOT_AUDIO = {"vocals", "drums", "no_vocals", "none"}
CLIP_MIN_S, CLIP_MAX_S = 4, 12  # the video model bills whole seconds from 4; long clips drift
QUOTE_WORDS = 15  # longest verbatim quote kept in the pool


class Files:
    """Reads a phase file from the candidate folder when it is there, else from creative/."""

    def __init__(self, project: Path, candidate: str | None = None):
        self.creative = project / "creative"
        self.candidate = None
        if candidate:
            c = Path(candidate)
            self.candidate = c if c.is_absolute() else project / c

    def path(self, name: str) -> Path:
        if self.candidate and (self.candidate / name).exists():
            return self.candidate / name
        return self.creative / name

    def load(self, name: str) -> dict | None:
        p = self.path(name)
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _ids(items: list, what: str, errors: list) -> dict:
    out = {}
    for it in items or []:
        key = it.get("id")
        if not key:
            errors.append(f"{what} without an id: {json.dumps(it, ensure_ascii=False)[:80]}")
        elif key in out:
            errors.append(f"{what} id used twice: {key}")
        else:
            out[key] = it
    return out


def longest_quote(text: str) -> int:
    """Words in the longest passage between quotation marks (an apostrophe inside a word is not one)."""
    spans = re.findall(r"\"([^\"]+)\"|“([^”]+)”|(?<!\w)'(.+?)'(?!\w)", text)
    return max((len("".join(s).split()) for s in spans), default=0)


def _draws(owner: str, draws, known: set, errors: list) -> None:
    if not draws:
        errors.append(f"{owner} draws on nothing")
    for d in draws or []:
        if d not in known:
            errors.append(f"{owner} draws on {d}, which does not exist")


def check_idea(files: Files) -> tuple[list, list, list]:
    errors, warns, info = [], [], []
    pool, idea = files.load("pool.json"), files.load("idea.json")
    if pool is None:
        return ["pool.json is missing"], warns, info
    entries = _ids(pool.get("entries"), "pool entry", errors)
    for key, e in entries.items():
        if not e.get("text"):
            errors.append(f"{key} has no text")
        if not e.get("source"):
            errors.append(f"{key} has no source")
        if longest_quote(e.get("text", "")) > QUOTE_WORDS:
            warns.append(f"{key} quotes more than {QUOTE_WORDS} words; keep the phrase, paraphrase the rest")
    if idea is None:
        return errors + ["idea.json is missing"], warns, info
    for field in ("title", "premise", "message", "mood", "roots", "avoids"):
        if not idea.get(field):
            errors.append(f"idea has no {field}")
    conflict = idea.get("conflict") or {}
    if len(conflict.get("forces") or []) < 2:
        errors.append("the conflict needs two forces")
    if not conflict.get("stakes"):
        errors.append("the conflict has no stakes")
    known = set(entries)
    _draws("the conflict", conflict.get("draws"), known, errors)
    beats = _ids(idea.get("progression"), "beat", errors)
    for key, b in beats.items():
        if not b.get("change"):
            errors.append(f"beat {key} does not say what changes")
        _draws(f"beat {key}", b.get("draws"), known, errors)
    if not 3 <= len(beats) <= 8:
        warns.append(f"{len(beats)} beats; a song usually carries 3 to 8")
    motifs = _ids(idea.get("motifs"), "motif", errors)
    for key, m in motifs.items():
        _draws(f"motif {key}", m.get("draws"), known, errors)
    if len(motifs) < 3:
        warns.append(f"{len(motifs)} motifs; the lyrics and the video need at least 3 concrete images")
    used = set(conflict.get("draws") or [])
    for it in list(beats.values()) + list(motifs.values()):
        used.update(it.get("draws") or [])
    info.append(f"the idea draws on {len(used & known)} of {len(known)} pool entries")
    return errors, warns, info


def check_lyrics(files: Files) -> tuple[list, list, list]:
    errors, warns, info = [], [], []
    pool, idea, lyrics = files.load("pool.json"), files.load("idea.json"), files.load("lyrics.json")
    if lyrics is None:
        return ["lyrics.json is missing"], warns, info
    if pool is None or idea is None:
        return ["the lyrics need pool.json and idea.json"], warns, info
    pool_ids = {e.get("id") for e in pool.get("entries", [])}
    beats = {b.get("id") for b in idea.get("progression", [])}
    motifs = {m.get("id") for m in idea.get("motifs", [])}
    known = pool_ids | beats | motifs
    for field in ("title", "voice", "form"):
        if not lyrics.get(field):
            errors.append(f"lyrics have no {field}")
    sections = _ids(lyrics.get("sections"), "section", errors)
    used, sung_beats, n_lines = set(), set(), 0
    for key, s in sections.items():
        if s.get("repeat"):
            if s["repeat"] not in sections or sections[s["repeat"]].get("repeat"):
                errors.append(f"section {key} repeats {s['repeat']}, which is not a written section")
            continue
        if s.get("beat") not in beats:
            errors.append(f"section {key} names beat {s.get('beat')}, which the idea does not have")
        sung_beats.add(s.get("beat"))
        if not s.get("lines"):
            errors.append(f"section {key} has no lines")
        for i, line in enumerate(s.get("lines") or [], 1):
            n_lines += 1
            if not line.get("text", "").strip():
                errors.append(f"{key} line {i} is empty")
            _draws(f"{key} line {i}", line.get("draws"), known, errors)
            used.update(line.get("draws") or [])
    for b in sorted(beats - sung_beats):
        warns.append(f"beat {b} of the idea has no section")
    for m in sorted(motifs - used):
        warns.append(f"motif {m} of the idea is never used")
    info.append(f"{n_lines} written lines draw on {len(used & pool_ids)} of {len(pool_ids)} pool entries")
    return errors, warns, info


def check_song(files: Files) -> tuple[list, list, list]:
    errors, warns, info = [], [], []
    pool, song = files.load("pool.json"), files.load("song.json")
    if song is None:
        return ["song.json is missing"], warns, info
    known = {e.get("id") for e in (pool or {}).get("entries", [])}
    prompts = _ids(song.get("prompts"), "prompt", errors)
    if not prompts:
        errors.append("the song has no prompts")
    for key, p in prompts.items():
        for field in ("axis", "style"):
            if not p.get(field):
                errors.append(f"prompt {key} has no {field}")
        _draws(f"prompt {key}", p.get("draws"), known, errors)
    project = files.creative.parent
    for t in song.get("takes") or []:
        if t.get("prompt") not in prompts:
            errors.append(f"take {t.get('file')} names prompt {t.get('prompt')}, which does not exist")
        if not (project / str(t.get("file"))).exists():
            warns.append(f"take {t.get('file')} is not on disk")
    chosen = song.get("chosen") or {}
    if not chosen.get("file"):
        warns.append("no take chosen yet")
    elif not song.get("master") or not (project / song["master"]).exists():
        errors.append("a take is chosen but the master file is missing")
    info.append(f"{len(prompts)} prompts, {len(song.get('takes') or [])} takes")
    return errors, warns, info


def check_story(files: Files) -> tuple[list, list, list]:
    errors, warns, info = [], [], []
    pool, idea, lyrics, story = (files.load(n) for n in ("pool.json", "idea.json", "lyrics.json", "story.json"))
    if story is None:
        return ["story.json is missing"], warns, info
    if idea is None or lyrics is None:
        return ["the story needs idea.json and lyrics.json"], warns, info
    beats = {b.get("id") for b in idea.get("progression", [])}
    motifs = {m.get("id") for m in idea.get("motifs", [])}
    known = {e.get("id") for e in (pool or {}).get("entries", [])} | beats | motifs
    sections = {s.get("id") for s in lyrics.get("sections", [])}
    for field in ("title", "logline", "world", "look", "open", "avoids"):
        if not story.get(field):
            errors.append(f"story has no {field}")
    characters = _ids(story.get("characters"), "character", errors)
    locations = _ids(story.get("locations"), "location", errors)
    for what, items in (("character", characters), ("location", locations)):
        for key, it in items.items():
            if not it.get("look"):
                errors.append(f"{what} {key} has no look")
            _draws(f"{what} {key}", it.get("draws"), known, errors)
    if not characters:
        errors.append("the story has no characters")
    if not locations:
        errors.append("the story has no locations")
    scenes = _ids(story.get("scenes"), "scene", errors)
    covered, shown = set(), set()
    for key, s in scenes.items():
        for field in ("what", "turn"):
            if not s.get(field):
                errors.append(f"scene {key} has no {field}")
        if s.get("beat") not in beats:
            errors.append(f"scene {key} names beat {s.get('beat')}, which the idea does not have")
        if s.get("location") not in locations:
            errors.append(f"scene {key} is set in {s.get('location')}, which is not a location")
        for c in s.get("characters") or []:
            if c not in characters:
                errors.append(f"scene {key} names character {c}, who does not exist")
        for sec in s.get("sections") or []:
            if sec not in sections:
                errors.append(f"scene {key} names section {sec}, which the lyrics do not have")
        if not s.get("sections"):
            errors.append(f"scene {key} is not placed on any section of the song")
        covered.update(s.get("sections") or [])
        shown.update(s.get("motifs") or [])
        _draws(f"scene {key}", (s.get("draws") or []) + (s.get("motifs") or []), known, errors)
    for sec in [s.get("id") for s in lyrics.get("sections", []) if s.get("id") not in covered]:
        warns.append(f"section {sec} of the song has no scene")
    for m in sorted(motifs - shown):
        warns.append(f"motif {m} of the idea is never shown")
    info.append(f"{len(scenes)} scenes, {len(characters)} characters, {len(locations)} locations")
    return errors, warns, info


def render_story(files: Files) -> str:
    story = files.load("story.json")
    out = [f"# {story.get('title', '')}", "", f"**Logline.** {story.get('logline', '')}", "",
           f"**World.** {story.get('world', '')}", "", f"**Look.** {story.get('look', '')}", "",
           f"**Left open.** {story.get('open', '')}", "", f"**What it avoids.** {story.get('avoids', '')}", "",
           "## Characters", "", "| Id | Name | Role | Look | Draws on |", "|---|---|---|---|---|"]
    out += [f"| {c.get('id')} | {c.get('name', '')} | {c.get('role', '')} | {c.get('look', '')} | {_cite(c.get('draws'))} |"
            for c in story.get("characters", [])]
    out += ["", "## Locations", "", "| Id | Name | Look | Draws on |", "|---|---|---|---|"]
    out += [f"| {loc.get('id')} | {loc.get('name', '')} | {loc.get('look', '')} | {_cite(loc.get('draws'))} |"
            for loc in story.get("locations", [])]
    out += ["", "## Scenes", "", "| Scene | Song sections | Beat | Where | Who | What we see | What changes | Motifs |",
            "|---|---|---|---|---|---|---|---|"]
    out += [f"| {s.get('id')} | {' '.join(s.get('sections') or [])} | {s.get('beat', '')} | {s.get('location', '')} | "
            f"{' '.join(s.get('characters') or [])} | {s.get('what', '')} | {s.get('turn', '')} | {_cite(s.get('motifs'))} |"
            for s in story.get("scenes", [])]
    return "\n".join(out) + "\n"


def shot_seconds(play: dict, shot: dict) -> tuple[float, float]:
    """Start and length of a shot in seconds, from the grid (beats are counted from the first bar)."""
    beat = 60.0 / float(play["grid"]["bpm"])
    return float(play["grid"]["first_beat_s"]) + shot["start"] * beat, shot["beats"] * beat


def check_screenplay(files: Files) -> tuple[list, list, list]:
    errors, warns, info = [], [], []
    story, play = files.load("story.json"), files.load("screenplay.json")
    if play is None:
        return ["screenplay.json is missing"], warns, info
    if story is None:
        return ["the screenplay needs story.json"], warns, info
    grid = play.get("grid") or {}
    for field in ("bpm", "first_beat_s", "total_beats"):
        if not isinstance(grid.get(field), (int, float)):
            errors.append(f"the grid has no {field}")
    if errors:
        return errors, warns, info
    scenes = {s.get("id") for s in story.get("scenes", [])}
    shots = _ids(play.get("shots"), "shot", errors)
    cursor, used, generated = 0, set(), 0.0
    for key, s in shots.items():
        if not isinstance(s.get("start"), int) or not isinstance(s.get("beats"), int) or s.get("beats", 0) < 1:
            errors.append(f"shot {key} needs a whole start beat and a length of at least one beat")
            continue
        if s["start"] != cursor:
            errors.append(f"shot {key} starts on beat {s['start']}, but the shot before it ends on beat {cursor}")
        cursor = s["start"] + s["beats"]
        if s.get("scene") not in scenes:
            errors.append(f"shot {key} names scene {s.get('scene')}, which the story does not have")
        used.add(s.get("scene"))
        if s.get("kind") not in SHOT_KINDS:
            errors.append(f"shot {key} has kind {s.get('kind')}; use one of {', '.join(sorted(SHOT_KINDS))}")
        if s.get("audio") not in SHOT_AUDIO:
            errors.append(f"shot {key} has audio {s.get('audio')}; use one of {', '.join(sorted(SHOT_AUDIO))}")
        if not s.get("sees"):
            errors.append(f"shot {key} does not say what is seen")
        if s.get("kind") == "performance" and not s.get("line"):
            errors.append(f"shot {key} is a performance with no line to speak or sing")
        if s.get("kind") in ("performance", "action"):
            seconds = shot_seconds(play, s)[1]
            generated += max(CLIP_MIN_S, -(-seconds // 1))
            if seconds > CLIP_MAX_S:
                warns.append(f"shot {key} runs {seconds:.1f}s as one clip; split it or expect drift")
    if shots and cursor != grid["total_beats"]:
        errors.append(f"the shots end on beat {cursor}, but the song has {grid['total_beats']} beats")
    for sc in sorted(scenes - used):
        warns.append(f"scene {sc} of the story has no shot")
    for t in play.get("tests") or []:
        if t.get("shot") not in shots:
            errors.append(f"test names shot {t.get('shot')}, which does not exist")
    if not play.get("tests"):
        warns.append("no test shots named; the riskiest shots are tried before the screenplay is approved")
    kinds = {k: sum(1 for s in shots.values() if s.get("kind") == k) for k in sorted(SHOT_KINDS)}
    info.append(f"{len(shots)} shots: " + ", ".join(f"{n} {k}" for k, n in kinds.items() if n))
    info.append(f"{generated:.0f} seconds of video to generate (clips are billed in whole seconds, {CLIP_MIN_S} at least)")
    return errors, warns, info


def render_screenplay(files: Files) -> str:
    play = files.load("screenplay.json")
    out = ["# Screenplay", "", play.get("how", ""), "",
           "| Shot | Time | Bars | Scene | Kind | Hears | What we see | Line | Overlay | Risk |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for s in play.get("shots", []):
        t0, length = shot_seconds(play, s)
        bar, beat = divmod(s["start"], 4)
        out.append(f"| {s.get('id')} | {int(t0 // 60)}:{t0 % 60:04.1f} +{length:.1f}s | {bar}.{beat + 1} +{s['beats']}b | "
                   f"{s.get('scene')} | {s.get('kind')} | {s.get('audio')} | {s.get('sees', '')} | {s.get('line', '')} | "
                   f"{s.get('overlay', '')} | {s.get('risk', '')} |")
    out += ["", "## Tests before approval", ""]
    out += [f"- **{t.get('shot')}**: {t.get('question', '')}" for t in play.get("tests") or []]
    return "\n".join(out) + "\n"


def render_song(files: Files) -> str:
    song = files.load("song.json")
    out = ["# The song", "", "## Prompts", "", "| Id | What it varies | Style | Draws on |", "|---|---|---|---|"]
    out += [f"| {p.get('id')} | {p.get('axis', '')} | {p.get('style', '')} | {_cite(p.get('draws'))} |"
            for p in song.get("prompts", [])]
    out += ["", "## Takes", "", "| File | Prompt | Length | Tempo | Words heard | Owner |", "|---|---|---|---|---|---|"]
    for t in song.get("takes") or []:
        m = t.get("measured") or {}
        out.append(f"| {t.get('file')} | {t.get('prompt')} | {m.get('duration_s', '')} | {m.get('bpm', '')} | "
                   f"{m.get('words_heard', '')} | {t.get('owner', '')} |")
    chosen = song.get("chosen") or {}
    out += ["", f"**Chosen.** {chosen.get('file', 'nothing yet')}. {chosen.get('why', '')}", "",
            f"**Master.** {song.get('master', '')}"]
    return "\n".join(out) + "\n"


def _cite(draws) -> str:
    return " ".join(f"`{d}`" for d in draws or [])


def render_idea(files: Files) -> str:
    pool, idea = files.load("pool.json"), files.load("idea.json")
    c = idea.get("conflict") or {}
    out = [f"# {idea.get('title', '')}", "", f"**Premise.** {idea.get('premise', '')}", "",
           f"**Message.** {idea.get('message', '')}", "",
           f"**Conflict.** {' against '.join(c.get('forces') or [])}. {c.get('stakes', '')} {_cite(c.get('draws'))}", "",
           f"**Mood.** {idea.get('mood', '')}", "", f"**Roots.** {idea.get('roots', '')}", "",
           f"**What it avoids.** {idea.get('avoids', '')}", "",
           "## Progression", "", "| Beat | Name | What changes | Draws on |", "|---|---|---|---|"]
    out += [f"| {b.get('id')} | {b.get('name', '')} | {b.get('change', '')} | {_cite(b.get('draws'))} |"
            for b in idea.get("progression", [])]
    out += ["", "## Motifs", "", "| Id | Image | Meaning | Draws on |", "|---|---|---|---|"]
    out += [f"| {m.get('id')} | {m.get('image', '')} | {m.get('meaning', '')} | {_cite(m.get('draws'))} |"
            for m in idea.get("motifs", [])]
    out += ["", "## Pool", "", "| Id | Kind | Finding | Why it matters | Source |", "|---|---|---|---|---|"]
    out += [f"| {e.get('id')} | {e.get('kind', '')} | {e.get('text', '')} | {e.get('use', '')} | {e.get('source', '')} |"
            for e in (pool or {}).get("entries", [])]
    return "\n".join(out) + "\n"


def render_lyrics(files: Files) -> str:
    lyrics = files.load("lyrics.json")
    out = [f"# {lyrics.get('title', '')}", "", f"**Voice.** {lyrics.get('voice', '')}", "",
           f"**Form.** {lyrics.get('form', '')}", ""]
    for s in prosody.resolve_sections(lyrics):
        head = f"[{s.get('id')} · {s.get('kind', '')}" + (f" · repeats {s['repeat']}]" if s.get("repeat") else f" · beat {s.get('beat')}]")
        out += [head, *s["texts"], ""]
    out += ["## Where each line comes from", "", "| Section | Line | Draws on |", "|---|---|---|"]
    for s in lyrics.get("sections", []):
        out += [f"| {s.get('id')} | {ln.get('text', '')} | {_cite(ln.get('draws'))} |" for ln in s.get("lines") or []]
    out += ["", "## Syllables, stress and rhyme", "",
            "`/` stressed, `\\` half-stressed, `x` weak. Measured from a pronouncing dictionary: evidence, not a verdict.", "",
            prosody.format_table(prosody.analyze_lyrics(lyrics))]
    return "\n".join(out) + "\n"


CHECKS = {"idea": (check_idea, render_idea, "idea"), "lyrics": (check_lyrics, render_lyrics, "lyrics"),
          "song": (check_song, render_song, "song"), "story": (check_story, render_story, "story"),
          "screenplay": (check_screenplay, render_screenplay, "screenplay")}


def run_check(phase: str, files: Files) -> list:
    check, render, name = CHECKS[phase]
    errors, warns, info = check(files)
    src = files.path(PHASES[phase]["files"][-1])
    if src.exists():
        try:
            view = src.with_name(name + ".md")
            view.write_text(render(files), encoding="utf-8")
            info.append(f"readable view: {view}")
        except Exception as exc:  # a malformed file is already reported by the check
            warns.append(f"could not write the readable view: {exc}")
    for label, items in (("ERROR", errors), ("WARN", warns), ("info", info)):
        for it in items:
            print(f"{label:5} {it}")
    print(f"{phase}: {'FAIL' if errors else 'ok'} ({len(errors)} errors, {len(warns)} warnings)")
    return errors


def phase_hash(creative: Path, phase: str) -> str | None:
    h = hashlib.sha256()
    for name in PHASES[phase]["files"]:
        p = creative / name
        if not p.exists():
            return None
        h.update(name.encode() + b"\0" + p.read_bytes())
    return h.hexdigest()


def load_state(creative: Path) -> dict:
    p = creative / "state.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def phase_status(creative: Path, phase: str, state: dict) -> str:
    """missing, draft, approved, changed (edited after approval) or stale (an earlier phase moved on)."""
    current = phase_hash(creative, phase)
    if current is None:
        return "missing"
    rec = state.get(phase)
    if not rec:
        return "draft"
    if rec["sha256"] != current:
        return "changed"
    for need in PHASES[phase]["needs"]:
        if phase_status(creative, need, state) != "approved" or rec["based_on"].get(need) != phase_hash(creative, need):
            return "stale"
    return "approved"


def cmd_status(project: Path) -> int:
    creative = project / "creative"
    state = load_state(creative)
    for phase in PHASES:
        rec = state.get(phase) or {}
        extra = f"  {rec.get('approved_at', '')}  {rec.get('note', '')}".rstrip()
        print(f"{phase:10} {phase_status(creative, phase, state):9}{extra}")
    return 0


def cmd_approve(project: Path, phase: str, candidate: str | None, note: str) -> int:
    files = Files(project, candidate)
    creative = files.creative
    state = load_state(creative)
    for need in PHASES[phase]["needs"]:
        if phase_status(creative, need, state) != "approved":
            print(f"{phase} is built on {need}, which is {phase_status(creative, need, state)}; approve that first")
            return 1
    if run_check(phase, files):
        return 1
    if phase == "song" and not ((files.load("song.json") or {}).get("chosen") or {}).get("file"):
        print("the song cannot be approved before the owner has chosen a take")
        return 1
    for name in PHASES[phase]["files"]:
        src = files.path(name)
        if src.parent != creative:
            shutil.copyfile(src, creative / name)
    run_check(phase, Files(project))  # the readable view of what was approved, next to it
    state[phase] = {
        "sha256": phase_hash(creative, phase),
        "based_on": {need: phase_hash(creative, need) for need in PHASES[phase]["needs"]},
        "approved_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ"),
        "note": note,
    }
    (creative / "state.json").write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    print(f"approved {phase}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Check, view and approve the creative phases of a project")
    ap.add_argument("--project", required=True, help="Project folder (projects/<slug>)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status", help="Where each phase stands")
    for name, text in (("check", "Check a phase and write its readable view"), ("approve", "Record the owner's approval")):
        p = sub.add_parser(name, help=text)
        p.add_argument("phase", choices=list(PHASES))
        p.add_argument("--candidate", help="Folder holding a candidate's files, relative to the project")
        if name == "approve":
            p.add_argument("--note", default="", help="What was chosen and why")
    args = ap.parse_args()
    project = Path(args.project).resolve()
    if args.cmd == "status":
        return cmd_status(project)
    if args.cmd == "check":
        return 1 if run_check(args.phase, Files(project, args.candidate)) else 0
    return cmd_approve(project, args.phase, args.candidate, args.note)


if __name__ == "__main__":
    raise SystemExit(main())
