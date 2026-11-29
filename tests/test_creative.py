"""Offline tests for the creative phases: lyric measurements, traceability checks, approvals."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

import creative  # noqa: E402
import prosody  # noqa: E402

POOL = {"entries": [
    {"id": "P001", "kind": "history", "text": "Lighthouse keepers logged every passing ship by hand.",
     "source": "https://example.org/keepers", "use": "the watcher who is never watched"},
    {"id": "P002", "kind": "term", "text": "A 'loom' is the glow of a light still below the horizon.",
     "source": "https://example.org/loom", "use": "hope seen before its source"},
    {"id": "P003", "kind": "given", "text": "The owner's clue: a lamp that is tended but never seen.",
     "source": "brief", "use": "the central image"},
]}
IDEA = {
    "title": "Loom", "premise": "A keeper tends a light for ships that never answer.",
    "message": "Being needed is not the same as being seen.", "mood": "cold, patient, slow to anger",
    "roots": "Keepers' logbooks and the sailor's word for a light below the horizon.",
    "avoids": "The lonely-hero ballad that ends in rescue.",
    "conflict": {"forces": ["duty to the light", "the wish to be answered"], "stakes": "Leave and ships are lost; stay and she is.",
                 "draws": ["P001", "P003"]},
    "progression": [
        {"id": "B1", "name": "The watch", "change": "We learn the work is endless and unseen.", "draws": ["P001"]},
        {"id": "B2", "name": "The loom", "change": "She sees a glow and believes someone is coming.", "draws": ["P002"]},
        {"id": "B3", "name": "The dark", "change": "She puts the lamp out to learn who notices.", "draws": ["P003"]},
    ],
    "motifs": [
        {"id": "M1", "image": "the logbook", "meaning": "attention given, never returned", "draws": ["P001"]},
        {"id": "M2", "image": "the glow under the horizon", "meaning": "hope without a source", "draws": ["P002"]},
        {"id": "M3", "image": "the lamp", "meaning": "the self spent as a service", "draws": ["P003"]},
    ],
}
LYRICS = {
    "title": "Loom", "voice": "The keeper, to the ships.", "form": "Two verses, a chorus, eight syllables a line.",
    "sections": [
        {"id": "v1", "kind": "verse", "beat": "B1", "lines": [
            {"text": "A paper boat against the tide", "draws": ["P001", "M1"]},
            {"text": "I write your name, you never write", "draws": ["M1"]},
            {"text": "The water here is cold and wide", "draws": ["P001"]},
            {"text": "I keep the lamp, you keep the light", "draws": ["M3"]},
        ]},
        {"id": "c1", "kind": "chorus", "beat": "B2", "lines": [
            {"text": "A glow below the edge of sight", "draws": ["P002", "M2"]},
            {"text": "I call it you, I call it night", "draws": ["M2"]},
        ]},
        {"id": "v2", "kind": "verse", "beat": "B3", "lines": [
            {"text": "So let it burn or let it die", "draws": ["P003", "M3"]},
            {"text": "I close the book and shut my eye", "draws": ["M1"]},
        ]},
        {"id": "c2", "kind": "chorus", "repeat": "c1"},
    ],
}


def make_project(tmp_path: Path, idea=IDEA, lyrics=LYRICS) -> Path:
    c = tmp_path / "creative"
    c.mkdir(parents=True, exist_ok=True)
    for name, data in (("pool.json", POOL), ("idea.json", idea), ("lyrics.json", lyrics)):
        if data is not None:
            (c / name).write_text(json.dumps(data), encoding="utf-8")
    return tmp_path


# --- measurements ---------------------------------------------------------------------------

def test_syllables_and_stress():
    row = prosody.analyze_line("A paper boat against the tide")
    assert row["syllables"] == 8
    assert row["stress"] == "x/x/x/x/"
    assert not row["guessed"]


def test_rhyme_kinds():
    line = prosody.analyze_line
    tide = line("against the tide")
    assert prosody.rhyme_kind(tide, line("cold and wide")) == "perfect"
    assert prosody.rhyme_kind(tide, line("keep the light")) == "slant"
    assert prosody.rhyme_kind(tide, line("turn the tide")) == "identity"
    assert prosody.rhyme_kind(tide, line("push the stone")) is None


def test_spelled_letters_are_sung_by_name():
    a = prosody.analyze_line("You ping my prompt, draft T-R-A")
    assert a["syllables"] == 8 and not a["guessed"]
    assert prosody.rhyme_kind(a, prosody.analyze_line("to start the day.")) == "perfect"


def test_line_final_weak_word_carries_the_rhyme():
    line = prosody.analyze_line
    assert prosody.rhyme_kind(line("Get the owl, we don't know how"), line("Later, later, get it now")) == "perfect"
    assert prosody.rhyme_kind(line("The cash came in"), line("The shell wore thin")) == "perfect"
    assert line("in the dark")["stress"] == "xx/"


def test_shared_tail_counts_matching_vowels():
    a, b = prosody.analyze_line("holy water"), prosody.analyze_line("slowly falter")
    assert prosody.rhyme_kind(a, b) == "slant"
    assert prosody.shared_tail(a, b) == 4


def test_unknown_word_is_guessed_and_dropped_g_is_known():
    assert prosody.analyze_line("a blorptastic night")["guessed"] == ["blorptastic"]
    assert not prosody.analyze_line("runnin' home")["guessed"]


def test_section_scheme_and_flags():
    rows = prosody.analyze_section([ln["text"] for ln in LYRICS["sections"][0]["lines"]])
    assert "".join(r["letter"] for r in rows) == "ABAB"
    assert rows[2]["partner"] == 0 and rows[2]["kind"] == "perfect"
    assert not any(r["flags"] for r in rows)

    rows = prosody.analyze_section(["A paper boat against the tide", "I never thought that I would have to say this many words to you",
                                    "The water here is cold and wide"])
    assert any("syllables against" in f for f in rows[1]["flags"])
    assert any("no rhyme partner" in f for f in rows[1]["flags"])


def test_repeat_section_takes_the_lines_it_names():
    report = prosody.analyze_lyrics(LYRICS)
    assert [r["text"] for r in report[3]["rows"]] == [r["text"] for r in report[1]["rows"]]
    assert "c2" not in prosody.format_table(report)


# --- traceability ---------------------------------------------------------------------------

def test_valid_project_passes(tmp_path):
    files = creative.Files(make_project(tmp_path))
    assert creative.check_idea(files)[0] == []
    errors, warns, info = creative.check_lyrics(files)
    assert errors == [] and warns == []
    assert "8 written lines draw on 3 of 3" in info[0]


def test_idea_errors(tmp_path):
    idea = json.loads(json.dumps(IDEA))
    idea["progression"][1]["draws"] = ["P999"]
    idea["motifs"][0]["draws"] = []
    idea["message"] = ""
    errors = creative.check_idea(creative.Files(make_project(tmp_path, idea=idea)))[0]
    assert "beat B2 draws on P999, which does not exist" in errors
    assert "motif M1 draws on nothing" in errors
    assert "idea has no message" in errors


def test_lyrics_errors_and_warnings(tmp_path):
    lyrics = json.loads(json.dumps(LYRICS))
    lyrics["sections"][0]["lines"][1]["draws"] = []
    lyrics["sections"][1]["beat"] = "B9"
    lyrics["sections"][2]["lines"] = [{"text": "So let it burn or let it die", "draws": ["P003"]}]
    errors, warns, _ = creative.check_lyrics(creative.Files(make_project(tmp_path, lyrics=lyrics)))
    assert "v1 line 2 draws on nothing" in errors
    assert "section c1 names beat B9, which the idea does not have" in errors
    assert "beat B2 of the idea has no section" in warns
    assert "motif M3 of the idea is never used" not in warns  # still used in v1
    assert "motif M2 of the idea is never used" not in warns  # still used in c1


def test_long_quote_warns(tmp_path):
    project = make_project(tmp_path)
    pool = json.loads(json.dumps(POOL))
    long = " ".join(["word"] * 16)
    pool["entries"].append({"id": "P004", "kind": "quote", "text": f'He said: "{long}"', "source": "https://example.org/q"})
    pool["entries"].append({"id": "P005", "kind": "quote", "source": "https://example.org/q",
                            "text": f"A long paraphrase of what the keeper's log says, {long}, then only 'the short phrase' is quoted."})
    (project / "creative" / "pool.json").write_text(json.dumps(pool), encoding="utf-8")
    warns = creative.check_idea(creative.Files(project))[1]
    assert any("P004 quotes more than" in w for w in warns)
    assert not any("P005" in w for w in warns)


# --- approvals ------------------------------------------------------------------------------

def status(project: Path) -> dict:
    c = project / "creative"
    state = creative.load_state(c)
    return {p: creative.phase_status(c, p, state) for p in ("idea", "lyrics")}


def test_song_needs_a_chosen_take_and_a_master(tmp_path, capsys):
    project = make_project(tmp_path)
    assert creative.cmd_approve(project, "idea", None, "") == 0
    assert creative.cmd_approve(project, "lyrics", None, "") == 0
    song = {"prompts": [{"id": "A", "axis": "tempo", "style": "138 BPM, female hook", "draws": ["P001"]}],
            "takes": [{"file": "audio/takes/A_take01.mp3", "prompt": "A"}]}
    path = project / "creative" / "song.json"
    path.write_text(json.dumps(song), encoding="utf-8")
    errors, warns, _ = creative.check_song(creative.Files(project))
    assert errors == [] and "no take chosen yet" in warns
    assert creative.cmd_approve(project, "song", None, "") == 1

    song["chosen"] = {"file": "audio/takes/A_take01.mp3", "why": "the owner's pick"}
    song["master"] = "audio/master.mp3"
    path.write_text(json.dumps(song), encoding="utf-8")
    assert "a take is chosen but the master file is missing" in creative.check_song(creative.Files(project))[0]
    (project / "audio").mkdir()
    (project / "audio" / "master.mp3").write_bytes(b"x")
    assert creative.cmd_approve(project, "song", None, "picked") == 0

    song["prompts"][0]["draws"] = ["P999"]
    path.write_text(json.dumps(song), encoding="utf-8")
    assert "prompt A draws on P999, which does not exist" in creative.check_song(creative.Files(project))[0]


def test_approval_lifecycle(tmp_path, capsys):
    project = make_project(tmp_path)
    assert status(project) == {"idea": "draft", "lyrics": "draft"}
    assert creative.cmd_approve(project, "lyrics", None, "") == 1  # the idea is not approved yet
    assert creative.cmd_approve(project, "idea", None, "first") == 0
    assert creative.cmd_approve(project, "lyrics", None, "") == 0
    assert status(project) == {"idea": "approved", "lyrics": "approved"}
    assert (project / "creative" / "lyrics.md").read_text(encoding="utf-8").count("A paper boat against the tide") == 3

    idea = json.loads(json.dumps(IDEA))
    idea["mood"] = "warmer"
    (project / "creative" / "idea.json").write_text(json.dumps(idea), encoding="utf-8")
    assert status(project) == {"idea": "changed", "lyrics": "stale"}
    assert creative.cmd_approve(project, "idea", None, "second") == 0
    assert status(project) == {"idea": "approved", "lyrics": "stale"}
    assert creative.cmd_approve(project, "lyrics", None, "still fits") == 0
    assert status(project) == {"idea": "approved", "lyrics": "approved"}


def test_approve_candidate_copies_it_in(tmp_path, capsys):
    project = make_project(tmp_path, lyrics=None)
    assert creative.cmd_approve(project, "idea", None, "") == 0
    cand = project / "creative" / "rounds" / "lyrics" / "r1" / "a"
    cand.mkdir(parents=True)
    (cand / "lyrics.json").write_text(json.dumps(LYRICS), encoding="utf-8")
    assert status(project)["lyrics"] == "missing"
    assert creative.run_check("lyrics", creative.Files(project, "creative/rounds/lyrics/r1/a")) == []
    assert (cand / "lyrics.md").exists()
    assert creative.cmd_approve(project, "lyrics", "creative/rounds/lyrics/r1/a", "draft a") == 0
    assert status(project)["lyrics"] == "approved"
    assert json.loads((project / "creative" / "lyrics.json").read_text(encoding="utf-8"))["title"] == "Loom"


def test_broken_candidate_is_not_approved(tmp_path, capsys):
    lyrics = json.loads(json.dumps(LYRICS))
    lyrics["sections"][0]["lines"][0]["draws"] = ["P404"]
    project = make_project(tmp_path, lyrics=lyrics)
    assert creative.cmd_approve(project, "idea", None, "") == 0
    assert creative.cmd_approve(project, "lyrics", None, "") == 1
    assert status(project)["lyrics"] == "draft"
