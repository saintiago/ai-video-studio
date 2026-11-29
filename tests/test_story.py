"""The story phase of tools/creative.py: every scene sits on the song and traces to the idea."""
from __future__ import annotations

import json

import creative
from test_creative import make_project

STORY = {
    "title": "Loom", "logline": "A keeper puts her lamp out to see who notices.",
    "world": "A lighthouse on a rock with no shore in sight.", "look": "Cold blue dusk, one warm lamp.",
    "open": "We never learn whether a ship was there.", "avoids": "A rescue.",
    "characters": [{"id": "C1", "name": "The keeper", "role": "lead", "look": "Oilskin coat, grey braid.", "draws": ["P001"]}],
    "locations": [{"id": "L1", "name": "The lamp room", "look": "Brass, glass, a logbook on a stand.", "draws": ["P003"]}],
    "scenes": [
        {"id": "S1", "sections": ["v1"], "beat": "B1", "location": "L1", "characters": ["C1"],
         "what": "She logs a ship that does not answer.", "turn": "We see how many pages are full.",
         "motifs": ["M1"], "draws": ["P001"]},
        {"id": "S2", "sections": ["c1", "c2"], "beat": "B2", "location": "L1", "characters": ["C1"],
         "what": "A glow rises under the horizon.", "turn": "She believes someone is coming.",
         "motifs": ["M2"], "draws": ["P002"]},
        {"id": "S3", "sections": ["v2"], "beat": "B3", "location": "L1", "characters": ["C1"],
         "what": "She puts the lamp out.", "turn": "The room is dark and she waits.",
         "motifs": ["M3"], "draws": ["P003"]},
    ],
}


def write_story(project, story):
    (project / "creative" / "story.json").write_text(json.dumps(story), encoding="utf-8")
    return creative.check_story(creative.Files(project))


def test_valid_story_passes_and_renders(tmp_path):
    project = make_project(tmp_path)
    errors, warns, info = write_story(project, STORY)
    assert errors == [] and warns == []
    assert info == ["3 scenes, 1 characters, 1 locations"]
    assert "She puts the lamp out." in creative.render_story(creative.Files(project))


def test_story_errors_and_warnings(tmp_path):
    project = make_project(tmp_path)
    story = json.loads(json.dumps(STORY))
    story["scenes"][0].update({"beat": "B9", "location": "L7", "characters": ["C4"], "sections": ["v9"]})
    story["scenes"][1]["sections"] = ["c1"]
    story["scenes"][2]["motifs"] = []
    story["scenes"][2]["draws"] = ["P999"]
    del story["open"]
    errors, warns, _ = write_story(project, story)
    for expected in ("story has no open", "scene S1 names beat B9, which the idea does not have",
                     "scene S1 is set in L7, which is not a location", "scene S1 names character C4, who does not exist",
                     "scene S1 names section v9, which the lyrics do not have",
                     "scene S3 draws on P999, which does not exist"):
        assert expected in errors
    assert "section v1 of the song has no scene" in warns
    assert "section c2 of the song has no scene" in warns
    assert "motif M3 of the idea is never shown" in warns


def test_story_is_built_on_idea_and_song(tmp_path, capsys):
    project = make_project(tmp_path)
    write_story(project, STORY)
    assert creative.cmd_approve(project, "story", None, "") == 1  # nothing before it is approved
    assert creative.PHASES["story"]["needs"] == ["idea", "song"]
