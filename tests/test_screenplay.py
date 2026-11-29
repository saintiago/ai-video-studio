"""The screenplay phase of tools/creative.py: shots tile the song by beats and trace to the story."""
from __future__ import annotations

import json

import creative
from test_creative import make_project
from test_story import STORY

PLAY = {
    "grid": {"bpm": 120.0, "first_beat_s": 0.5, "total_beats": 24},
    "how": "Clips and stills.",
    "shots": [
        {"id": "x01", "start": 0, "beats": 8, "scene": "S1", "kind": "performance", "audio": "vocals",
         "sees": "She writes in the logbook.", "line": "A paper boat against the tide"},
        {"id": "x02", "start": 8, "beats": 2, "scene": "S2", "kind": "still", "audio": "none", "sees": "A glow under the horizon."},
        {"id": "x03", "start": 10, "beats": 14, "scene": "S3", "kind": "action", "audio": "drums", "sees": "She puts the lamp out."},
    ],
    "tests": [{"shot": "x03", "question": "Does the lamp go dark on the beat?"}],
}


def check(tmp_path, play):
    project = make_project(tmp_path)
    c = project / "creative"
    (c / "story.json").write_text(json.dumps(STORY), encoding="utf-8")
    (c / "screenplay.json").write_text(json.dumps(play), encoding="utf-8")
    return creative.check_screenplay(creative.Files(project)), project


def test_valid_screenplay_passes_and_counts_generated_seconds(tmp_path):
    (errors, warns, info), project = check(tmp_path, PLAY)
    assert errors == [] and warns == []
    assert info[0] == "3 shots: 1 action, 1 performance, 1 still"
    assert info[1].startswith("11 seconds of video to generate")  # 4 s and 7 s clips; the still costs none
    assert creative.shot_seconds(PLAY, PLAY["shots"][1]) == (4.5, 1.0)
    assert "| x02 | 0:04.5 +1.0s | 2.1 +2b |" in creative.render_screenplay(creative.Files(project))


def test_gaps_overlaps_and_missing_parts_are_errors(tmp_path):
    play = json.loads(json.dumps(PLAY))
    play["shots"][1]["start"] = 9            # a one-beat gap
    play["shots"][2]["beats"] = 10           # stops short of the end
    play["shots"][0]["line"] = ""
    play["shots"][2].update({"scene": "S9", "kind": "dance"})
    play["tests"] = [{"shot": "x99", "question": "?"}]
    (errors, _, _), _ = check(tmp_path, play)
    for expected in ("shot x02 starts on beat 9, but the shot before it ends on beat 8",
                     "the shots end on beat 20, but the song has 24 beats",
                     "shot x01 is a performance with no line to speak or sing",
                     "shot x03 names scene S9, which the story does not have",
                     "test names shot x99, which does not exist"):
        assert expected in errors
    assert any(e.startswith("shot x03 has kind dance") for e in errors)


def test_long_clip_and_untested_screenplay_warn(tmp_path):
    play = json.loads(json.dumps(PLAY))
    play["grid"]["total_beats"] = 40
    play["shots"][2]["beats"] = 30           # 15 seconds as one clip
    play["tests"] = []
    (errors, warns, _), _ = check(tmp_path, play)
    assert errors == []
    assert "shot x03 runs 15.0s as one clip; split it or expect drift" in warns
    assert any(w.startswith("no test shots named") for w in warns)
