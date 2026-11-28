"""
Tests for the parts of the pipeline where a bug costs money or ships a bad edit:
job resume, the spend cap, duration rounding, the lip-sync decision and the timeline.

No network, no GPU, no API key:  .venv/bin/python -m pytest tests -q
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

import assemble_project as asm  # noqa: E402
import gen_clips  # noqa: E402
import gen_seedance as gs  # noqa: E402
import project  # noqa: E402


# ---------------------------------------------------------------- spend cap

def test_budget_refuses_before_submitting():
    b = gs.Budget(max_spend=2.0)
    b.reserve("a", gs.DEFAULT_MODEL, "720p", 5)          # ~$1.17
    with pytest.raises(gs.BudgetExceeded):
        b.reserve("b", gs.DEFAULT_MODEL, "720p", 5)      # would make ~$2.33
    assert "b" not in b._reserved


def test_budget_books_real_cost_and_learns_the_rate():
    b = gs.Budget(max_spend=10.0)
    b.reserve("a", "some/model", "480p", 10)
    assert b.settle("a", 0.50, "some/model", "480p", 10) == 0.50
    assert b.spent == 0.50
    assert b.estimate("some/model", "480p", 10) == pytest.approx(0.50)


def test_budget_books_the_estimate_when_no_cost_is_reported():
    b = gs.Budget(max_spend=10.0)
    est = b.reserve("a", gs.DEFAULT_MODEL, "720p", 4)
    assert b.settle("a", None, gs.DEFAULT_MODEL, "720p", 4) == pytest.approx(est)


def test_resumed_job_counts_but_is_never_refused():
    b = gs.Budget(max_spend=0.10)
    b.reserve("paid", gs.DEFAULT_MODEL, "720p", 8, enforce=False)
    with pytest.raises(gs.BudgetExceeded):
        b.reserve("new", gs.DEFAULT_MODEL, "720p", 4)


# ---------------------------------------------------------------- job resume

class FakeApi:
    """Stands in for OpenRouter: records calls and walks a job through its statuses."""

    def __init__(self, statuses, cost=1.25):
        self.statuses, self.cost, self.posts, self.gets = list(statuses), cost, 0, 0

    def http_json(self, method, url, api_key, payload=None, timeout=120):
        if method == "POST":
            self.posts += 1
            return {"id": "job-1", "status": "pending"}
        self.gets += 1
        status = self.statuses.pop(0) if self.statuses else "completed"
        job = {"id": "job-1", "status": status}
        if status == "completed":
            job.update(usage={"cost": self.cost}, unsigned_urls=["/api/v1/videos/job-1/content?index=0"])
        return job

    def download(self, job, job_id, api_key, out_path):
        out_path.write_bytes(b"mp4")
        return out_path


@pytest.fixture
def api(monkeypatch):
    fake = FakeApi(["in_progress", "completed"])
    monkeypatch.setattr(gs, "http_json", fake.http_json)
    monkeypatch.setattr(gs, "download_video", fake.download)
    monkeypatch.setattr(gs.time, "sleep", lambda s: None)
    monkeypatch.setattr(gs, "has_audio_stream", lambda p: False)
    return fake


def make_plate(tmp_path):
    plate = tmp_path / "plate.png"
    plate.write_bytes(b"png")
    return plate


def run(tmp_path, **kw):
    return gs.run_seedance_clip(api_key="k", prompt="@Image1 walks.", plate=make_plate(tmp_path),
                                out_path=tmp_path / "clip.mp4", duration=5, **kw)


def test_finished_clip_has_recipe_and_no_job_marker(tmp_path, api):
    meta = run(tmp_path, seed=7)
    assert meta["cost_usd"] == 1.25 and meta["seed"] == 7 and meta["prompt"] == "@Image1 walks."
    assert meta["inputs"][0]["role"] == "@Image1" and len(meta["inputs"][0]["sha256"]) == 64
    assert json.loads((tmp_path / "clip.gen.json").read_text())["job_id"] == "job-1"
    assert not (tmp_path / "clip.job.json").exists()


def test_timeout_keeps_the_job_and_the_rerun_resumes_without_paying_again(tmp_path, api):
    api.statuses = ["in_progress"] * 50
    with pytest.raises(TimeoutError):
        run(tmp_path, max_wait_s=0)
    assert json.loads((tmp_path / "clip.job.json").read_text())["job_id"] == "job-1"
    assert not (tmp_path / "clip.mp4").exists()

    api.statuses = ["completed"]
    meta = gs.run_seedance_clip(api_key="k", prompt="A different prompt typed later.", plate=make_plate(tmp_path),
                                out_path=tmp_path / "clip.mp4", duration=9)
    assert api.posts == 1, "the resumed run must not submit a second paid job"
    assert meta["job_id"] == "job-1" and (tmp_path / "clip.mp4").exists()
    assert meta["prompt"] == "@Image1 walks." and meta["duration"] == 5, "the recipe must describe the job that was paid for"
    assert not (tmp_path / "clip.job.json").exists()


def test_failed_job_clears_the_marker_so_a_rerun_submits_again(tmp_path, api):
    api.statuses = ["failed"]
    with pytest.raises(RuntimeError):
        run(tmp_path)
    assert not (tmp_path / "clip.job.json").exists()


def test_budget_stops_the_second_clip(tmp_path, api):
    budget = gs.Budget(max_spend=1.5)
    run(tmp_path, budget=budget)
    with pytest.raises(gs.BudgetExceeded):
        gs.run_seedance_clip(api_key="k", prompt="p", plate=make_plate(tmp_path), out_path=tmp_path / "clip2.mp4",
                             duration=5, budget=budget)
    assert api.posts == 1


def test_dry_run_calls_nothing_and_hides_media(tmp_path, api):
    res = run(tmp_path, dry_run=True)
    assert api.posts == 0 and res["status"] == "dry_run" and res["estimated_cost_usd"] > 0
    assert "data:" not in json.dumps(res["payload"]) and res["payload"]["input_references"][0]["bytes"] > 0


# ---------------------------------------------------------------- durations

@pytest.mark.parametrize("video_s, expected", [(12.0, 12), (12.4, 13), (12.04, 12), (3.2, 4), (40.0, 30)])
def test_duration_for_video_rounds_up_to_cover_the_blockout(video_s, expected):
    assert gs.duration_for_video(video_s) == expected


@pytest.mark.parametrize("window_s, expected", [(3.6, 4), (4.1, 4), (4.2, 5), (7.0, 7), (7.4, 8)])
def test_request_seconds(window_s, expected):
    assert gen_clips.request_seconds(window_s) == expected


# ---------------------------------------------------------------- lip-sync decision

SYNC = asm.SYNC_DEFAULTS


def test_late_clip_is_trimmed():
    assert asm.plan_shift(0.1, 0.8, 200, SYNC)[:2] == (200, "OK")


def test_early_clip_holds_its_first_frame():
    assert asm.plan_shift(0.1, 0.8, -180, SYNC)[:2] == (-180, "OK")


def test_too_early_to_hold_fails():
    shift, status, _ = asm.plan_shift(0.1, 0.8, -600, SYNC)
    assert (shift, status) == (-300, "FAIL")


def test_untrusted_lag_is_left_alone_and_warned():
    assert asm.plan_shift(0.45, 0.47, -260, SYNC)[:2] == (0, "WARN")


def test_small_lag_is_ignored():
    assert asm.plan_shift(0.7, 0.75, 20, SYNC)[:2] == (0, "OK")


def test_explicit_decision_overrides_measurement():
    assert asm.plan_shift(0.1, 0.8, -600, SYNC, override_ms=0)[:2] == (0, "OK")


def test_envelope_lag_finds_the_sign():
    sr, rng = 16000, np.random.default_rng(0)
    master = rng.standard_normal(sr * 4).astype(np.float32) * np.repeat(rng.random(40), sr // 10).astype(np.float32)
    late = np.concatenate([np.zeros(int(0.2 * sr), np.float32), master])[: len(master)]
    early = master[int(0.2 * sr):]
    assert asm.envelope_lag(master, late, sr, 4.0)[2] == 200
    assert asm.envelope_lag(master, early, sr, 4.0)[2] == -200


def test_load_frames_hold_and_tail(monkeypatch):
    frames = np.arange(4, dtype=np.uint8).repeat(2 * 2 * 3).reshape(4, 2, 2, 3)
    monkeypatch.setattr(asm.subprocess, "check_output", lambda cmd: frames.tobytes())
    out = asm.load_frames_rgb(Path("x.mp4"), 2, 2, 24.0, 0.0, hold_frames=2, target_n=8)
    assert [int(f[0, 0, 0]) for f in out] == [0, 0, 0, 1, 2, 3, 3, 3]


# ---------------------------------------------------------------- words

def test_expected_words_come_from_lines_and_respect_the_cut():
    lines = [{"t0": 0.0, "t1": 4.0, "text": "You ping my prompt, draft T-R-A"}]
    assert asm.expected_words(lines, 0.0, 4.0) == ["you", "ping", "my", "prompt", "draft", "tra"]
    assert asm.expected_words(lines, 0.0, 2.0) == ["you", "ping", "my"]


def test_word_recall_counts_repeats():
    assert asm.word_recall(["the", "blind", "the"], ["the", "blind"]) == pytest.approx(2 / 3)
    assert asm.norm_words("T.R.A. and T-R-A") == ["tra", "and", "tra"]


# ---------------------------------------------------------------- timeline

def test_music_timeline_uses_overrides_and_outro():
    cfg = {"audio": "a.mp3", "cut_overrides": {"b": [4.0, 9.5]}, "outro": {"type": "crt_snapoff", "start_s": 12.0}}
    shots = [{"plate": "a", "time": "0:00.0-0:04.0"}, {"plate": "b", "time": "0:04.0-0:09.0"}, {"plate": "c", "time": "0:09.5-0:13.0"}]
    windows = project.shot_windows(Path("."), cfg, shots)
    assert windows == [(0.0, 4.0), (4.0, 9.5), (9.5, 12.0)]
    assert project.check_timeline(shots, windows) == []


def test_timeline_gap_is_reported():
    shots = [{"plate": "a"}, {"plate": "b"}]
    assert len(project.check_timeline(shots, [(0.0, 4.0), (4.5, 8.0)])) == 1


def test_narrative_timeline_is_back_to_back():
    shots = [{"id": "sec01", "duration": 12.4}, {"id": "sec02", "duration": 10}]
    assert project.shot_windows(Path("."), {}, shots) == [(0.0, 12.4), (12.4, 22.4)]


def test_fx_group_wins_over_default():
    cfg = {"beat_fx": {"default": {"bloom": 0.04}, "groups": [{"shots": ["a"], "zoom": 0.01, "subtitle_color": [1, 2, 3]}]}}
    assert asm.fx_for(cfg, "a") == {"zoom": 0.01, "shake": 0.0, "bloom": 0.04, "subtitle_color": [1, 2, 3]}
    assert asm.fx_for(cfg, "b")["zoom"] == 0.0
