#!/usr/bin/env python3
"""
Analyze a master audio track on GPU to produce the complete rhythmic & lyrical grid:
  1. Stems via Demucs (`htdemucs`): vocals, drums, bass, other, plus no_vocals (their sum)
  2. Beat map, tempo curve, downbeats, and RMS energy envelope via librosa
  3. Word-level timestamps via GPU faster-whisper (run on the isolated vocal stem)
  4. Outputs:
       - the beatmap JSON  (timing grid for the shot list, vocal gating, beat effects, subtitles)
       - TIMELINE.md       (human/agent-readable lyric & beat table, next to the beatmap)

Examples:
  # Write exactly where project.json expects the stems and the beatmap
  .venv/bin/python tools/analyze_audio.py --project projects/<slug>

  # Any track, any folder: <out-dir>/stems/htdemucs/*.wav and <out-dir>/beatmap.json
  .venv/bin/python tools/analyze_audio.py some/track.mp3 --out-dir some/analysis

After it runs, correct `lines[].text` in the beatmap to the real lyrics: Whisper mishears sung
words, and the assembler's sung-word check and the subtitles both read those lines.
"""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
import librosa
import numpy as np
import soundfile as sf
import torch

STEMS = ("vocals", "drums", "bass", "other")


def separate_stems(audio_path: Path, stems_dir: Path, skip: bool = False) -> tuple[Path, Path]:
    """Demucs 4-stem split into `stems_dir`, plus `no_vocals.wav`. Returns (vocals, no_vocals)."""
    vocal_out = stems_dir / "vocals.wav"
    inst_out = stems_dir / "no_vocals.wav"
    if skip or all((stems_dir / f"{name}.wav").exists() for name in STEMS + ("no_vocals",)):
        return (vocal_out if vocal_out.exists() else audio_path, inst_out)

    stems_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[1/3] Separating stems with htdemucs on {device}...", flush=True)
    raw_root = stems_dir / "_raw"
    subprocess.run([sys.executable, "-m", "demucs", "-n", "htdemucs", "-d", device, "-o", str(raw_root), str(audio_path)], check=True)
    raw_dir = raw_root / "htdemucs" / audio_path.stem
    backing, sr = None, None
    for name in STEMS:
        (raw_dir / f"{name}.wav").replace(stems_dir / f"{name}.wav")
        if name != "vocals":
            data, sr = sf.read(str(stems_dir / f"{name}.wav"), dtype="float32")
            backing = data if backing is None else backing + data
    sf.write(str(inst_out), np.clip(backing, -1.0, 1.0), sr)
    shutil.rmtree(raw_root, ignore_errors=True)
    return vocal_out, inst_out


def extract_beats_and_energy(audio_path: Path) -> dict:
    print("[2/3] Extracting beat map and energy envelope...", flush=True)
    y, sr = librosa.load(str(audio_path), sr=22050, mono=True)
    duration = float(librosa.get_duration(y=y, sr=sr))
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    tempo, beat_frames = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr)
    bpm = float(np.atleast_1d(tempo)[0])
    beats = [round(float(t), 4) for t in librosa.frames_to_time(beat_frames, sr=sr)]
    downbeats = beats[::4]

    # Sample RMS energy at 24 fps for reactive graphics
    hop = int(sr / 24)
    rms = librosa.feature.rms(y=y, hop_length=hop)[0]
    rms_norm = rms / (float(np.max(rms)) + 1e-8)
    energy_24fps = [round(float(v), 4) for v in rms_norm]

    return {
        "duration": round(duration, 4),
        "bpm": round(bpm, 2),
        "beats": beats,
        "downbeats": downbeats,
        "energy_fps": 24,
        "energy": energy_24fps,
    }


def extract_words(vocal_path: Path, model_size: str = "medium", language: str | None = None) -> tuple[list[dict], list[dict]]:
    from faster_whisper import WhisperModel

    audio_16k, _ = librosa.load(str(vocal_path), sr=16000, mono=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_type = "float16" if device == "cuda" else "int8"
    print(f"[3/3] Extracting word-level timestamps with faster-whisper ({model_size}, {device})...", flush=True)
    try:
        model = WhisperModel(model_size, device=device, compute_type=compute_type)
        segments, _info = model.transcribe(
            audio_16k,
            language=language,
            word_timestamps=True,
            vad_filter=True,
        )
        seg_list = list(segments)
    except RuntimeError:
        print("  CUDA ctranslate2 lib missing in LD_LIBRARY_PATH; falling back to fast multi-core CPU int8...", flush=True)
        model = WhisperModel(model_size, device="cpu", compute_type="int8")
        segments, _info = model.transcribe(
            audio_16k,
            language=language,
            word_timestamps=True,
            vad_filter=True,
        )
        seg_list = list(segments)
    lines = []
    words = []
    word_idx = 0
    for seg_idx, seg in enumerate(seg_list):
        seg_words = []
        for w in seg.words or []:
            tok = {
                "id": word_idx,
                "line": seg_idx,
                "text": w.word.strip(),
                "t0": round(float(w.start), 3),
                "t1": round(float(w.end), 3),
                "prob": round(float(w.probability), 3),
            }
            if tok["text"]:
                words.append(tok)
                seg_words.append(tok["id"])
                word_idx += 1
        lines.append({
            "id": seg_idx,
            "t0": round(float(seg.start), 3),
            "t1": round(float(seg.end), 3),
            "text": seg.text.strip(),
            "word_ids": seg_words,
        })
    return lines, words


def write_timeline_md(beatmap: dict, out_path: Path) -> None:
    md = [
        f"# Audio Timeline — {beatmap['source']}",
        "",
        f"- **Duration:** {beatmap['duration']}s",
        f"- **BPM:** {beatmap['bpm']}",
        f"- **Beats:** {len(beatmap['beats'])} | **Downbeats:** {len(beatmap['downbeats'])}",
        f"- **Lines:** {len(beatmap['lines'])} | **Words:** {len(beatmap['words'])}",
        "",
        "| Line | t0 | t1 | Lyrics |",
        "|---:|---:|---:|---|",
    ]
    for ln in beatmap["lines"]:
        md.append(f"| {ln['id']:03d} | {ln['t0']:.2f} | {ln['t1']:.2f} | {ln['text']} |")
    out_path.write_text("\n".join(md) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract stems, beats, and word timestamps")
    parser.add_argument("audio", type=Path, nargs="?", help="Input audio file (mp3/wav/m4a); omit with --project")
    parser.add_argument("--project", type=Path, default=None, help="Project directory: read the track and write stems + beatmap where project.json points")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory when not using --project")
    parser.add_argument("--whisper-model", default="medium", help="faster-whisper model (tiny/base/small/medium/large-v3)")
    parser.add_argument("--language", default=None, help="Optional ISO language code (e.g. en)")
    parser.add_argument("--skip-stems", action="store_true", help="Skip Demucs stem separation")
    parser.add_argument("--skip-words", action="store_true", help="Skip Whisper word transcription")
    args = parser.parse_args()

    if args.project is not None:
        cfg = json.loads((args.project / "project.json").read_text(encoding="utf-8"))
        if not cfg.get("audio"):
            parser.error(f"{args.project}/project.json has no `audio`: this is not a music-video project")
        audio = args.audio or args.project / cfg["audio"]
        stems_dir = (args.project / cfg["vocals_stem"]).parent
        out_json = args.project / cfg["beatmap"]
    elif args.audio is not None and args.out_dir is not None:
        audio, stems_dir, out_json = args.audio, args.out_dir / "stems" / "htdemucs", args.out_dir / "beatmap.json"
    else:
        parser.error("give --project, or an audio file together with --out-dir")
    if out_json.exists():
        parser.error(f"{out_json} already exists and may hold hand-corrected lyrics; move it away to re-analyze")
    args.audio = audio
    out_json.parent.mkdir(parents=True, exist_ok=True)

    vocal_path, inst_path = separate_stems(args.audio, stems_dir, skip=args.skip_stems)
    rhythm = extract_beats_and_energy(args.audio)

    if args.skip_words:
        lines, words = [], []
    else:
        lines, words = extract_words(vocal_path, model_size=args.whisper_model, language=args.language)

    beatmap = {
        "source": str(args.audio),
        "vocals": str(vocal_path) if vocal_path.exists() else None,
        "instrumental": str(inst_path) if inst_path.exists() else None,
        **rhythm,
        "lines": lines,
        "words": words,
    }
    out_json.write_text(json.dumps(beatmap, indent=2), encoding="utf-8")
    write_timeline_md(beatmap, out_json.parent / "TIMELINE.md")
    print(f"Done -> {out_json} ({len(words)} words, {len(rhythm['beats'])} beats, {rhythm['bpm']} BPM)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
