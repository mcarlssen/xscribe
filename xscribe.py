#!/usr/bin/env python3
"""Watch a folder (recursively) for .m4a recordings and drop a diarized transcript (.md) next to each one.

Pipeline: mlx-whisper (local ASR, word timestamps) -> pyannote diarization -> merge -> markdown.
Optional `--parallel` runs both stages concurrently (shares GPU).
Fully local/offline after model weights are cached. Apple Silicon only (MLX).
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

DEFAULT_ASR_MODEL = "mlx-community/whisper-medium-mlx"
DEFAULT_DIARIZATION_MODEL = "pyannote-community/speaker-diarization-community-1"
DEFAULT_LANGUAGE = "en"
DIARIZATION_EMBEDDING_BATCH_SIZE = 32
DIARIZATION_SEGMENTATION_BATCH_SIZE = 32
COVERAGE_WARN_GAP_SECONDS = 30
AUDIO_SUFFIX = ".m4a"


def require_ffmpeg():
    missing = [tool for tool in ("ffmpeg", "ffprobe") if not shutil.which(tool)]
    if missing:
        names = " and ".join(missing)
        sys.exit(
            f"{names} required to decode .m4a files (used by mlx-whisper). "
            "Install with: brew install ffmpeg"
        )


def audio_duration_seconds(audio_path, retries=5, retry_delay=2.0):
    last_error = None
    for attempt in range(retries):
        try:
            result = subprocess.run(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-show_entries",
                    "format=duration",
                    "-of",
                    "default=noprint_wrappers=1:nokey=1",
                    str(audio_path),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            return float(result.stdout.strip())
        except (subprocess.CalledProcessError, ValueError) as exc:
            last_error = exc
            if attempt + 1 < retries:
                time.sleep(retry_delay)
    raise last_error


def format_duration(seconds):
    seconds = max(0, int(round(seconds)))
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}h{minutes:02d}m{secs:02d}s"
    if minutes:
        return f"{minutes}m{secs:02d}s"
    return f"{secs}s"


def log_completion(
    label,
    *,
    audio_seconds,
    transcribed_seconds,
    wall_seconds,
    transcribe_seconds,
    diarize_seconds,
    parallel,
):
    speed = audio_seconds / wall_seconds if wall_seconds > 0 else 0.0
    coverage = (transcribed_seconds / audio_seconds * 100) if audio_seconds > 0 else 0.0
    completed = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
    mode = "parallel" if parallel else "sequential"
    print(
        f"[xscribe] {label} completed {completed} | "
        f"audio {format_duration(audio_seconds)} | "
        f"transcribed {format_duration(transcribed_seconds)} ({coverage:.0f}% coverage) | "
        f"wall {format_duration(wall_seconds)} ({mode}) | "
        f"{speed:.2f}x realtime | "
        f"transcribe {format_duration(transcribe_seconds)} | "
        f"diarize {format_duration(diarize_seconds)}",
        flush=True,
    )


def words_end_time(words):
    return max((word["end"] for word in words), default=0.0)


def warn_coverage(audio_seconds, transcribed_seconds):
    gap = audio_seconds - transcribed_seconds
    if gap <= COVERAGE_WARN_GAP_SECONDS:
        return
    coverage = (transcribed_seconds / audio_seconds * 100) if audio_seconds > 0 else 0.0
    print(
        f"[xscribe] WARNING: transcript ends {format_duration(gap)} before audio end "
        f"({coverage:.0f}% covered) — likely ASR dropout or trailing silence",
        flush=True,
    )


def extract_words(result):
    """Pull word-level timestamps; fall back to segment text when words are missing."""
    words = []
    for segment in result["segments"]:
        segment_words = segment.get("words") or []
        if segment_words:
            for word in segment_words:
                text = word["word"].strip()
                if text:
                    words.append({"word": text, "start": word["start"], "end": word["end"]})
        else:
            text = segment.get("text", "").strip()
            if text:
                words.append({"word": text, "start": segment["start"], "end": segment["end"]})
    words.sort(key=lambda word: word["start"])
    return words


def wait_until_stable(path, poll_seconds=2.0, stable_checks=2):
    """Block until path's size stops changing, so we don't read a half-written file."""
    last_size = -1
    stable_count = 0
    while stable_count < stable_checks:
        time.sleep(poll_seconds)
        size = path.stat().st_size
        if size == last_size:
            stable_count += 1
        else:
            stable_count = 0
        last_size = size


def transcribe(audio_path, model, language=None):
    """Run local ASR with word-level timestamps. Returns list of word dicts {word,start,end}."""
    import mlx_whisper

    result = mlx_whisper.transcribe(
        str(audio_path),
        path_or_hf_repo=model,
        word_timestamps=True,
        language=language,
    )
    words = extract_words(result)
    return words


def run_transcribe_and_diarize(audio_path, args, pipeline):
    if args.parallel:
        with ThreadPoolExecutor(max_workers=2) as executor:
            words_future = executor.submit(timed_transcribe, audio_path, args.model, args.language)
            diarize_future = executor.submit(
                timed_diarize, audio_path, pipeline, args.min_speakers, args.max_speakers
            )
            words, transcribe_seconds = words_future.result()
            speaker_segments, diarize_seconds = diarize_future.result()
        return words, speaker_segments, transcribe_seconds, diarize_seconds

    words, transcribe_seconds = timed_transcribe(audio_path, args.model, args.language)
    speaker_segments, diarize_seconds = timed_diarize(
        audio_path, pipeline, args.min_speakers, args.max_speakers
    )
    return words, speaker_segments, transcribe_seconds, diarize_seconds


def timed_transcribe(audio_path, model, language):
    started = time.perf_counter()
    words = transcribe(audio_path, model, language)
    return words, time.perf_counter() - started


def timed_diarize(audio_path, pipeline, min_speakers, max_speakers):
    started = time.perf_counter()
    segments = diarize(audio_path, pipeline, min_speakers, max_speakers)
    return segments, time.perf_counter() - started


def load_diarization_pipeline(model, hf_token):
    """Load pyannote once; reuse across files."""
    import torch
    from pyannote.audio import Pipeline

    print("[xscribe] loading diarization model...", flush=True)
    pipeline = Pipeline.from_pretrained(model, token=hf_token)
    pipeline.embedding_batch_size = DIARIZATION_EMBEDDING_BATCH_SIZE
    pipeline.segmentation_batch_size = DIARIZATION_SEGMENTATION_BATCH_SIZE
    if torch.backends.mps.is_available():
        pipeline.to(torch.device("mps"))
    return pipeline


def diarize(audio_path, pipeline, min_speakers=None, max_speakers=None):
    """Run speaker diarization. Returns list of (start, end, speaker_label) sorted by start."""
    kwargs = {}
    if min_speakers is not None:
        kwargs["min_speakers"] = min_speakers
    if max_speakers is not None:
        kwargs["max_speakers"] = max_speakers

    output = pipeline(str(audio_path), **kwargs)
    annotation = (
        output.exclusive_speaker_diarization
        if hasattr(output, "speaker_diarization")
        else output
    )
    segments = [
        (turn.start, turn.end, speaker) for turn, _, speaker in annotation.itertracks(yield_label=True)
    ]
    segments.sort(key=lambda segment: segment[0])
    return segments


def assign_speaker(word, speaker_segments):
    """Pick the speaker segment whose span best covers a word's midpoint; fall back to nearest."""
    if not speaker_segments:
        return None
    midpoint = (word["start"] + word["end"]) / 2
    best_segment = None
    best_distance = None
    for start, end, speaker in speaker_segments:
        if start <= midpoint <= end:
            return speaker
        distance = start - midpoint if midpoint < start else midpoint - end
        if best_distance is None or distance < best_distance:
            best_distance = distance
            best_segment = speaker
    return best_segment


def group_into_turns(words, speaker_segments):
    """Attach a speaker to every word, then collapse consecutive same-speaker words into turns."""
    turns = []
    for word in words:
        speaker = assign_speaker(word, speaker_segments)
        if turns and turns[-1]["speaker"] == speaker:
            turns[-1]["end"] = word["end"]
            turns[-1]["text"] += " " + word["word"]
        else:
            turns.append({"speaker": speaker, "start": word["start"], "end": word["end"], "text": word["word"]})
    return turns


def label_speakers(turns):
    """Rename raw diarization labels (SPEAKER_00, ...) to Speaker 1, 2, ... by first appearance."""
    order = []
    for turn in turns:
        if turn["speaker"] not in order:
            order.append(turn["speaker"])
    names = {raw: f"Speaker {index + 1}" for index, raw in enumerate(order)}
    for turn in turns:
        turn["speaker"] = names.get(turn["speaker"], "Unknown")
    return turns


def format_timestamp(seconds):
    hours, remainder = divmod(int(seconds), 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def render_markdown(turns, title):
    lines = [f"# {title}", ""]
    for turn in turns:
        span = f"{format_timestamp(turn['start'])} - {format_timestamp(turn['end'])}"
        lines.append(f"**{turn['speaker']}** [{span}]")
        lines.append(turn["text"])
        lines.append("")
    return "\n".join(lines)


def display_path(path, root):
    try:
        return str(path.relative_to(root))
    except ValueError:
        return path.name


def process_file(audio_path, args, pipeline):
    label = display_path(audio_path, args.watch_dir)
    print(f"[xscribe] waiting for {label} to finish writing...", flush=True)
    wait_until_stable(audio_path)
    audio_seconds = audio_duration_seconds(audio_path)
    started_at = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
    print(
        f"[xscribe] processing {label} | audio {format_duration(audio_seconds)} | started {started_at}",
        flush=True,
    )
    wall_started = time.perf_counter()
    words, speaker_segments, transcribe_seconds, diarize_seconds = run_transcribe_and_diarize(
        audio_path, args, pipeline
    )
    wall_seconds = time.perf_counter() - wall_started
    transcribed_seconds = words_end_time(words)
    warn_coverage(audio_seconds, transcribed_seconds)
    turns = label_speakers(group_into_turns(words, speaker_segments))
    markdown = render_markdown(turns, audio_path.stem)
    output_path = audio_path.with_suffix(".md")
    output_path.write_text(markdown)
    log_completion(
        display_path(output_path, args.watch_dir),
        audio_seconds=audio_seconds,
        transcribed_seconds=transcribed_seconds,
        wall_seconds=wall_seconds,
        transcribe_seconds=transcribe_seconds,
        diarize_seconds=diarize_seconds,
        parallel=args.parallel,
    )


def needs_processing(audio_path):
    output_path = audio_path.with_suffix(".md")
    return not output_path.exists() or output_path.stat().st_mtime < audio_path.stat().st_mtime


def run_watch(args):
    from watchdog.events import FileSystemEventHandler
    from watchdog.observers import Observer

    watch_dir = args.watch_dir
    pipeline = load_diarization_pipeline(args.diarization_model, args.hf_token)

    def handle(audio_path):
        if audio_path.suffix.lower() != AUDIO_SUFFIX:
            return
        try:
            process_file(audio_path, args, pipeline)
        except Exception:
            print(f"[xscribe] FAILED on {display_path(audio_path, watch_dir)}:", flush=True)
            traceback.print_exc()

    class Handler(FileSystemEventHandler):
        def on_created(self, event):
            if not event.is_directory:
                handle(Path(event.src_path))

        def on_moved(self, event):
            if not event.is_directory:
                handle(Path(event.dest_path))

    for existing in sorted(watch_dir.rglob(f"*{AUDIO_SUFFIX}")):
        if needs_processing(existing):
            handle(existing)

    observer = Observer()
    observer.schedule(Handler(), str(watch_dir), recursive=True)
    observer.start()
    print(f"[xscribe] watching {watch_dir} recursively for {AUDIO_SUFFIX} files (ctrl-c to stop)", flush=True)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        observer.stop()
    observer.join()


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("watch_dir", type=Path, help="Folder to watch recursively for .m4a files")
    parser.add_argument("--model", default=DEFAULT_ASR_MODEL, help="mlx-whisper model repo")
    parser.add_argument("--diarization-model", default=DEFAULT_DIARIZATION_MODEL)
    parser.add_argument("--language", default=DEFAULT_LANGUAGE, help="Language code (default: en)")
    parser.add_argument("--min-speakers", type=int, default=None)
    parser.add_argument("--max-speakers", type=int, default=None)
    parser.add_argument(
        "--parallel",
        action="store_true",
        help="Run transcribe and diarize concurrently (faster; both use GPU)",
    )
    parser.add_argument("--hf-token", default=os.environ.get("HF_TOKEN"))
    args = parser.parse_args(argv)
    if not args.hf_token:
        parser.error("HF_TOKEN env var (or --hf-token) is required for pyannote diarization")
    if not args.watch_dir.is_dir():
        parser.error(f"{args.watch_dir} is not a directory")
    return args


if __name__ == "__main__":
    require_ffmpeg()
    run_watch(parse_args(sys.argv[1:]))
