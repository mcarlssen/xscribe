#!/usr/bin/env python3
"""Watch a folder (recursively) for .m4a recordings and drop a diarized transcript (.md) next to each one.

Pipeline: every audio stream in the file is decoded to its own 16 kHz wav; each stream runs
pyannote -> full-file mlx-whisper -> assign speakers -> clip-fill diarized ranges with no ASR
coverage. Turns from all streams are merged by time. Recorders that capture each side of a call
as its own stream get one clean transcript per side. Audio is decoded at native levels (no
loudness normalization: boosting long silences makes both pyannote and Whisper hallucinate);
quiet clips are boosted individually before clip ASR instead. Diarization holes are only
clip-filled on single-stream files — on multi-stream files a hole in one stream is just the
other person talking. Words in diarization holes go to the nearest speaker. Hallucinated loops
and filler ("Thank you." on silence) are dropped. Fully local/offline after weights are cached.
Apple Silicon only (MLX).
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from collections import Counter
from datetime import datetime
from pathlib import Path

DEFAULT_ASR_MODEL = "mlx-community/whisper-large-v3-mlx"
DEFAULT_DIARIZATION_MODEL = "pyannote-community/speaker-diarization-community-1"
DEFAULT_LANGUAGE = "en"
DIARIZATION_EMBEDDING_BATCH_SIZE = 32
DIARIZATION_SEGMENTATION_BATCH_SIZE = 32
COVERAGE_WARN_GAP_SECONDS = 30
AUDIO_SUFFIX = ".m4a"
WAV_SAMPLE_RATE = 16000
CLIP_MERGE_GAP_SECONDS = 0.5
MIN_CLIP_SECONDS = 0.15
SILENCE_RMS = 0.005
MISSING_ASR_MIN_SECONDS = 2.0
MISSING_ASR_COVERAGE_RATIO = 0.25
TURN_MERGE_GAP_SECONDS = 1.0
TURN_SPLIT_GAP_SECONDS = 1.5
OVERSPLIT_TIGHT_GAP_SECONDS = 0.4
OVERSPLIT_MIN_EVENTS = 3
OVERSPLIT_MIN_RATIO = 0.4
OVERSPLIT_MAX_OVERLAP_RATIO = 0.15
NO_SPEECH_THRESHOLD = 0.4
CLIP_TARGET_RMS = 0.03
CLIP_MAX_GAIN = 8.0
CLIP_WORD_GAP_SECONDS = 1.0

# Whisper's stock hallucinations on silence/noise. A clip-fill turn made only of these is noise.
HALLUCINATION_PHRASES = {
    "thank you",
    "thanks",
    "thank you very much",
    "thanks for watching",
    "thank you for watching",
    "thank you so much for watching",
    "please subscribe",
    "subscribe",
    "bye",
    "bye-bye",
    "you",
}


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


def is_repetitive(text, min_words=8, ratio=0.4):
    """True when one token dominates — typical Whisper silence/overlap hallucination."""
    words = [token.strip(".,!?;:\"'").lower() for token in text.split() if token.strip()]
    if len(words) < min_words:
        return False
    _word, count = Counter(words).most_common(1)[0]
    return count / len(words) >= ratio


def extract_words(result):
    """Pull word-level timestamps; fall back to segment text when words are missing."""
    words = []
    for segment in result["segments"]:
        if is_repetitive(segment.get("text", "")):
            continue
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


def parse_stream_indexes(ffprobe_output):
    indexes = []
    for line in ffprobe_output.splitlines():
        token = line.strip().rstrip(",")
        if token:
            indexes.append(int(token))
    return indexes


def count_audio_streams(audio_path):
    """Number of audio streams in the container. Recorders that capture the call mix and the
    microphone as separate streams (not channels) need every stream transcribed, or one side
    of the conversation is silently dropped by ffmpeg's default stream selection."""
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a",
            "-show_entries",
            "stream=index",
            "-of",
            "csv=p=0",
            str(audio_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return max(1, len(parse_stream_indexes(result.stdout)))


def wav_decode_command(audio_path, wav_path, stream_index=None):
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(audio_path),
    ]
    if stream_index is not None:
        command += ["-map", f"0:a:{stream_index}"]
    # No loudness normalization here: dynaudnorm boosts long silences into audible noise,
    # which makes pyannote emit phantom segments and Whisper hallucinate filler over them.
    # Quiet clips are boosted individually (normalize_clip) right before clip ASR instead.
    return command + [
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        str(wav_path),
    ]


def decode_to_wav(audio_path, wav_path, stream_index=None):
    """Decode to 16 kHz mono PCM so ASR and diarization share one clock."""
    subprocess.run(wav_decode_command(audio_path, wav_path, stream_index), check=True)


def transcribe(audio, model, language=None):
    """Run local ASR with word-level timestamps. `audio` is a path or 16 kHz float32 mono array."""
    import mlx_whisper

    result = mlx_whisper.transcribe(
        audio,
        path_or_hf_repo=model,
        word_timestamps=True,
        language=language,
        condition_on_previous_text=False,
        no_speech_threshold=NO_SPEECH_THRESHOLD,
        hallucination_silence_threshold=0.5,
    )
    return extract_words(result)


def load_wav_f32(path):
    """Load the 16 kHz mono PCM wav produced by decode_to_wav."""
    import wave

    import numpy as np

    with wave.open(str(path), "rb") as wf:
        if wf.getnchannels() != 1 or wf.getsampwidth() != 2 or wf.getframerate() != WAV_SAMPLE_RATE:
            raise ValueError(f"{path} is not 16 kHz 16-bit mono PCM")
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
    return pcm.astype(np.float32) / 32768.0


def slice_audio(audio, start, end):
    start_i = max(0, int(round(start * WAV_SAMPLE_RATE)))
    end_i = min(len(audio), max(start_i + 1, int(round(end * WAV_SAMPLE_RATE))))
    return audio[start_i:end_i]


def merge_speaker_segments(segments, gap=CLIP_MERGE_GAP_SECONDS):
    """Collapse consecutive same-speaker segments separated by at most `gap` seconds."""
    if not segments:
        return []
    merged = [list(segments[0])]
    for start, end, speaker in segments[1:]:
        prev_start, prev_end, prev_speaker = merged[-1]
        if speaker == prev_speaker and start - prev_end <= gap:
            merged[-1][1] = max(prev_end, end)
        else:
            merged.append([start, end, speaker])
    return [(start, end, speaker) for start, end, speaker in merged]


def merge_time_ranges(ranges):
    if not ranges:
        return []
    ordered = sorted(ranges)
    merged = [list(ordered[0])]
    for start, end in ordered[1:]:
        if start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(start, end) for start, end in merged]


def uncovered_intervals(segments, audio_end=None, min_gap=MIN_CLIP_SECONDS):
    """Internal holes in the union of diarization segments. Leading/trailing silence is left alone."""
    del audio_end
    covered = merge_time_ranges((start, end) for start, end, _speaker in segments)
    gaps = []
    for (_start, prev_end), (next_start, _end) in zip(covered, covered[1:]):
        if next_start - prev_end >= min_gap:
            gaps.append((prev_end, next_start))
    return gaps


def speaker_for_gap(start, end, segments):
    """Attribute a diarization hole to the speaker who talks next, else the previous one."""
    previous = None
    for seg_start, seg_end, speaker in segments:
        if seg_end <= start:
            previous = speaker
        elif seg_start >= end:
            return speaker
    return previous


def speaker_ranges_overlap_seconds(ranges_a, ranges_b):
    total = 0.0
    for start_a, end_a in ranges_a:
        for start_b, end_b in ranges_b:
            overlap = min(end_a, end_b) - max(start_a, start_b)
            if overlap > 0:
                total += overlap
    return total


def merge_oversplit_speakers(
    segments,
    tight_gap=OVERSPLIT_TIGHT_GAP_SECONDS,
    min_events=OVERSPLIT_MIN_EVENTS,
    min_ratio=OVERSPLIT_MIN_RATIO,
    max_overlap_ratio=OVERSPLIT_MAX_OVERLAP_RATIO,
):
    """Collapse diarization clusters that are one voice split in two.

    On a stream that carries one side of a call, pyannote sometimes splits a single
    voice into two clusters (full sentences vs. backchannels), producing phantom extra
    speakers whose turns stitch mid-sentence. Signature of one split voice: the two
    clusters repeatedly hand off with near-zero gap (a person can't hand off to
    themselves with a pause of exactly nothing over and over unless it's one voice cut
    apart), and they almost never actually overlap (a voice can't overlap itself).
    Real distinct speakers pause between exchanges and do sometimes talk over each
    other. Only used on multi-stream files, where one-voice-per-stream is the norm."""
    if not segments:
        return segments
    ordered = sorted(segments, key=lambda segment: segment[0])
    transitions = Counter()
    tight = Counter()
    for (a_start, a_end, a_spk), (b_start, b_end, b_spk) in zip(ordered, ordered[1:]):
        if a_spk == b_spk:
            continue
        pair = frozenset((a_spk, b_spk))
        transitions[pair] += 1
        if abs(b_start - a_end) <= tight_gap:
            tight[pair] += 1
    ranges = {}
    totals = {}
    for start, end, speaker in ordered:
        ranges.setdefault(speaker, []).append((start, end))
    ranges = {speaker: merge_time_ranges(r) for speaker, r in ranges.items()}
    totals = {
        speaker: sum(end - start for start, end in r) for speaker, r in ranges.items()
    }

    parent = {speaker: speaker for speaker in ranges}

    def find(speaker):
        while parent[speaker] != speaker:
            parent[speaker] = parent[parent[speaker]]
            speaker = parent[speaker]
        return speaker

    for pair, tight_count in tight.items():
        if tight_count < min_events or tight_count / transitions[pair] < min_ratio:
            continue
        speaker_a, speaker_b = tuple(pair)
        smaller = min(totals[speaker_a], totals[speaker_b])
        overlap = speaker_ranges_overlap_seconds(ranges[speaker_a], ranges[speaker_b])
        if smaller <= 0 or overlap / smaller > max_overlap_ratio:
            continue
        root_a, root_b = find(speaker_a), find(speaker_b)
        if root_a != root_b:
            keeper, absorbed = sorted((root_a, root_b), key=lambda s: totals[s], reverse=True)
            parent[absorbed] = keeper

    merged = [(start, end, find(speaker)) for start, end, speaker in ordered]
    renamed = {speaker for speaker in ranges if find(speaker) != speaker}
    if renamed:
        print(
            f"[xscribe] merged over-split speaker cluster(s): "
            + ", ".join(f"{speaker}->{find(speaker)}" for speaker in sorted(renamed)),
            flush=True,
        )
    return merged


def nearest_speaker(start, end, segments):
    """Speaker of the segment closest in time. Words that fall in a diarization hole belong to
    whoever spoke closest to them, not automatically to the next speaker — the old next-speaker
    rule dragged the tail of one speaker's sentence onto the other speaker."""
    best_speaker = None
    best_distance = None
    for seg_start, seg_end, speaker in segments:
        if seg_end <= start:
            distance = start - seg_end
        elif seg_start >= end:
            distance = seg_start - end
        else:
            distance = 0.0
        if best_distance is None or distance < best_distance:
            best_distance = distance
            best_speaker = speaker
    return best_speaker


def clips_for_transcription(segments, audio_end=None, fill_gaps=True):
    """Diarization clips, plus internal holes as separate clips (not merged into real turns).

    fill_gaps=False for multi-stream files: a diarization hole in one stream is just the
    other person talking on their own stream, not missed speech — transcribing it boosts
    near-silence and hallucinates filler attributed to the wrong speaker."""
    diarized = merge_speaker_segments(segments)
    gap_clips = []
    if fill_gaps:
        for gap_start, gap_end in uncovered_intervals(segments, audio_end=audio_end):
            speaker = speaker_for_gap(gap_start, gap_end, segments)
            if speaker is None:
                continue
            gap_clips.append((gap_start, gap_end, speaker))
    clips = diarized + gap_clips
    clips.sort(key=lambda item: (item[0], item[1]))
    return clips


def is_hallucinated_filler(text):
    """True when the text is nothing but Whisper's stock silence hallucinations."""
    import re

    phrases = [phrase.strip().lower() for phrase in re.split(r"[.!?,;:]+", text) if phrase.strip()]
    return bool(phrases) and all(phrase in HALLUCINATION_PHRASES for phrase in phrases)


def split_words_at_pauses(words, gap=CLIP_WORD_GAP_SECONDS):
    """Split a word list into runs separated by pauses longer than `gap`."""
    runs = []
    for word in words:
        if runs and word["start"] - runs[-1][-1]["end"] <= gap:
            runs[-1].append(word)
        else:
            runs.append([word])
    return runs


def turns_from_clips(segments, transcribe_clip, min_seconds=MIN_CLIP_SECONDS):
    """Build turns from per-clip transcripts. Speaker comes from the clip; timestamps come from
    the words (offset to file time), split at pauses — otherwise sparse speech in a long clip
    becomes one turn falsely spanning the whole clip."""
    turns = []
    for start, end, speaker in segments:
        if end - start < min_seconds:
            continue
        words = [word for word in transcribe_clip(start, end) if word.get("word", "").strip()]
        for run in split_words_at_pauses(words):
            text = " ".join(word["word"] for word in run)
            if not text or is_repetitive(text) or is_hallucinated_filler(text):
                continue
            run_start = min(start + word["start"] for word in run)
            run_end = max(start + word["end"] for word in run)
            turns.append(
                {
                    "speaker": speaker,
                    "start": min(max(start, run_start), end),
                    "end": min(max(run_start, run_end), end + CLIP_WORD_GAP_SECONDS),
                    "text": text,
                }
            )
    return turns


def word_coverage_seconds(start, end, words):
    covered = 0.0
    for word in words:
        overlap = min(end, word["end"]) - max(start, word["start"])
        if overlap > 0:
            covered += overlap
    return covered


def ranges_missing_asr(
    clips,
    words,
    min_seconds=MISSING_ASR_MIN_SECONDS,
    min_ratio=MISSING_ASR_COVERAGE_RATIO,
):
    """Clips whose time span has little or no full-file ASR coverage."""
    missing = []
    for start, end, speaker in clips:
        duration = end - start
        if duration < min_seconds:
            continue
        if word_coverage_seconds(start, end, words) / duration < min_ratio:
            missing.append((start, end, speaker))
    return missing


def merge_adjacent_turns(turns, gap=TURN_MERGE_GAP_SECONDS):
    if not turns:
        return []
    merged = [dict(turns[0])]
    for turn in turns[1:]:
        prev = merged[-1]
        if turn["speaker"] == prev["speaker"] and turn["start"] - prev["end"] <= gap:
            prev["end"] = max(prev["end"], turn["end"])
            prev["text"] = f"{prev['text']} {turn['text']}".strip()
        else:
            merged.append(dict(turn))
    return merged


def is_silent(clip, rms_threshold=SILENCE_RMS):
    import numpy as np

    if len(clip) == 0:
        return True
    return float(np.sqrt(np.mean(np.square(clip)))) < rms_threshold


def normalize_clip(clip, target_rms=CLIP_TARGET_RMS, max_gain=CLIP_MAX_GAIN):
    """Boost quiet clips toward a usable level before ASR; never attenuate."""
    import numpy as np

    if len(clip) == 0:
        return clip
    rms = float(np.sqrt(np.mean(np.square(clip))))
    if rms <= 0:
        return clip
    gain = min(max_gain, target_rms / rms)
    if gain <= 1.0:
        return clip
    return np.clip(clip * gain, -1.0, 1.0)


def log_diarization(segments):
    totals = {}
    for start, end, speaker in segments:
        totals[speaker] = totals.get(speaker, 0.0) + (end - start)
    if not totals:
        print("[xscribe] diarization found no speaker segments", flush=True)
        return
    parts = [
        f"{speaker} {format_duration(duration)}"
        for speaker, duration in sorted(totals.items(), key=lambda item: item[1], reverse=True)
    ]
    print(
        f"[xscribe] diarization {len(segments)} segments | " + ", ".join(parts),
        flush=True,
    )


def run_transcribe_and_diarize(audio_path, args, pipeline, fill_gaps=True, merge_oversplit=False):
    if args.parallel:
        print(
            "[xscribe] --parallel ignored: full-file ASR runs after diarization",
            flush=True,
        )
    speaker_segments, diarize_seconds = timed_diarize(
        audio_path, pipeline, args.min_speakers, args.max_speakers
    )
    if merge_oversplit:
        speaker_segments = merge_oversplit_speakers(speaker_segments)
    log_diarization(speaker_segments)
    transcribe_started = time.perf_counter()
    audio = load_wav_f32(audio_path)
    words = transcribe(audio, args.model, args.language)

    def transcribe_clip(start, end):
        clip = slice_audio(audio, start, end)
        if len(clip) == 0 or is_silent(clip):
            return []
        return transcribe(normalize_clip(clip), args.model, args.language)

    turns = group_into_turns(words, speaker_segments)
    missing = ranges_missing_asr(
        clips_for_transcription(speaker_segments, fill_gaps=fill_gaps), words
    )
    if missing:
        print(
            f"[xscribe] clip-filling {len(missing)} ranges with little ASR coverage "
            f"({format_duration(sum(end - start for start, end, _speaker in missing))})",
            flush=True,
        )
        turns.extend(turns_from_clips(missing, transcribe_clip))
    turns.sort(key=lambda turn: (turn["start"], turn["end"]))
    turns = merge_adjacent_turns(turns)
    transcribe_seconds = time.perf_counter() - transcribe_started
    return turns, speaker_segments, transcribe_seconds, diarize_seconds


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


def diarization_annotation(output):
    """Prefer full speaker tracks over exclusive mode, which drops overlapping speech."""
    if hasattr(output, "speaker_diarization"):
        return output.speaker_diarization
    if hasattr(output, "exclusive_speaker_diarization"):
        return output.exclusive_speaker_diarization
    return output


def diarize(audio_path, pipeline, min_speakers=None, max_speakers=None):
    """Run speaker diarization. Returns list of (start, end, speaker_label) sorted by start."""
    kwargs = {}
    if min_speakers is not None:
        kwargs["min_speakers"] = min_speakers
    if max_speakers is not None:
        kwargs["max_speakers"] = max_speakers

    output = pipeline(str(audio_path), **kwargs)
    annotation = diarization_annotation(output)
    segments = [
        (turn.start, turn.end, speaker) for turn, _, speaker in annotation.itertracks(yield_label=True)
    ]
    segments.sort(key=lambda segment: segment[0])
    return segments


def assign_word_segment(word, speaker_segments):
    """Index of the max-overlap diarization segment; for words in a hole, the nearest one."""
    if not speaker_segments:
        return None
    word_start = word["start"]
    word_end = word["end"]
    best_index = None
    best_overlap = 0.0
    for index, (start, end, _speaker) in enumerate(speaker_segments):
        overlap = min(end, word_end) - max(start, word_start)
        if overlap > best_overlap:
            best_overlap = overlap
            best_index = index
    if best_index is not None:
        return best_index
    best_distance = None
    for index, (start, end, _speaker) in enumerate(speaker_segments):
        if end <= word_start:
            distance = word_start - end
        elif start >= word_end:
            distance = start - word_end
        else:
            distance = 0.0
        if best_distance is None or distance < best_distance:
            best_distance = distance
            best_index = index
    return best_index


def assign_speaker(word, speaker_segments):
    """Assign by max time overlap; holes go to the nearest speaker in time."""
    index = assign_word_segment(word, speaker_segments)
    return None if index is None else speaker_segments[index][2]


def group_into_turns(words, speaker_segments, split_gap=TURN_SPLIT_GAP_SECONDS):
    """Attach a speaker to every word, then collapse consecutive same-speaker words into turns.
    A new turn starts on a speaker change, a pause longer than `split_gap`, or a jump between
    diarization segments separated by more than `split_gap`. The segment check matters because
    Whisper packs sparse backchannels into one segment with compressed word timestamps — the
    word gaps look tiny while pyannote's segment times show the real minutes-long pauses.
    Without it (and without the pause check) a stream with a single speaker collapses into one
    turn spanning the whole file, and turns from other streams can't interleave with it."""
    turns = []
    previous_index = None
    for word in words:
        index = assign_word_segment(word, speaker_segments)
        speaker = None if index is None else speaker_segments[index][2]
        continues = (
            bool(turns)
            and turns[-1]["speaker"] == speaker
            and word["start"] - turns[-1]["end"] <= split_gap
        )
        if continues and index is not None and previous_index is not None and index != previous_index:
            segment_gap = speaker_segments[index][0] - speaker_segments[previous_index][1]
            if segment_gap > split_gap:
                continues = False
        if continues:
            turns[-1]["end"] = word["end"]
            turns[-1]["text"] += " " + word["word"]
        else:
            turns.append({"speaker": speaker, "start": word["start"], "end": word["end"], "text": word["word"]})
        previous_index = index
    return turns


def prefix_stream_speakers(turns, stream_index):
    """Namespace diarization labels per stream so SPEAKER_00 from two streams never collides."""
    for turn in turns:
        turn["speaker"] = f"s{stream_index}:{turn['speaker']}"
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
    stream_count = count_audio_streams(audio_path)
    wav_paths = []
    try:
        for stream_index in range(stream_count):
            fd, wav_name = tempfile.mkstemp(suffix=f".s{stream_index}.wav")
            os.close(fd)
            wav_path = Path(wav_name)
            wav_paths.append(wav_path)
            decode_to_wav(audio_path, wav_path, stream_index)
        _process_decoded(audio_path, wav_paths, label, args, pipeline)
    finally:
        for wav_path in wav_paths:
            wav_path.unlink(missing_ok=True)


def _process_decoded(audio_path, wav_paths, label, args, pipeline):
    audio_seconds = max(audio_duration_seconds(wav_path) for wav_path in wav_paths)
    started_at = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
    streams_note = f" | {len(wav_paths)} audio streams" if len(wav_paths) > 1 else ""
    print(
        f"[xscribe] processing {label} | audio {format_duration(audio_seconds)}"
        f"{streams_note} | started {started_at}",
        flush=True,
    )
    wall_started = time.perf_counter()
    turns = []
    transcribe_seconds = 0.0
    diarize_seconds = 0.0
    for stream_index, wav_path in enumerate(wav_paths):
        if len(wav_paths) > 1:
            print(f"[xscribe] stream {stream_index + 1}/{len(wav_paths)}...", flush=True)
        stream_turns, _, stream_transcribe, stream_diarize = run_transcribe_and_diarize(
            wav_path,
            args,
            pipeline,
            fill_gaps=len(wav_paths) == 1,
            merge_oversplit=len(wav_paths) > 1,
        )
        transcribe_seconds += stream_transcribe
        diarize_seconds += stream_diarize
        turns.extend(prefix_stream_speakers(stream_turns, stream_index))
    if len(wav_paths) > 1:
        turns.sort(key=lambda turn: (turn["start"], turn["end"]))
        turns = merge_adjacent_turns(turns)
    wall_seconds = time.perf_counter() - wall_started
    transcribed_seconds = words_end_time(turns)
    warn_coverage(audio_seconds, transcribed_seconds)
    turns = label_speakers(turns)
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
        parallel=False,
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
        help="Ignored; speaker clips are transcribed after diarization",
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
