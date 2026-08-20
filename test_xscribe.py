#!/usr/bin/env python3
"""Self-check for the merge/formatting logic. No models loaded, no audio needed. Run: python3 test_xscribe.py"""
from pathlib import Path

from xscribe import (
    assign_speaker,
    clips_for_transcription,
    drop_cross_stream_echoes,
    extract_words,
    format_duration,
    group_into_turns,
    is_hallucinated_filler,
    is_repetitive,
    label_speakers,
    merge_adjacent_turns,
    merge_speaker_segments,
    nearest_speaker,
    parse_stream_indexes,
    prefix_stream_speakers,
    ranges_missing_asr,
    render_markdown,
    format_timestamp,
    speaker_for_gap,
    turns_from_clips,
    uncovered_intervals,
    wav_decode_command,
    words_end_time,
)

SEGMENTS = [(0.0, 2.0, "A"), (2.0, 4.0, "B")]


def test_assign_speaker_inside_segment():
    assert assign_speaker({"start": 0.5, "end": 1.0}, SEGMENTS) == "A"
    assert assign_speaker({"start": 2.5, "end": 3.0}, SEGMENTS) == "B"


def test_assign_speaker_gap_uses_nearest_speaker():
    gappy = [(0.0, 1.0, "A"), (5.0, 6.0, "B")]
    assert assign_speaker({"start": 1.2, "end": 1.4}, gappy) == "A"
    assert assign_speaker({"start": 4.8, "end": 4.9}, gappy) == "B"


def test_nearest_speaker_prefers_closest_segment():
    segments = [(0.0, 1.0, "A"), (5.0, 6.0, "B")]
    assert nearest_speaker(1.1, 1.3, segments) == "A"
    assert nearest_speaker(4.9, 5.0, segments) == "B"
    assert nearest_speaker(0.5, 0.7, segments) == "A"
    assert nearest_speaker(0.0, 1.0, []) is None


def test_assign_speaker_no_segments():
    assert assign_speaker({"start": 0.0, "end": 1.0}, []) is None


def test_assign_speaker_picks_max_overlap_across_three_segments():
    segments = [(0.0, 1.0, "A"), (1.0, 2.0, "B"), (2.0, 10.0, "C")]
    assert assign_speaker({"start": 1.8, "end": 8.0}, segments) == "C"


def test_wav_decode_command_is_16khz_mono_pcm():
    cmd = wav_decode_command(Path("in.m4a"), Path("out.wav"))
    assert cmd[0] == "ffmpeg"
    assert "in.m4a" in cmd
    assert "out.wav" in cmd
    ar = cmd.index("-ar")
    ac = cmd.index("-ac")
    assert cmd[ar + 1] == "16000"
    assert cmd[ac + 1] == "1"
    assert "-vn" in cmd
    assert "pcm_s16le" in cmd
    assert any("dynaudnorm" in part for part in cmd)


def test_group_into_turns_collapses_same_speaker():
    words = [
        {"word": "hi", "start": 0.0, "end": 0.3},
        {"word": "there", "start": 0.3, "end": 0.6},
        {"word": "hello", "start": 2.1, "end": 2.5},
    ]
    turns = group_into_turns(words, SEGMENTS)
    assert len(turns) == 2
    assert turns[0]["text"] == "hi there"
    assert turns[0]["speaker"] == "A"
    assert turns[1]["text"] == "hello"
    assert turns[1]["speaker"] == "B"


def test_label_speakers_orders_by_first_appearance():
    turns = [{"speaker": "SPEAKER_01", "start": 0, "end": 1, "text": "x"},
             {"speaker": "SPEAKER_00", "start": 1, "end": 2, "text": "y"}]
    labeled = label_speakers(turns)
    assert labeled[0]["speaker"] == "Speaker 1"
    assert labeled[1]["speaker"] == "Speaker 2"


def test_format_duration():
    assert format_duration(45) == "45s"
    assert format_duration(125) == "2m05s"
    assert format_duration(3725) == "1h02m05s"


def test_extract_words_uses_segment_text_when_words_missing():
    result = {
        "segments": [
            {
                "start": 0.0,
                "end": 1.0,
                "text": "hello world",
                "words": [{"word": " hello", "start": 0.0, "end": 0.5}],
            },
            {"start": 2.0, "end": 3.0, "text": "missing words segment", "words": []},
        ]
    }
    words = extract_words(result)
    assert len(words) == 2
    assert words[0]["word"] == "hello"
    assert words[1]["word"] == "missing words segment"
    assert words_end_time(words) == 3.0


def test_format_timestamp():
    assert format_timestamp(0) == "00:00:00"
    assert format_timestamp(3661) == "01:01:01"


def test_render_markdown_contains_speaker_and_text():
    turns = [{"speaker": "Speaker 1", "start": 0.0, "end": 1.0, "text": "hi there"}]
    markdown = render_markdown(turns, "call")
    assert "# call" in markdown
    assert "**Speaker 1** [00:00:00 - 00:00:01]" in markdown
    assert "hi there" in markdown


def test_merge_speaker_segments_joins_same_speaker_across_small_gap():
    segments = [(0.0, 1.0, "A"), (1.2, 2.0, "A"), (2.0, 3.0, "B")]
    assert merge_speaker_segments(segments, gap=0.5) == [(0.0, 2.0, "A"), (2.0, 3.0, "B")]


def test_merge_speaker_segments_does_not_join_different_speakers():
    segments = [(0.0, 1.0, "A"), (1.1, 2.0, "B")]
    assert merge_speaker_segments(segments, gap=0.5) == segments


def test_turns_from_clips_keep_clip_speaker_even_when_word_times_are_wrong():
    segments = [(0.0, 2.0, "A"), (2.0, 6.0, "B")]

    def transcribe_clip(start, end):
        if start >= 2.0:
            return [{"word": "from-b", "start": 0.1, "end": 0.4}]
        return [{"word": "from-a", "start": 0.0, "end": 0.2}]

    turns = turns_from_clips(segments, transcribe_clip)
    assert [turn["speaker"] for turn in turns] == ["A", "B"]
    assert turns[1]["text"] == "from-b"
    assert turns[1]["start"] == 2.0
    assert turns[1]["end"] == 6.0


def test_turns_from_clips_omits_empty_transcripts():
    segments = [(0.0, 2.0, "A"), (2.0, 6.0, "B")]

    def transcribe_clip(start, end):
        if start >= 2.0:
            return []
        return [{"word": "hello", "start": 0.0, "end": 0.3}]

    turns = turns_from_clips(segments, transcribe_clip)
    assert [turn["speaker"] for turn in turns] == ["A"]
    assert turns[0]["text"] == "hello"


def test_uncovered_intervals_finds_hole_between_turns():
    segments = [(551.0, 555.0, "A"), (582.0, 583.0, "B")]
    gaps = uncovered_intervals(segments, audio_end=600.0, min_gap=0.15)
    assert (555.0, 582.0) in gaps


def test_speaker_for_gap_prefers_the_following_speaker():
    segments = [(551.0, 555.0, "A"), (582.0, 583.0, "B")]
    assert speaker_for_gap(555.0, 582.0, segments) == "B"


def test_clips_for_transcription_keeps_gap_fill_separate_from_real_turns():
    segments = [
        (551.0, 555.0, "A"),
        (582.0, 583.0, "B"),
        (590.0, 591.0, "B"),
        (594.0, 595.0, "B"),
        (595.0, 614.0, "A"),
    ]
    clips = clips_for_transcription(segments, audio_end=614.0)
    assert (555.0, 582.0, "B") in clips
    assert (555.0, 595.0, "B") not in clips


def test_is_repetitive_detects_whisper_loop():
    text = " ".join(["natural"] * 80 + ["Yeah,", "way", "easier."])
    assert is_repetitive(text)


def test_is_repetitive_allows_normal_speech():
    assert not is_repetitive(
        "No, it's easier for me to configure integration accounts as well"
    )


def test_extract_words_drops_repetitive_segment():
    result = {
        "segments": [
            {
                "start": 0.0,
                "end": 30.0,
                "text": " ".join(["natural"] * 40),
                "words": [{"word": "natural", "start": 0.0, "end": 0.2}] * 40,
            },
            {
                "start": 30.0,
                "end": 32.0,
                "text": "Yeah, way easier.",
                "words": [
                    {"word": "Yeah,", "start": 30.0, "end": 30.3},
                    {"word": "way", "start": 30.3, "end": 30.5},
                    {"word": "easier.", "start": 30.5, "end": 32.0},
                ],
            },
        ]
    }
    words = extract_words(result)
    assert [word["word"] for word in words] == ["Yeah,", "way", "easier."]


def test_turns_from_clips_omits_repetitive_transcripts():
    segments = [(0.0, 40.0, "B")]

    def transcribe_clip(start, end):
        return [{"word": "natural", "start": i * 0.3, "end": i * 0.3 + 0.2} for i in range(40)]

    assert turns_from_clips(segments, transcribe_clip) == []


def test_diarization_annotation_prefers_full_tracks_over_exclusive():
    from types import SimpleNamespace

    from xscribe import diarization_annotation

    output = SimpleNamespace(
        speaker_diarization="full",
        exclusive_speaker_diarization="exclusive",
    )
    assert diarization_annotation(output) == "full"


def test_ranges_missing_asr_finds_untranscribed_hole():
    clips = [(555.0, 582.0, "B")]
    words = [{"word": "Yes", "start": 582.0, "end": 583.0}]
    assert ranges_missing_asr(clips, words) == [(555.0, 582.0, "B")]


def test_merge_adjacent_turns_joins_same_speaker():
    turns = [
        {"speaker": "B", "start": 555.0, "end": 582.0, "text": "the paragraph"},
        {"speaker": "B", "start": 582.0, "end": 583.0, "text": "Yes."},
        {"speaker": "A", "start": 595.0, "end": 614.0, "text": "No, it's easier"},
    ]
    merged = merge_adjacent_turns(turns, gap=1.0)
    assert len(merged) == 2
    assert merged[0]["text"] == "the paragraph Yes."
    assert merged[0]["end"] == 583.0
    assert merged[1]["speaker"] == "A"


def test_parse_stream_indexes():
    assert parse_stream_indexes("0\n1\n") == [0, 1]
    assert parse_stream_indexes("0,\n1,\n") == [0, 1]
    assert parse_stream_indexes("") == []


def test_wav_decode_command_maps_requested_stream():
    cmd = wav_decode_command(Path("in.m4a"), Path("out.wav"), stream_index=1)
    assert "-map" in cmd
    assert cmd[cmd.index("-map") + 1] == "0:a:1"
    assert "-map" not in wav_decode_command(Path("in.m4a"), Path("out.wav"))


def test_is_hallucinated_filler():
    assert is_hallucinated_filler("Thank you.")
    assert is_hallucinated_filler("Thank you. Thank you.")
    assert is_hallucinated_filler("Thanks for watching!")
    assert not is_hallucinated_filler("Thank you. Right. Okay.")
    assert not is_hallucinated_filler("No, I agree.")
    assert not is_hallucinated_filler("")


def test_turns_from_clips_omits_hallucinated_filler():
    segments = [(0.0, 5.0, "B")]

    def transcribe_clip(start, end):
        return [
            {"word": "Thank", "start": 0.0, "end": 0.2},
            {"word": "you.", "start": 0.2, "end": 0.4},
            {"word": "Thank", "start": 1.0, "end": 1.2},
            {"word": "you.", "start": 1.2, "end": 1.4},
        ]

    assert turns_from_clips(segments, transcribe_clip) == []


def test_prefix_stream_speakers_namespaces_labels():
    turns = [{"speaker": "SPEAKER_00", "start": 0.0, "end": 1.0, "text": "x"}]
    assert prefix_stream_speakers(turns, 1)[0]["speaker"] == "s1:SPEAKER_00"


def test_drop_cross_stream_echoes_removes_mic_bleed():
    # Stream 0 is a call mix: loud remote speaker + a faint copy of the local mic.
    # Stream 1 is the dedicated local mic. The faint copy overlaps the mic speaker in
    # time, so it gets dropped; the two real speakers survive.
    turns = [
        {"speaker": "s0:SPEAKER_00", "start": 0.0, "end": 60.0, "text": "remote talking"},
        {"speaker": "s0:SPEAKER_01", "start": 61.0, "end": 64.0, "text": "thank you"},
        {"speaker": "s0:SPEAKER_01", "start": 90.0, "end": 92.0, "text": "okay"},
        {"speaker": "s1:SPEAKER_00", "start": 60.5, "end": 75.0, "text": "local answering"},
        {"speaker": "s1:SPEAKER_00", "start": 89.0, "end": 95.0, "text": "local again"},
    ]
    kept, dropped = drop_cross_stream_echoes(turns)
    assert dropped == {"s0:SPEAKER_01"}
    kept_speakers = {turn["speaker"] for turn in kept}
    assert kept_speakers == {"s0:SPEAKER_00", "s1:SPEAKER_00"}


def test_drop_cross_stream_echoes_keeps_distinct_speakers():
    turns = [
        {"speaker": "s0:SPEAKER_00", "start": 0.0, "end": 60.0, "text": "remote"},
        {"speaker": "s1:SPEAKER_00", "start": 70.0, "end": 120.0, "text": "local"},
    ]
    kept, dropped = drop_cross_stream_echoes(turns)
    assert dropped == set()
    assert len(kept) == 2


def test_drop_cross_stream_echoes_ignores_same_stream_overlap():
    turns = [
        {"speaker": "s0:SPEAKER_00", "start": 0.0, "end": 60.0, "text": "one"},
        {"speaker": "s0:SPEAKER_01", "start": 10.0, "end": 20.0, "text": "interjecting"},
    ]
    kept, dropped = drop_cross_stream_echoes(turns)
    assert dropped == set()
    assert len(kept) == 2


def test_normalize_clip_boosts_quiet_audio():
    import numpy as np

    from xscribe import normalize_clip

    quiet = np.full(1600, 0.001, dtype=np.float32)
    boosted = normalize_clip(quiet)
    assert boosted.max() > quiet.max()
    loud = np.full(1600, 0.5, dtype=np.float32)
    assert normalize_clip(loud) is loud
    assert len(normalize_clip(np.array([], dtype=np.float32))) == 0


if __name__ == "__main__":
    tests = [value for name, value in list(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    print(f"{len(tests)} passed")
