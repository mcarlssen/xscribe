#!/usr/bin/env python3
"""Self-check for the merge/formatting logic. No models loaded, no audio needed. Run: python3 test_xscribe.py"""
from xscribe import (
    assign_speaker,
    extract_words,
    format_duration,
    group_into_turns,
    label_speakers,
    render_markdown,
    format_timestamp,
    words_end_time,
)

SEGMENTS = [(0.0, 2.0, "A"), (2.0, 4.0, "B")]


def test_assign_speaker_inside_segment():
    assert assign_speaker({"start": 0.5, "end": 1.0}, SEGMENTS) == "A"
    assert assign_speaker({"start": 2.5, "end": 3.0}, SEGMENTS) == "B"


def test_assign_speaker_gap_falls_back_to_nearest():
    gappy = [(0.0, 1.0, "A"), (5.0, 6.0, "B")]
    assert assign_speaker({"start": 1.2, "end": 1.4}, gappy) == "A"
    assert assign_speaker({"start": 4.8, "end": 4.9}, gappy) == "B"


def test_assign_speaker_no_segments():
    assert assign_speaker({"start": 0.0, "end": 1.0}, []) is None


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


if __name__ == "__main__":
    tests = [value for name, value in list(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    print(f"{len(tests)} passed")
