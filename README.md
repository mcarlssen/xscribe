# xscribe

Local, offline meeting transcription for **Apple Silicon Macs**. Watches a folder recursively for
`.m4a` recordings, transcribes speech with [mlx-whisper](https://github.com/ml-explore/mlx-examples/tree/main/whisper),
identifies speakers with [pyannote.audio](https://github.com/pyannote/pyannote-audio), and writes a
markdown transcript next to each audio file.

After model weights are cached, processing runs fully offline.

## Requirements

| Requirement | Notes |
|-------------|-------|
| **macOS, Apple Silicon** | Uses MLX (Metal) for ASR and MPS for diarization |
| **Python 3.10+** | Tested with 3.14 |
| **ffmpeg + ffprobe** | `brew install ffmpeg` — decodes `.m4a` and reports duration |
| **Hugging Face account** | Free; needed once to download gated diarization models |
| **~4–6 GB disk** | Whisper medium + pyannote weights (downloaded on first run) |

## Install

```bash
cd ~/github/xscribe
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Hugging Face (diarization)

Diarization models are gated. Do this once:

1. Create a free account at [huggingface.co](https://huggingface.co).
2. Accept the model terms:
   - [pyannote-community/speaker-diarization-community-1](https://huggingface.co/pyannote-community/speaker-diarization-community-1)
   - [pyannote/segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0) (if prompted)
3. Create a **read** token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens).
4. Export it in your shell (or add to `~/.zshrc` / your launchd wrapper):

```bash
export HF_TOKEN=hf_...
```

Do not commit the token. `.env` is gitignored.

## Usage

```bash
source .venv/bin/activate
export HF_TOKEN=hf_...   # if not already set

python3 xscribe.py ~/path/to/recordings
```

Point `watch_dir` at any folder. xscribe scans **all subfolders** for `.m4a` files.

On startup it processes any existing recordings that lack a transcript (or whose `.m4a` is newer
than the `.md`). It then watches for new or moved files until you press Ctrl-C.

### Example with options

```bash
python3 xscribe.py "/Users/mike/Library/Application Support/Blackbox/Recordings" \
  --model mlx-community/whisper-large-v3-turbo \
  --min-speakers 2 \
  --max-speakers 4 \
  --parallel
```

## Output

For each `path/to/meeting.m4a`, xscribe writes `path/to/meeting.md` in the same directory.

Example:

```markdown
# meeting

**Speaker 1** [00:00:05 - 00:01:42]
Thanks for joining. Let's get started.

**Speaker 2** [00:01:43 - 00:03:10]
Sounds good — I have updates on the integration.
```

- Speakers are labeled **Speaker 1**, **Speaker 2**, … by first appearance (not by voice identity).
- Timestamps are `HH:MM:SS` spans per speaker turn.
- Turns are built by aligning word-level transcription with diarization segments.

### Multi-stream recordings

Some call recorders (Blackbox and friends) write **two audio streams** into one `.m4a`: the call
mix (or remote audio) and your microphone. ffmpeg's default stream selection keeps only one of
them, which silently drops one side of the conversation. xscribe probes the container with
ffprobe and runs the full diarize + transcribe pipeline **once per audio stream**, then merges
the turns by time. On multi-stream files, diarization holes are *not* clip-filled — a hole in
one stream is just the other person talking on their own stream, and transcribing that
near-silence produces hallucinated filler. Audio is decoded at native levels (no loudness
normalization) for the same reason; quiet clips are boosted individually right before clip ASR.

### Re-processing

A file is skipped when a sibling `.md` exists and is **newer than** the `.m4a`. To force a re-run,
delete the `.md` or touch the `.m4a`.

## Logging

xscribe prints structured progress to stdout:

```text
[xscribe] loading diarization model...
[xscribe] processing 2026-07-08/call.m4a | audio 32m14s | started 2026-07-08 13:30:00 EDT
[xscribe] 2026-07-08/call.md completed 2026-07-08 13:38:02 EDT | audio 32m14s | transcribed 32m10s (99% coverage) | wall 7m52s (sequential) | 4.10x realtime | transcribe 5m18s | diarize 2m34s
```

| Field | Meaning |
|-------|---------|
| **audio** | Total duration from ffprobe |
| **transcribed** | End time of last transcribed word/segment |
| **coverage** | `transcribed / audio` — warns if gap > 30s |
| **wall** | Total processing time (sequential = transcribe + diarize) |
| **Nx realtime** | `audio / wall` — values > 1 mean faster than realtime |
| **transcribe / diarize** | Per-stage timings |

Failures print a full traceback and processing continues with the next file.

## CLI reference

| Argument | Default | Description |
|----------|---------|-------------|
| `watch_dir` | *(required)* | Root folder to watch recursively for `.m4a` files |
| `--model` | `mlx-community/whisper-medium-mlx` | mlx-whisper Hugging Face repo |
| `--diarization-model` | `pyannote-community/speaker-diarization-community-1` | pyannote pipeline |
| `--language` | `en` | Force language (skips detection) |
| `--min-speakers` | *(none)* | Hint minimum speaker count for diarization |
| `--max-speakers` | *(none)* | Hint maximum speaker count for diarization |
| `--parallel` | off | Run transcribe and diarize concurrently (faster; shares GPU) |
| `--hf-token` | `$HF_TOKEN` | Hugging Face read token for gated models |

### Model choices (ASR)

| Model | Tradeoff |
|-------|----------|
| `mlx-community/whisper-medium-mlx` | **Default.** Good speed/accuracy balance |
| `mlx-community/whisper-large-v3-turbo` | ~2× faster than full large; slightly lower accuracy |
| `mlx-community/whisper-large-v3-mlx` | Best accuracy; slowest |

Pass via `--model`.

## Always-on watching

Leave `xscribe.py` running in a **tmux** session, or register a **launchd** LaunchAgent. Ensure
`PATH` includes `/opt/homebrew/bin` (for ffmpeg) and `HF_TOKEN` is set in that environment.

**tmux:**

```bash
tmux new -s xscribe
cd ~/github/xscribe && source .venv/bin/activate
export HF_TOKEN=hf_...
python3 xscribe.py ~/path/to/recordings
# Ctrl-b d to detach
```

**launchd:** use a wrapper script that sources your venv and env file, then point a
`~/Library/LaunchAgents/*.plist` at it with `RunAtLoad` and `KeepAlive`.

## How it works

1. **Wait for stable file** — avoids reading a half-written recording.
2. **Transcribe** — mlx-whisper with word-level timestamps (English by default).
3. **Diarize** — pyannote community-1 pipeline; loaded once and reused.
4. **Merge** — assign each word to the nearest speaker segment; collapse into turns.
5. **Write** — markdown next to the source `.m4a`.

By default transcribe runs before diarize. `--parallel` overlaps both stages.

## Dependencies

Python packages (`requirements.txt`):

- `mlx-whisper` — local ASR on Apple Silicon
- `pyannote.audio` — speaker diarization
- `torch` — pyannote backend (MPS on Mac)
- `watchdog` — filesystem watcher

System:

- `ffmpeg` / `ffprobe` — audio decode and duration

Models are downloaded automatically on first use (Whisper via mlx-whisper, pyannote via Hugging Face).

## Test

Unit tests cover merge/formatting logic only (no models, no audio):

```bash
python3 test_xscribe.py
```

## Troubleshooting

**`ffmpeg` / `ffprobe` not found** — `brew install ffmpeg`

**`HF_TOKEN` required** — export token or pass `--hf-token`

**Low coverage warning** — Whisper stopped before the audio ended (silence, dropout, or hallucination).
Try a larger model (`--model mlx-community/whisper-large-v3-turbo`). The gap is an ASR issue, not
diarization.

**Slow processing** — medium is the speed default; use `--parallel` for ~30–40% wall-time savings on
long files. Pin `--min-speakers` / `--max-speakers` if you know the count.

**launchd can't find ffmpeg** — add `export PATH="/opt/homebrew/bin:$PATH"` to your wrapper script.
