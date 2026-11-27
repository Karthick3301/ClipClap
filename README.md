# ClipClap

Local video clipping tool that slices raw videos into consecutive **30s**, **60s**, and **90s** MP4 clips (re-encoded with H.264 video and AAC audio for frame-accurate cuts), with optional speech-aware **Smart cut** mode.

## Project Structure

- `Source/` — Place raw videos here (`.mp4`, `.mov`, `.mkv`, `.avi`, `.webm`, case-insensitive). Files in `Source/` are never modified or deleted.
- `Python Model/clip.py` — Main clipping script.
- `Output/` — Created automatically.
  - Exact mode: `Output/<video_name>/<length>s/<video_name>_part001.mp4`
  - Smart mode: `Output/<video_name>/<length>s_smart/<video_name>_part001.mp4`
- `Cache/` — Created automatically in Smart cut mode to cache word timestamps per unchanged source video.
- `venv/` — Python virtual environment with `static-ffmpeg`, `faster-whisper`, `nvidia-cublas-cu12`, and `nvidia-cudnn-cu12==9.*`.
- `requirements.txt` — Python dependencies.

## Usage

Run from any directory using the project's virtual environment:

```powershell
.\venv\Scripts\python.exe "Python Model\clip.py"
```

When videos are found in `Source/`, ClipClap lists them and asks:
1. Which clip lengths to generate (`30`, `60`, `90`, comma-separated such as `30,90`, or `q` to quit).
2. Which cut mode to use (`1` = Exact cut, `2` = Smart cut, or `q` to quit).

## Behavior & Rules

- **Interactive prompts**: Processing and `Output/` creation begin only after both selections are valid. `q` or `Ctrl+C` exits cleanly.
- **Smart cut mode**:
  - Transcribes each video once per run with `faster-whisper` (`word_timestamps=True`, automatic language detection, `vad_filter=False`, `condition_on_previous_text=False`) and caches timestamps in `Cache/`.
  - Uses GPU (`turbo`, `int8_float16`) first and falls back to CPU (`small`, `int8`) if GPU fails.
  - Looks between `(start + length - 10s)` and `(start + length)` for the longest pause (`>= 0.25s`) between words, preferring pauses at the end of a segment. If no pause exists, cuts at the exact limit when not inside a word, or at the end of the last full word in the window.
  - Falls back to Exact cut for a video if transcription fails or no words are detected.
- **Keep remaining video**: Any trailing remainder of at least `0.1` seconds (`MIN_REMAINDER_SECONDS`) is saved as the final clip at its actual length; videos shorter than the selected length produce one clip of their full duration.
- **Overwrite-safe regeneration**: Every clip for the selected lengths is regenerated on each run, written to a temporary `.tmp.mp4` file first, and replaced only after FFmpeg succeeds (in Smart mode, old part files are removed only after the full new set succeeds).
- **Collision-safe & fault-tolerant**: Videos sharing a base name with different extensions are separated (`<stem>_<ext>`), and errors on one video do not stop remaining videos.
