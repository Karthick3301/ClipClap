"""ClipClap: local video clipping tool.

Finds videos in Source/ and slices each into consecutive 30s, 60s, and 90s
MP4 clips (H.264/AAC) under Output/<video_name>/ using Exact or Smart cut mode.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Clipping configuration constants
CLIP_LENGTHS_SECONDS: tuple[int, ...] = (30, 60, 90)
MIN_REMAINDER_SECONDS: float = 0.1
SMART_LOOKBACK_SECONDS: float = 10.0
MIN_SMART_GAP_SECONDS: float = 0.25
SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(
    {".mp4", ".mov", ".mkv", ".avi", ".webm"}
)

# Transcription model configuration
GPU_MODEL_NAME: str = "turbo"
GPU_COMPUTE_TYPE: str = "int8_float16"
CPU_MODEL_NAME: str = "small"
CPU_COMPUTE_TYPE: str = "int8"

# Paths resolved relative to this script's location (<root>/Python Model/clip.py)
SCRIPT_DIR: Path = Path(__file__).resolve().parent
PROJECT_ROOT: Path = SCRIPT_DIR.parent
SOURCE_DIR: Path = PROJECT_ROOT / "Source"
OUTPUT_DIR: Path = PROJECT_ROOT / "Output"
CACHE_DIR: Path = PROJECT_ROOT / "Cache"


@dataclass
class VideoStats:
    """Per-video processing summary."""

    created: int = 0
    failed: bool = False
    error: str = ""


@dataclass(frozen=True)
class WordTimestamp:
    """Single transcribed word with timing and segment-boundary metadata."""

    start: float
    end: float
    is_segment_end: bool = False


class Transcriber:
    """Manages faster-whisper transcription with GPU-to-CPU fallback and caching."""

    def __init__(self, cache_dir: Path, ffmpeg_bin: str) -> None:
        self.cache_dir = cache_dir
        self.ffmpeg_bin = ffmpeg_bin
        self._dlls_configured = False
        self._gpu_model: Any = None
        self._cpu_model: Any = None
        self._force_cpu = False
        self.last_device_used: str = ""

    def _configure_windows_cuda_dlls(self) -> None:
        """Add nvidia-cublas-cu12 and nvidia-cudnn-cu12 DLL folders on Windows."""
        if self._dlls_configured or sys.platform != "win32":
            return

        dll_dirs: list[Path] = []
        for pkg_name in ("nvidia.cublas", "nvidia.cudnn", "nvidia.cuda_nvrtc"):
            try:
                pkg = __import__(pkg_name, fromlist=["__path__"])
            except ImportError:
                continue
            for base in getattr(pkg, "__path__", []):
                base_path = Path(base)
                bin_dir = base_path / "bin"
                if bin_dir.is_dir():
                    dll_dirs.append(bin_dir)
                elif base_path.is_dir() and any(base_path.glob("*.dll")):
                    dll_dirs.append(base_path)

        current_path = os.environ.get("PATH", "")
        path_parts = current_path.split(os.pathsep) if current_path else []
        for dll_dir in dll_dirs:
            dir_str = str(dll_dir)
            if hasattr(os, "add_dll_directory"):
                try:
                    os.add_dll_directory(dir_str)
                except OSError:
                    pass
            if dir_str not in path_parts:
                path_parts.insert(0, dir_str)
        os.environ["PATH"] = os.pathsep.join(path_parts)
        self._dlls_configured = True

    def _get_whisper_model_cls(self) -> Any:
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise RuntimeError(
                "Missing required package 'faster-whisper'.\n"
                "Fix: Install dependencies inside the project venv:\n"
                f'  "{PROJECT_ROOT / "venv" / "Scripts" / "pip.exe"}" install -r '
                f'"{PROJECT_ROOT / "requirements.txt"}"'
            ) from exc
        return WhisperModel

    def _load_gpu_model(self) -> Any:
        if self._gpu_model is None:
            self._configure_windows_cuda_dlls()
            whisper_cls = self._get_whisper_model_cls()
            self._gpu_model = whisper_cls(
                GPU_MODEL_NAME,
                device="cuda",
                compute_type=GPU_COMPUTE_TYPE,
            )
        return self._gpu_model

    def _load_cpu_model(self) -> Any:
        if self._cpu_model is None:
            whisper_cls = self._get_whisper_model_cls()
            self._cpu_model = whisper_cls(
                CPU_MODEL_NAME,
                device="cpu",
                compute_type=CPU_COMPUTE_TYPE,
            )
        return self._cpu_model

    def _cache_path_for(self, video_path: Path) -> Path:
        ext_label = video_path.suffix.lstrip(".").lower()
        return self.cache_dir / f"{video_path.stem}_{ext_label}.words.json"

    def _load_cached_words(self, video_path: Path) -> list[WordTimestamp] | None:
        cache_path = self._cache_path_for(video_path)
        if not cache_path.exists():
            return None
        try:
            stat = video_path.stat()
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
            if (
                payload.get("size") != stat.st_size
                or payload.get("mtime_ns") != stat.st_mtime_ns
            ):
                return None
            words = [
                WordTimestamp(
                    start=float(w["start"]),
                    end=float(w["end"]),
                    is_segment_end=bool(w.get("is_segment_end", False)),
                )
                for w in payload.get("words", [])
            ]
            self.last_device_used = str(payload.get("device", "cache"))
            return words
        except Exception:
            return None

    def _save_cached_words(
        self,
        video_path: Path,
        words: list[WordTimestamp],
        device_label: str,
    ) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = self._cache_path_for(video_path)
        stat = video_path.stat()
        payload = {
            "file": video_path.name,
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "device": device_label,
            "words": [
                {
                    "start": w.start,
                    "end": w.end,
                    "is_segment_end": w.is_segment_end,
                }
                for w in words
            ],
        }
        temp_cache = cache_path.with_suffix(".tmp.json")
        temp_cache.write_text(json.dumps(payload), encoding="utf-8")
        temp_cache.replace(cache_path)

    def _decode_audio(self, video_path: Path) -> Any:
        """Decode audio to 16kHz mono float32 PCM via ffmpeg."""
        import numpy as np

        cmd = [
            self.ffmpeg_bin,
            "-v",
            "error",
            "-i",
            str(video_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "f32le",
            "pipe:1",
        ]
        result = subprocess.run(cmd, capture_output=True, check=False)
        if result.returncode != 0:
            detail = result.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(
                detail or f"ffmpeg audio decode failed with code {result.returncode}"
            )
        if not result.stdout:
            return np.zeros(0, dtype=np.float32)
        return np.frombuffer(result.stdout, dtype=np.float32).copy()

    def _run_model(self, model: Any, audio: Any) -> list[WordTimestamp]:
        segments, _info = model.transcribe(
            audio,
            word_timestamps=True,
            language=None,
            vad_filter=False,
            condition_on_previous_text=False,
        )
        words: list[WordTimestamp] = []
        for segment in segments:
            seg_words = getattr(segment, "words", None) or []
            for idx, word in enumerate(seg_words):
                start = float(word.start)
                end = max(start, float(word.end))
                words.append(
                    WordTimestamp(
                        start=start,
                        end=end,
                        is_segment_end=(idx == len(seg_words) - 1),
                    )
                )
        words.sort(key=lambda w: (w.start, w.end))
        return words

    def get_word_timestamps(self, video_path: Path) -> list[WordTimestamp]:
        """Return cached or freshly transcribed word timestamps for video_path."""
        cached = self._load_cached_words(video_path)
        if cached is not None:
            print(f"  [Cache] Reusing cached word timestamps ({len(cached)} words)")
            return cached

        audio = self._decode_audio(video_path)
        if len(audio) == 0:
            self._save_cached_words(video_path, [], "none (no audio)")
            return []

        if not self._force_cpu:
            try:
                print(
                    f"  [Transcribe] Running on GPU ({GPU_MODEL_NAME}, {GPU_COMPUTE_TYPE})..."
                )
                model = self._load_gpu_model()
                words = self._run_model(model, audio)
                self.last_device_used = f"GPU ({GPU_MODEL_NAME}, {GPU_COMPUTE_TYPE})"
                self._save_cached_words(video_path, words, self.last_device_used)
                print(f"  [Transcribe] GPU succeeded ({len(words)} words)")
                return words
            except Exception as exc:
                print(
                    f"  [WARN] GPU transcription failed ({exc}). "
                    f"Retrying on CPU ({CPU_MODEL_NAME}, {CPU_COMPUTE_TYPE})..."
                )
                self._force_cpu = True

        print(
            f"  [Transcribe] Running on CPU ({CPU_MODEL_NAME}, {CPU_COMPUTE_TYPE})..."
        )
        model = self._load_cpu_model()
        words = self._run_model(model, audio)
        self.last_device_used = f"CPU ({CPU_MODEL_NAME}, {CPU_COMPUTE_TYPE})"
        self._save_cached_words(video_path, words, self.last_device_used)
        print(f"  [Transcribe] CPU succeeded ({len(words)} words)")
        return words


def setup_ffmpeg() -> tuple[str, str]:
    """Initialize static-ffmpeg paths and return (ffmpeg_path, ffprobe_path)."""
    try:
        import static_ffmpeg
    except ImportError as exc:
        raise RuntimeError(
            "Missing required package 'static-ffmpeg'.\n"
            "Fix: Run this script using the project virtual environment, or install "
            "dependencies with:\n"
            f'  "{PROJECT_ROOT / "venv" / "Scripts" / "pip.exe"}" install -r '
            f'"{PROJECT_ROOT / "requirements.txt"}"'
        ) from exc

    try:
        static_ffmpeg.add_paths()
    except Exception as exc:
        raise RuntimeError(
            f"Failed to initialize static-ffmpeg ({exc}).\n"
            "Fix: Reinstall static-ffmpeg inside the project venv:\n"
            f'  "{PROJECT_ROOT / "venv" / "Scripts" / "pip.exe"}" install '
            "--force-reinstall static-ffmpeg"
        ) from exc

    ffmpeg_bin = shutil.which("ffmpeg")
    ffprobe_bin = shutil.which("ffprobe")
    if not ffmpeg_bin or not ffprobe_bin:
        raise RuntimeError(
            "FFmpeg/FFprobe binaries were not found after static_ffmpeg.add_paths().\n"
            "Fix: Reinstall static-ffmpeg inside the project venv:\n"
            f'  "{PROJECT_ROOT / "venv" / "Scripts" / "pip.exe"}" install '
            "--force-reinstall static-ffmpeg"
        )

    return ffmpeg_bin, ffprobe_bin


def find_source_videos(source_dir: Path) -> list[Path]:
    """Return sorted list of supported video files in source_dir."""
    if not source_dir.exists():
        return []
    videos = [
        path
        for path in source_dir.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    return sorted(videos, key=lambda p: p.name.lower())


def assign_output_names(videos: list[Path]) -> dict[Path, str]:
    """Map each video path to a unique output folder/prefix name.

    Uses the file stem when unique; appends _<ext> when multiple videos
    share the same stem (case-insensitive) so outputs never collide.
    """
    stem_counts = Counter(video.stem.lower() for video in videos)
    mapping: dict[Path, str] = {}
    for video in videos:
        if stem_counts[video.stem.lower()] > 1:
            ext_label = video.suffix.lstrip(".").lower()
            mapping[video] = f"{video.stem}_{ext_label}"
        else:
            mapping[video] = video.stem
    return mapping


def probe_duration(ffprobe_bin: str, video_path: Path) -> float:
    """Return video duration in seconds using ffprobe."""
    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(video_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        detail = result.stderr.strip() or f"ffprobe exited with code {result.returncode}"
        raise RuntimeError(f"Could not probe '{video_path.name}': {detail}")

    raw_duration = result.stdout.strip()
    try:
        duration = float(raw_duration)
    except ValueError as exc:
        raise RuntimeError(
            f"Invalid duration '{raw_duration}' returned for '{video_path.name}'."
        ) from exc

    if duration <= 0:
        raise RuntimeError(
            f"Video '{video_path.name}' has non-positive duration ({duration:.2f}s)."
        )
    return duration


def build_exact_segments(
    duration: float, clip_length: int, min_remainder: float = MIN_REMAINDER_SECONDS
) -> list[tuple[float, float]]:
    """Compute (start, length) tuples for exact-length consecutive clips."""
    segments: list[tuple[float, float]] = []
    start = 0.0
    while duration - start >= min_remainder:
        seg_len = min(float(clip_length), duration - start)
        segments.append((start, seg_len))
        start += seg_len
    return segments


def _choose_smart_cut_point(
    start: float,
    limit: float,
    words: list[WordTimestamp],
) -> tuple[float, str | None]:
    """Choose a cut point in (start, limit] based on pauses or word boundaries."""
    window_start = max(start, limit - SMART_LOOKBACK_SECONDS)

    # Collect gaps between consecutive words overlapping [window_start, limit]
    segment_end_gaps: list[tuple[float, float]] = []
    any_gaps: list[tuple[float, float]] = []

    for idx in range(len(words) - 1):
        curr_w = words[idx]
        next_w = words[idx + 1]
        if next_w.start <= curr_w.end:
            continue
        g_start = max(curr_w.end, window_start)
        g_end = min(next_w.start, limit)
        gap_len = g_end - g_start
        if gap_len >= MIN_SMART_GAP_SECONDS:
            midpoint = (g_start + g_end) / 2.0
            any_gaps.append((gap_len, midpoint))
            if curr_w.is_segment_end:
                segment_end_gaps.append((gap_len, midpoint))

    # Also consider trailing silence after the final word if it ends before limit
    if words:
        last_w = words[-1]
        if last_w.end < limit:
            g_start = max(last_w.end, window_start)
            gap_len = limit - g_start
            if gap_len >= MIN_SMART_GAP_SECONDS:
                midpoint = (g_start + limit) / 2.0
                any_gaps.append((gap_len, midpoint))
                if last_w.is_segment_end:
                    segment_end_gaps.append((gap_len, midpoint))

    if segment_end_gaps:
        _best_len, best_mid = max(segment_end_gaps, key=lambda item: item[0])
        return best_mid, None
    if any_gaps:
        _best_len, best_mid = max(any_gaps, key=lambda item: item[0])
        return best_mid, None

    # No >= 0.25s gap found: check if exact limit falls inside a word
    limit_inside_word = any(w.start < limit < w.end for w in words)
    if not limit_inside_word:
        return limit, None

    # Otherwise cut at the end of the last full word inside [window_start, limit]
    full_words = [
        w for w in words if w.start >= start and window_start <= w.end <= limit
    ]
    if full_words:
        last_full = max(full_words, key=lambda w: w.end)
        return last_full.end, None

    return (
        limit,
        f"No pause or word boundary found near {limit:.2f}s; cutting at exact limit.",
    )


def build_smart_segments(
    duration: float,
    clip_length: int,
    words: list[WordTimestamp],
    min_remainder: float = MIN_REMAINDER_SECONDS,
) -> tuple[list[tuple[float, float]], list[str]]:
    """Compute (start, length) tuples cutting at speech pauses when possible."""
    segments: list[tuple[float, float]] = []
    warnings: list[str] = []
    start = 0.0

    while duration - start >= min_remainder:
        remaining = duration - start
        if remaining <= clip_length:
            segments.append((start, remaining))
            break

        limit = start + clip_length
        cut_point, warn = _choose_smart_cut_point(start, limit, words)
        if warn:
            warnings.append(warn)

        seg_len = min(float(clip_length), max(min_remainder, cut_point - start))
        segments.append((start, seg_len))
        start += seg_len

    return segments, warnings


def render_clip_to_temp(
    ffmpeg_bin: str,
    source_path: Path,
    temp_path: Path,
    start: float,
    length: float,
) -> None:
    """Re-encode a single clip into temp_path."""
    temp_path.parent.mkdir(parents=True, exist_ok=True)
    if temp_path.exists():
        temp_path.unlink()

    cmd = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{start:.3f}",
        "-i",
        str(source_path),
        "-t",
        f"{length:.3f}",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-movflags",
        "+faststart",
        "-f",
        "mp4",
        str(temp_path),
    ]

    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        detail = result.stderr.strip() or f"ffmpeg exited with code {result.returncode}"
        raise RuntimeError(detail)
    if not temp_path.exists() or temp_path.stat().st_size == 0:
        raise RuntimeError("FFmpeg produced an empty output file.")


def prompt_clip_lengths(available_lengths: tuple[int, ...]) -> list[int] | None:
    """Prompt the user to choose one or more clip lengths, or quit."""
    print("Which clip lengths do you want?")
    print("30 = 30 seconds")
    print("60 = 1 minute")
    print("90 = 1 minute 30 seconds")

    prompt = (
        "Enter one or more, separated by commas (e.g. 30 or 30,90), or q to quit: "
    )
    valid_set = set(available_lengths)

    while True:
        try:
            raw = input(prompt).strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting without processing.")
            return None

        if raw.lower() == "q":
            print("Exiting without processing.")
            return None

        if not raw:
            print("Invalid input: please enter 30, 60, 90 (comma-separated), or q.")
            continue

        parts = [part.strip() for part in raw.split(",")]
        if any(not part for part in parts):
            print("Invalid input: empty value in list. Please try again.")
            continue

        chosen: set[int] = set()
        invalid_tokens: list[str] = []
        for part in parts:
            if part.isdigit() and int(part) in valid_set:
                chosen.add(int(part))
            else:
                invalid_tokens.append(part)

        if invalid_tokens:
            valid_str = ", ".join(str(x) for x in available_lengths)
            print(
                f"Invalid choice(s): {', '.join(invalid_tokens)}. "
                f"Valid options are: {valid_str}."
            )
            continue

        return [length for length in available_lengths if length in chosen]


def prompt_cut_mode() -> str | None:
    """Prompt the user to choose 'exact' or 'smart' cut mode, or quit."""
    print("\n1 = Exact cut (current behaviour)")
    print("2 = Smart cut (cut at pauses in speech)")

    while True:
        try:
            raw = input("Choose mode (1 or 2), or q to quit: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting without processing.")
            return None

        if raw.lower() == "q":
            print("Exiting without processing.")
            return None
        if raw == "1":
            return "exact"
        if raw == "2":
            return "smart"

        print("Invalid input: please enter 1, 2, or q.")


def process_video(
    ffmpeg_bin: str,
    ffprobe_bin: str,
    video_path: Path,
    output_name: str,
    output_root: Path,
    clip_lengths: list[int],
    mode: str,
    transcriber: Transcriber | None,
) -> VideoStats:
    """Cut one source video into the selected clip length sets."""
    stats = VideoStats()
    try:
        duration = probe_duration(ffprobe_bin, video_path)
    except Exception as exc:
        stats.failed = True
        stats.error = str(exc)
        print(f"  [ERROR] {exc}")
        return stats

    print(f"Processing '{video_path.name}' ({duration:.2f}s) -> Output/{output_name}/")

    words: list[WordTimestamp] | None = None
    use_smart = mode == "smart"
    if use_smart:
        assert transcriber is not None
        try:
            words = transcriber.get_word_timestamps(video_path)
            if not words:
                print(
                    f"  [WARN] No words detected in '{video_path.name}'; "
                    "using exact cut."
                )
                use_smart = False
        except Exception as exc:
            print(
                f"  [WARN] Transcription failed for '{video_path.name}' ({exc}); "
                "using exact cut."
            )
            use_smart = False

    for clip_len in clip_lengths:
        if use_smart and words is not None:
            segments, warnings = build_smart_segments(duration, clip_len, words)
            for warn in warnings:
                print(f"  [WARN] [{clip_len}s] {warn}")
        else:
            segments = build_exact_segments(duration, clip_len)

        folder_name = f"{clip_len}s_smart" if mode == "smart" else f"{clip_len}s"
        set_dir = output_root / output_name / folder_name
        total_parts = len(segments)
        print(f"  [{folder_name}] {total_parts} clip(s) planned")

        staged_files: list[tuple[Path, Path, float, float]] = []
        try:
            for idx, (start, length) in enumerate(segments, start=1):
                clip_filename = f"{output_name}_part{idx:03d}.mp4"
                dest_path = set_dir / clip_filename
                temp_path = set_dir / f".{output_name}_part{idx:03d}.tmp.mp4"
                render_clip_to_temp(ffmpeg_bin, video_path, temp_path, start, length)
                staged_files.append((temp_path, dest_path, start, length))
        except Exception as exc:
            for temp_path, _, _, _ in staged_files:
                if temp_path.exists():
                    try:
                        temp_path.unlink()
                    except OSError:
                        pass
            stats.failed = True
            stats.error = f"{folder_name}: {exc}"
            print(f"    - [ERROR] {folder_name}: {exc}")
            return stats

        if mode == "smart" and set_dir.exists():
            for old_part in set_dir.glob(f"{output_name}_part*.mp4"):
                old_part.unlink()

        for temp_path, dest_path, start, length in staged_files:
            temp_path.replace(dest_path)
            stats.created += 1
            print(
                f"    - {dest_path.name}: created "
                f"({start:.2f}s -> {start + length:.2f}s, {length:.2f}s)"
            )

    return stats


def main() -> int:
    """Entry point for ClipClap."""
    try:
        ffmpeg_bin, ffprobe_bin = setup_ffmpeg()
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    SOURCE_DIR.mkdir(parents=True, exist_ok=True)

    videos = find_source_videos(SOURCE_DIR)
    if not videos:
        print(f"No supported videos found in '{SOURCE_DIR}'.")
        print(f"Supported extensions: {', '.join(sorted(SUPPORTED_EXTENSIONS))}")
        return 0

    print(f"Found {len(videos)} video(s) in '{SOURCE_DIR}':")
    for video_path in videos:
        print(f"  - {video_path.name}")
    print()

    selected_lengths = prompt_clip_lengths(CLIP_LENGTHS_SECONDS)
    if selected_lengths is None:
        return 0

    mode = prompt_cut_mode()
    if mode is None:
        return 0

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_names = assign_output_names(videos)
    transcriber = Transcriber(CACHE_DIR, ffmpeg_bin) if mode == "smart" else None

    mode_label = "Smart cut" if mode == "smart" else "Exact cut"
    print(
        f"\nMode: {mode_label} | Generating {', '.join(f'{x}s' for x in selected_lengths)} clips...\n"
    )

    total_created = 0
    failed_videos: list[tuple[str, str]] = []

    try:
        for video_path in videos:
            stats = process_video(
                ffmpeg_bin=ffmpeg_bin,
                ffprobe_bin=ffprobe_bin,
                video_path=video_path,
                output_name=output_names[video_path],
                output_root=OUTPUT_DIR,
                clip_lengths=selected_lengths,
                mode=mode,
                transcriber=transcriber,
            )
            total_created += stats.created
            if stats.failed:
                failed_videos.append((video_path.name, stats.error))
            print()
    except KeyboardInterrupt:
        print("\nInterrupted by user. Exiting cleanly.")
        return 130

    print("=== Summary ===")
    print(f"Mode           : {mode_label}")
    print(f"Videos found   : {len(videos)}")
    print(f"Videos failed  : {len(failed_videos)}")
    print(f"Clips created  : {total_created}")
    print(f"Output folder  : {OUTPUT_DIR}")

    if failed_videos:
        print("\nFailed videos:")
        for name, err in failed_videos:
            print(f"  - {name}: {err}")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
