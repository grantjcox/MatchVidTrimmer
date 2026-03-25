"""FFmpeg-based video trimming, cropping, and concatenation."""

import subprocess
import tempfile
from pathlib import Path


AUTO_DURATION_SECONDS = 20  # FRC autonomous period length to extract


def _run_ffmpeg(args: list[str], progress_cb=None) -> None:
    """Run an ffmpeg command, raising RuntimeError on failure."""
    cmd = ["ffmpeg", "-y"] + args
    result = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed:\n{result.stderr[-2000:]}")


def trim_video(
    input_path: str | Path,
    start_time: float,
    output_path: str | Path,
    duration: float = AUTO_DURATION_SECONDS,
    progress_cb=None,
) -> Path:
    """Trim a video to [start_time, start_time + duration] using lossless copy.

    Args:
        input_path: Source video file
        start_time: Start timestamp in seconds
        output_path: Destination file path
        duration: Clip duration in seconds (default: AUTO_DURATION_SECONDS)
        progress_cb: Optional callback(message: str)

    Returns:
        Path to the trimmed output file
    """
    input_path = str(input_path)
    output_path = str(output_path)

    if progress_cb:
        progress_cb(f"Trimming autonomous period ({duration}s starting at {start_time:.1f}s)...")

    _run_ffmpeg([
        "-ss", str(start_time),
        "-i", input_path,
        "-t", str(duration),
        "-c", "copy",
        output_path,
    ])

    return Path(output_path)


def crop_video(
    input_path: str | Path,
    side: str,
    output_path: str | Path,
    progress_cb=None,
) -> Path:
    """Crop a video to the left 2/3 or right 2/3 of the frame.

    Args:
        input_path: Source video file
        side: "left" or "right"
        output_path: Destination file path
        progress_cb: Optional callback(message: str)

    Returns:
        Path to the cropped output file
    """
    input_path = str(input_path)
    output_path = str(output_path)

    if side not in ("left", "right"):
        raise ValueError(f"side must be 'left' or 'right', got {side!r}")

    if progress_cb:
        progress_cb(f"Cropping to {side} 2/3 of frame...")

    # crop=width:height:x_offset:y_offset
    # left 2/3:  width=iw*2/3, x=0
    # right 2/3: width=iw*2/3, x=iw/3
    x_offset = "0" if side == "left" else "iw/3"
    crop_filter = f"crop=iw*2/3:ih:{x_offset}:0"

    _run_ffmpeg([
        "-i", input_path,
        "-filter:v", crop_filter,
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "18",
        "-c:a", "copy",
        output_path,
    ])

    return Path(output_path)


def concat_videos(
    input_paths: list[str | Path],
    output_path: str | Path,
    progress_cb=None,
) -> Path:
    """Concatenate multiple video clips into a single output file.

    All input videos should have the same codec, resolution, and framerate.
    Uses the ffmpeg concat demuxer for a fast, lossless join.

    Args:
        input_paths: Ordered list of video file paths to concatenate
        output_path: Destination file path
        progress_cb: Optional callback(message: str)

    Returns:
        Path to the concatenated output file
    """
    if not input_paths:
        raise ValueError("No input paths provided for concatenation")

    output_path = Path(output_path)

    if progress_cb:
        progress_cb(f"Stitching {len(input_paths)} clips together...")

    # Write the concat list file
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
        list_file = f.name
        for p in input_paths:
            # ffmpeg concat requires forward slashes and escaped special chars
            escaped = str(Path(p).resolve()).replace("'", "'\\''")
            f.write(f"file '{escaped}'\n")

    try:
        _run_ffmpeg([
            "-f", "concat",
            "-safe", "0",
            "-i", list_file,
            "-c", "copy",
            str(output_path),
        ])
    finally:
        Path(list_file).unlink(missing_ok=True)

    return output_path
