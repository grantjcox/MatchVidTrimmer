"""YouTube video downloader using yt-dlp."""

import yt_dlp
from pathlib import Path


def download_video(url: str, output_dir: str | Path, progress_cb=None) -> Path:
    """Download a YouTube video to output_dir and return the local file path.

    Args:
        url: YouTube video URL
        output_dir: Directory to save the downloaded video
        progress_cb: Optional callback(message: str) for progress updates

    Returns:
        Path to the downloaded video file

    Raises:
        RuntimeError: If download fails
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    downloaded_path: list[Path] = []

    def progress_hook(d):
        if d["status"] == "downloading":
            pct = d.get("_percent_str", "?%").strip()
            speed = d.get("_speed_str", "?").strip()
            if progress_cb:
                progress_cb(f"Downloading video... {pct} at {speed}")
        elif d["status"] == "finished":
            downloaded_path.append(Path(d["filename"]))
            if progress_cb:
                progress_cb("Download complete, processing...")

    ydl_opts = {
        "format": "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
        "outtmpl": str(output_dir / "%(id)s.%(ext)s"),
        "merge_output_format": "mp4",
        "progress_hooks": [progress_hook],
        "quiet": True,
        "no_warnings": True,
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            video_id = info["id"]
    except yt_dlp.utils.DownloadError as e:
        raise RuntimeError(f"Download failed: {e}") from e

    # Find the downloaded file
    if downloaded_path:
        return downloaded_path[-1]

    # Fallback: search for the file by video ID
    matches = list(output_dir.glob(f"{video_id}.*"))
    if matches:
        return matches[0]

    raise RuntimeError(f"Downloaded file not found in {output_dir}")
