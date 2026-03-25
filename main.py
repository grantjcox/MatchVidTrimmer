"""CLI entry point for MatchVidTrimmer."""

import csv
import sys
import tempfile
from pathlib import Path

import click

from src.downloader import download_video
from src.team_detector import find_team_side
from src.timer_detector import find_match_start
from src.video_ops import concat_videos, crop_video, trim_video


def _echo_cb(message: str) -> None:
    click.echo(f"  {message}")


def _process_single(url: str, team_number: str | None, output_path: Path) -> None:
    """Full pipeline for one video."""
    with tempfile.TemporaryDirectory() as tmpdir:
        # 1. Download
        click.echo("Downloading video...")
        video_path = download_video(url, tmpdir, progress_cb=_echo_cb)
        click.echo(f"  Downloaded: {video_path.name}")

        # 2. Detect match start
        click.echo("Scanning for match start timer...")
        match_start = find_match_start(video_path, progress_cb=_echo_cb)
        click.echo(f"  Match starts at {match_start:.1f}s")

        # 3. Trim
        click.echo("Trimming autonomous period...")
        trimmed_path = Path(tmpdir) / "trimmed.mp4"
        trim_video(video_path, match_start, trimmed_path, progress_cb=_echo_cb)

        # 4. Optionally detect team and crop
        if team_number:
            click.echo(f"Looking for team {team_number}...")
            side = find_team_side(video_path, team_number, match_start, progress_cb=_echo_cb)
            if side in ("left", "right"):
                click.echo(f"  Team {team_number} is on the {side} — cropping")
                cropped_path = Path(tmpdir) / "cropped.mp4"
                crop_video(trimmed_path, side, cropped_path, progress_cb=_echo_cb)
                trimmed_path = cropped_path
            else:
                click.echo(f"  Team {team_number} not detected — keeping full frame")

        # 5. Move to final destination
        output_path.parent.mkdir(parents=True, exist_ok=True)
        trimmed_path.rename(output_path)
        click.echo(f"Saved to: {output_path}")


@click.group()
def cli():
    """MatchVidTrimmer — extract FRC autonomous periods from YouTube match videos."""


@cli.command()
@click.argument("url")
@click.option("--team", "-t", default=None, help="FRC team number to crop to")
@click.option(
    "--output", "-o", default="output.mp4", show_default=True,
    help="Output file path",
)
def trim(url: str, team: str | None, output: str) -> None:
    """Download a YouTube FRC match video and extract the autonomous period.

    URL is the YouTube video URL.

    Examples:

        python main.py trim https://youtube.com/watch?v=...

        python main.py trim https://youtube.com/watch?v=... --team 254 --output my_auto.mp4
    """
    try:
        _process_single(url, team, Path(output))
    except RuntimeError as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)


@cli.command()
@click.argument("csv_file", type=click.Path(exists=True))
@click.option(
    "--output", "-o", default="batch_output.mp4", show_default=True,
    help="Output file path for the stitched video",
)
def batch(csv_file: str, output: str) -> None:
    """Process a list of FRC match videos and stitch them into one clip.

    CSV_FILE should be a CSV with columns: youtube_url, team_number (optional).

    Example CSV:

        https://youtube.com/watch?v=abc,254

        https://youtube.com/watch?v=xyz,1678
    """
    rows: list[tuple[str, str | None]] = []
    with open(csv_file, newline="") as f:
        for row in csv.reader(f):
            if not row or row[0].startswith("#"):
                continue
            url = row[0].strip()
            team = row[1].strip() if len(row) > 1 and row[1].strip() else None
            if url:
                rows.append((url, team))

    if not rows:
        click.echo("No valid rows found in CSV.", err=True)
        sys.exit(1)

    clips: list[Path] = []

    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            for i, (url, team_number) in enumerate(rows, 1):
                click.echo(f"\n=== Video {i}/{len(rows)} ===")
                clip_path = Path(tmpdir) / f"clip_{i:03d}.mp4"
                _process_single(url, team_number, clip_path)
                clips.append(clip_path)

            if len(clips) == 1:
                clips[0].rename(output)
            else:
                click.echo(f"\nStitching {len(clips)} clips...")
                concat_videos(clips, output, progress_cb=_echo_cb)

        click.echo(f"\nBatch complete. Output: {output}")
    except RuntimeError as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)


if __name__ == "__main__":
    cli()
