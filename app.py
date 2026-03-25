"""Flask web app for MatchVidTrimmer."""

import csv
import io
import tempfile
import threading
import uuid
from pathlib import Path

from flask import Flask, jsonify, render_template, request, send_file

from src.downloader import download_video
from src.team_detector import find_team_side
from src.timer_detector import find_match_start
from src.video_ops import concat_videos, crop_video, trim_video

app = Flask(__name__)

OUTPUTS_DIR = Path("outputs")
OUTPUTS_DIR.mkdir(exist_ok=True)

# In-memory job store: job_id -> {status, messages, output_file, error}
jobs: dict[str, dict] = {}
jobs_lock = threading.Lock()


# ---------------------------------------------------------------------------
# Job helpers
# ---------------------------------------------------------------------------

def _new_job() -> str:
    job_id = str(uuid.uuid4())
    with jobs_lock:
        jobs[job_id] = {
            "status": "running",
            "messages": [],
            "output_file": None,
            "error": None,
        }
    return job_id


def _log(job_id: str, message: str) -> None:
    with jobs_lock:
        jobs[job_id]["messages"].append(message)


def _complete(job_id: str, output_file: Path) -> None:
    with jobs_lock:
        jobs[job_id]["status"] = "done"
        jobs[job_id]["output_file"] = output_file.name


def _fail(job_id: str, error: str) -> None:
    with jobs_lock:
        jobs[job_id]["status"] = "error"
        jobs[job_id]["error"] = error


# ---------------------------------------------------------------------------
# Core processing logic
# ---------------------------------------------------------------------------

def _process_single(job_id: str, url: str, team_number: str | None) -> Path:
    """Download, detect, trim (and optionally crop) one video. Returns output path."""
    cb = lambda msg: _log(job_id, msg)

    with tempfile.TemporaryDirectory() as tmpdir:
        # 1. Download
        cb("Downloading video from YouTube...")
        video_path = download_video(url, tmpdir, progress_cb=cb)
        cb(f"Video downloaded: {video_path.name}")

        # 2. Detect match start
        cb("Scanning for match start timer...")
        match_start = find_match_start(video_path, progress_cb=cb)
        cb(f"Match starts at {match_start:.1f}s in the video")

        # 3. Trim autonomous period
        trimmed_name = f"{uuid.uuid4().hex}_trimmed.mp4"
        trimmed_path = Path(tmpdir) / trimmed_name
        trim_video(video_path, match_start, trimmed_path, progress_cb=cb)
        cb("Autonomous period trimmed (20 seconds)")

        # 4. Optionally detect team side and crop
        if team_number:
            cb(f"Looking for team {team_number} on screen...")
            side = find_team_side(video_path, team_number, match_start, progress_cb=cb)

            if side in ("left", "right"):
                cb(f"Team {team_number} found on the {side} side — cropping to {side} 2/3")
                cropped_name = f"{uuid.uuid4().hex}_cropped.mp4"
                cropped_path = Path(tmpdir) / cropped_name
                crop_video(trimmed_path, side, cropped_path, progress_cb=cb)
                trimmed_path = cropped_path
            else:
                cb(f"Team {team_number} not found on either side — keeping full frame")

        # 5. Move to outputs dir
        suffix = f"_team{team_number}" if team_number else ""
        out_name = f"auto{suffix}_{uuid.uuid4().hex[:8]}.mp4"
        out_path = OUTPUTS_DIR / out_name
        trimmed_path.rename(out_path)
        return out_path


def _run_trim_job(job_id: str, url: str, team_number: str | None) -> None:
    try:
        out_path = _process_single(job_id, url, team_number)
        _log(job_id, "Done!")
        _complete(job_id, out_path)
    except Exception as e:
        _fail(job_id, str(e))


def _run_batch_job(job_id: str, rows: list[tuple[str, str | None]]) -> None:
    cb = lambda msg: _log(job_id, msg)
    clips: list[Path] = []

    try:
        for i, (url, team_number) in enumerate(rows, 1):
            cb(f"--- Processing video {i}/{len(rows)} ---")
            clip = _process_single(job_id, url, team_number)
            clips.append(clip)
            cb(f"Video {i} done: {clip.name}")

        if len(clips) == 1:
            final = clips[0]
        else:
            cb(f"Stitching {len(clips)} clips together...")
            out_name = f"batch_{uuid.uuid4().hex[:8]}.mp4"
            final = OUTPUTS_DIR / out_name
            concat_videos(clips, final, progress_cb=cb)
            # Clean up individual clips
            for c in clips:
                c.unlink(missing_ok=True)

        cb("All done!")
        _complete(job_id, final)
    except Exception as e:
        _fail(job_id, str(e))


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/trim", methods=["POST"])
def trim():
    url = request.form.get("url", "").strip()
    team_number = request.form.get("team_number", "").strip() or None

    if not url:
        return jsonify({"error": "YouTube URL is required"}), 400

    job_id = _new_job()
    thread = threading.Thread(
        target=_run_trim_job,
        args=(job_id, url, team_number),
        daemon=True,
    )
    thread.start()
    return jsonify({"job_id": job_id})


@app.route("/batch", methods=["POST"])
def batch():
    if "csv_file" not in request.files:
        return jsonify({"error": "CSV file is required"}), 400

    f = request.files["csv_file"]
    content = f.read().decode("utf-8")
    reader = csv.reader(io.StringIO(content))

    rows: list[tuple[str, str | None]] = []
    for row in reader:
        if not row or row[0].startswith("#"):
            continue
        url = row[0].strip()
        team = row[1].strip() if len(row) > 1 and row[1].strip() else None
        if url:
            rows.append((url, team))

    if not rows:
        return jsonify({"error": "No valid rows found in CSV"}), 400

    job_id = _new_job()
    thread = threading.Thread(
        target=_run_batch_job,
        args=(job_id, rows),
        daemon=True,
    )
    thread.start()
    return jsonify({"job_id": job_id})


@app.route("/status/<job_id>")
def status(job_id: str):
    with jobs_lock:
        job = jobs.get(job_id)

    if job is None:
        return jsonify({"error": "Job not found"}), 404

    response = {
        "status": job["status"],
        "messages": job["messages"],
    }

    if job["status"] == "done" and job["output_file"]:
        response["download_url"] = f"/download/{job['output_file']}"

    if job["status"] == "error":
        response["error"] = job["error"]

    return jsonify(response)


@app.route("/download/<filename>")
def download(filename: str):
    # Sanitize: only allow filenames, no path traversal
    safe_name = Path(filename).name
    file_path = OUTPUTS_DIR / safe_name

    if not file_path.exists():
        return "File not found", 404

    return send_file(file_path, as_attachment=True, download_name=safe_name)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
