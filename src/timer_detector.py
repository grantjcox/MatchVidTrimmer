"""Detect FRC match start by OCR-reading the match timer from video frames."""

import re
import cv2
import numpy as np
import pytesseract
from pathlib import Path


# Region of the frame to crop for the match timer (percentages)
# FRC scoreboard timer is center-top of the broadcast overlay
TIMER_REGION = {
    "x_start": 0.38,
    "x_end": 0.62,
    "y_start": 0.02,
    "y_end": 0.18,
}

# The match timer at the start of a full FRC match (15s auto + 120s teleop = 135s)
# We look for the timer to jump to >= this value, indicating match start
MATCH_START_TIMER_MIN_SECONDS = 100  # at least 1:40 remaining = match just started

# How many consecutive frames must show a high timer value before we trust it
CONFIRMATION_FRAMES = 2


def _parse_timer(text: str) -> int | None:
    """Parse a timer string like '2:15' or '135' into total seconds. Returns None on failure."""
    text = text.strip()

    # Match M:SS format
    m = re.search(r"(\d{1,2}):(\d{2})", text)
    if m:
        minutes = int(m.group(1))
        seconds = int(m.group(2))
        if 0 <= seconds < 60:
            return minutes * 60 + seconds

    # Match plain integer (some overlays show seconds only)
    m = re.search(r"\b(\d{2,3})\b", text)
    if m:
        val = int(m.group(1))
        if 10 <= val <= 200:
            return val

    return None


def _preprocess_frame(frame: np.ndarray) -> np.ndarray:
    """Crop timer region and preprocess for OCR."""
    h, w = frame.shape[:2]

    x1 = int(w * TIMER_REGION["x_start"])
    x2 = int(w * TIMER_REGION["x_end"])
    y1 = int(h * TIMER_REGION["y_start"])
    y2 = int(h * TIMER_REGION["y_end"])

    crop = frame[y1:y2, x1:x2]

    # Scale up for better OCR accuracy
    crop = cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)

    # Convert to grayscale
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

    # Try both dark-on-light and light-on-dark
    # FRC timers are often white text on dark background
    _, thresh_inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    return thresh_inv, thresh


def _ocr_frame(frame: np.ndarray) -> int | None:
    """Run OCR on a frame and return the timer value in seconds, or None."""
    config = "--psm 7 -c tessedit_char_whitelist=0123456789:"

    thresh_inv, thresh = _preprocess_frame(frame)

    for img in (thresh_inv, thresh):
        text = pytesseract.image_to_string(img, config=config)
        value = _parse_timer(text)
        if value is not None:
            return value

    return None


def find_match_start(video_path: str | Path, progress_cb=None, sample_fps: float = 1.0) -> float:
    """Scan the video to find when the FRC match timer starts counting down.

    Samples frames at sample_fps, reads the timer via OCR, and returns the
    video timestamp (in seconds) at which the match begins.

    Args:
        video_path: Path to the local video file
        progress_cb: Optional callback(message: str) for progress updates
        sample_fps: Frames to sample per second of video (default 1)

    Returns:
        Timestamp in seconds of the match start

    Raises:
        RuntimeError: If match start cannot be detected
    """
    video_path = str(video_path)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_seconds = total_frames / video_fps

    # Sample every N frames
    frame_interval = max(1, int(video_fps / sample_fps))

    readings: list[tuple[float, int]] = []  # (video_timestamp, timer_seconds)

    frame_idx = 0
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    if progress_cb:
        progress_cb("Scanning video for match timer...")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % frame_interval == 0:
            video_ts = frame_idx / video_fps
            timer_val = _ocr_frame(frame)

            if timer_val is not None:
                readings.append((video_ts, timer_val))

            if progress_cb and frame_idx % (frame_interval * 10) == 0:
                pct = int(100 * video_ts / total_seconds) if total_seconds > 0 else 0
                progress_cb(f"Scanning for match timer... {pct}% ({int(video_ts)}s / {int(total_seconds)}s)")

        frame_idx += 1

    cap.release()

    if not readings:
        raise RuntimeError(
            "Could not read any timer values from the video. "
            "Check that the video is an FRC match broadcast with the standard scoreboard overlay."
        )

    return _find_start_from_readings(readings)


def _find_start_from_readings(readings: list[tuple[float, int]]) -> float:
    """Analyze timer readings to find match start timestamp.

    Looks for the first point where the timer jumps to a high value
    (indicating the match just started) after a period of low/zero values.
    """
    if not readings:
        raise RuntimeError("No timer readings available.")

    # Strategy 1: Find a jump where timer goes from low (< 30s or 0) to high (>= 100s)
    for i in range(1, len(readings)):
        prev_ts, prev_val = readings[i - 1]
        curr_ts, curr_val = readings[i]

        prev_low = prev_val < 30
        curr_high = curr_val >= MATCH_START_TIMER_MIN_SECONDS

        if prev_low and curr_high:
            # The match started between prev_ts and curr_ts
            # Return curr_ts as the match start
            return curr_ts

    # Strategy 2: Find the first reading >= MATCH_START_TIMER_MIN_SECONDS
    # preceded by a stable region (match was pre-match showing a fixed value)
    high_readings = [(ts, val) for ts, val in readings if val >= MATCH_START_TIMER_MIN_SECONDS]
    if high_readings:
        first_high_ts = high_readings[0][0]

        # Check that before this point the timer was consistently low
        before = [(ts, val) for ts, val in readings if ts < first_high_ts]
        if not before or all(val < 30 for _, val in before):
            return first_high_ts

        # Timer was high throughout — match was already in progress at video start
        # Return beginning of first high region
        return first_high_ts

    # Strategy 3: Look for when timer first starts decreasing consistently
    if len(readings) >= 3:
        for i in range(len(readings) - 2):
            t0, v0 = readings[i]
            t1, v1 = readings[i + 1]
            t2, v2 = readings[i + 2]
            if v0 > v1 > v2 and v0 > 10:
                return t0

    raise RuntimeError(
        "Could not detect match start from timer readings. "
        "The timer region may not be correctly identified for this video's overlay. "
        f"Got {len(readings)} timer readings, values: {[v for _, v in readings[:10]]}"
    )
