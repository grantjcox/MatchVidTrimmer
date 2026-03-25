"""Detect which side of the screen a team number appears on in an FRC match."""

import cv2
import numpy as np
import pytesseract
from pathlib import Path


# Scoreboard regions to scan for team numbers (percentages of frame)
# FRC scoreboards display team numbers at the top of the screen.
# Red alliance is typically on the left, blue on the right (varies by year).
LEFT_REGION = {
    "x_start": 0.0,
    "x_end": 0.42,
    "y_start": 0.0,
    "y_end": 0.22,
}
RIGHT_REGION = {
    "x_start": 0.58,
    "x_end": 1.0,
    "y_start": 0.0,
    "y_end": 0.22,
}

# How many seconds into the match to sample (scoreboard is stable during auto)
SAMPLE_OFFSET_SECONDS = 2.0

# How many frames to sample for team detection
SAMPLE_COUNT = 3


def _crop_region(frame: np.ndarray, region: dict) -> np.ndarray:
    h, w = frame.shape[:2]
    x1 = int(w * region["x_start"])
    x2 = int(w * region["x_end"])
    y1 = int(h * region["y_start"])
    y2 = int(h * region["y_end"])
    return frame[y1:y2, x1:x2]


def _preprocess_for_ocr(crop: np.ndarray) -> list[np.ndarray]:
    """Return multiple preprocessed versions of the crop for robust OCR."""
    # Scale up
    crop = cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, thresh_inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    return [thresh, thresh_inv, gray]


def _ocr_region(crop: np.ndarray) -> str:
    """Run OCR on a region crop and return all recognized text."""
    config = "--psm 6"  # Assume uniform block of text
    texts = []
    for img in _preprocess_for_ocr(crop):
        text = pytesseract.image_to_string(img, config=config)
        texts.append(text)
    return " ".join(texts)


def _team_in_text(team_number: str, text: str) -> bool:
    """Check if team_number appears as a standalone number in text."""
    import re
    # Look for the team number as a word boundary match
    pattern = r"\b" + re.escape(team_number) + r"\b"
    return bool(re.search(pattern, text))


def _get_frame_at(video_path: str, timestamp: float) -> np.ndarray | None:
    """Extract a single frame at the given timestamp (seconds)."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)
    ret, frame = cap.read()
    cap.release()
    return frame if ret else None


def find_team_side(
    video_path: str | Path,
    team_number: int | str,
    match_start_time: float,
    progress_cb=None,
) -> str:
    """Determine which side of the screen (left or right) a team appears on.

    Samples a few frames shortly after match start and OCRs the left and right
    scoreboard regions to find the team number.

    Args:
        video_path: Path to the local video file
        team_number: The FRC team number to search for
        match_start_time: Video timestamp (seconds) when the match started
        progress_cb: Optional callback(message: str) for progress updates

    Returns:
        "left", "right", or "unknown"
    """
    video_path = str(video_path)
    team_str = str(team_number)

    if progress_cb:
        progress_cb(f"Searching for team {team_str} on screen...")

    left_hits = 0
    right_hits = 0

    for i in range(SAMPLE_COUNT):
        ts = match_start_time + SAMPLE_OFFSET_SECONDS + i * 1.0
        frame = _get_frame_at(video_path, ts)
        if frame is None:
            continue

        left_crop = _crop_region(frame, LEFT_REGION)
        right_crop = _crop_region(frame, RIGHT_REGION)

        left_text = _ocr_region(left_crop)
        right_text = _ocr_region(right_crop)

        if _team_in_text(team_str, left_text):
            left_hits += 1
        if _team_in_text(team_str, right_text):
            right_hits += 1

    if progress_cb:
        progress_cb(
            f"Team {team_str}: found {left_hits} left / {right_hits} right matches "
            f"across {SAMPLE_COUNT} frames"
        )

    if left_hits > right_hits:
        return "left"
    elif right_hits > left_hits:
        return "right"
    elif left_hits > 0:
        # Tie but found somewhere — default to left
        return "left"
    else:
        if progress_cb:
            progress_cb(
                f"Warning: team {team_str} not found on either side. "
                "Outputting full-width video."
            )
        return "unknown"
