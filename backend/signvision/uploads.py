"""Training samples from uploaded videos (Record page -> "Upload videos").

One video becomes several recordings: the video itself plus a few copies played slightly faster or
slower, zoomed, shifted and brighter or darker, the way real retakes differ. All copies of one video
share one recording group, so training never tests the model on a copy of a video it learned from.
The video file itself is kept in data/own/videos so the app can show how the trained model reads it.
"""
from __future__ import annotations

import shutil
import time
from pathlib import Path

import cv2
import numpy as np

from . import config as C
from . import data as D
from .hands import HandTracker, enhance

VIDEOS_DIR = C.OWN_DIR / "videos"
FPS = 15                                   # the live app also analyses ~15 frames per second
MAX_SECONDS = 15                           # one sign per video; longer videos are cut here
MAX_WIDTH = 640                            # the live camera sends frames at most this wide
# speed, zoom, x shift, y shift (fractions of the frame), brightness
VARIANTS = [(1.0, 1.0, 0.0, 0.0, 1.0), (0.85, 1.06, 0.03, -0.02, 0.9), (1.15, 0.94, -0.03, 0.02, 1.1),
            (0.95, 1.1, -0.02, -0.03, 1.05), (1.08, 0.9, 0.02, 0.03, 0.95)]


def read_frames(path: str | Path) -> tuple[list[np.ndarray], float]:
    """The first MAX_SECONDS of the video at up to 30 fps, at most MAX_WIDTH wide (bounded memory)."""
    cap = cv2.VideoCapture(str(path))
    fps = float(np.clip(cap.get(cv2.CAP_PROP_FPS) or 30.0, 5.0, 120.0))   # broken headers can't blow this up
    stride = max(1, int(round(fps / 30)))
    frames, i = [], 0
    while i < MAX_SECONDS * fps:
        ok, bgr = cap.read()
        if not ok:
            break
        if i % stride == 0:
            h, w = bgr.shape[:2]
            if w > MAX_WIDTH:
                bgr = cv2.resize(bgr, (MAX_WIDTH, max(1, round(h * MAX_WIDTH / w))), interpolation=cv2.INTER_AREA)
            frames.append(bgr)
        i += 1
    cap.release()
    return frames, fps / stride


def _variant(frames: list[np.ndarray], fps: float, speed: float, zoom: float, dx: float, dy: float,
             gain: float) -> list[np.ndarray]:
    """The video as the browser would send it at 15 fps, played at `speed`, zoomed, shifted and re-lit."""
    h, w = frames[0].shape[:2]
    m = np.array([[zoom, 0, (1 - zoom) * w / 2 + dx * w], [0, zoom, (1 - zoom) * h / 2 + dy * h]], dtype=np.float32)
    out = []
    for t in np.arange(0, len(frames) / fps / speed, 1 / FPS):
        f = frames[min(len(frames) - 1, int(t * speed * fps))]
        if (zoom, dx, dy) != (1.0, 0.0, 0.0):
            f = cv2.warpAffine(f, m, (w, h), borderMode=cv2.BORDER_REPLICATE)
        if gain != 1.0:
            f = np.clip(f.astype(np.float32) * gain, 0, 255).astype(np.uint8)
        out.append(f)
    return out


def _landmarks(frames: list[np.ndarray]) -> np.ndarray:
    with HandTracker(mode="video") as tracker:
        return np.stack([tracker.process(enhance(f), int(i * 1000 / FPS))[0] for i, f in enumerate(frames)])


def _trim(clip: np.ndarray, kind: str) -> np.ndarray:
    """Letters: frames with a hand. Words/sentences: from the first to the last frame with a hand
    (words keep 0.3 s either side, like a camera recording that starts a moment early)."""
    has = ~np.isnan(clip[:, :, 0, 0]).all(axis=1)
    if kind == "static":
        return clip[has]
    first, last = int(np.argmax(has)), len(has) - int(np.argmax(has[::-1]))
    if kind == "dynamic":
        pad = int(0.3 * FPS)
        first, last = max(0, first - pad), min(len(clip), last + pad)
    return clip[first:last]


def add_video(kind: str, label: str, path: str | Path, filename: str, who: str = "") -> dict:
    """Save training samples from one uploaded video. Returns what was saved, or an error."""
    frames, fps = read_frames(path)
    if not frames:
        return {"file": filename, "error": "Could not read this video. Use an MP4 or WEBM file."}
    first = _landmarks(_variant(frames, fps, *VARIANTS[0]))
    if int((~np.isnan(first[:, :, 0, 0]).all(axis=1)).sum()) < 5:
        return {"file": filename, "error": "No hands were found in this video. Both hands should be in the frame."}

    stamp = f"{time.strftime('%Y%m%d-%H%M%S')}-{int(time.time() * 1000) % 1000:03d}"
    saved = None
    for i, v in enumerate(VARIANTS):
        clip = first if i == 0 else _landmarks(_variant(frames, fps, *v))
        clip = _trim(clip, kind)
        if len(clip) < 5:
            continue
        saved = D.save_recording(kind, label, clip, who, name=f"{stamp}-upload", copy=i)
    if saved is None:
        return {"file": filename, "error": "No hands were found in this video."}

    folder = VIDEOS_DIR / kind / saved.parent.name          # the cleaned label, e.g. s_well_done
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, folder / f"{saved.name.split(D.COPY_MARK)[0]}{Path(filename).suffix.lower() or '.mp4'}")
    return {"file": filename, "label": saved.parent.name, "samples": len(VARIANTS)}


def uploaded_videos(kind: str, limit: int = 12) -> list[tuple[str, Path]]:
    """(label, video path) of the newest uploaded videos for this model, newest first."""
    root = VIDEOS_DIR / kind
    if not root.exists():
        return []
    files = [(d.name, f) for d in root.iterdir() if d.is_dir() for f in d.iterdir() if f.is_file()]
    return sorted(files, key=lambda x: x[1].name, reverse=True)[:limit]
