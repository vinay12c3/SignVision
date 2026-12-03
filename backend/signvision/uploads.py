"""Training samples from uploaded videos (Record page -> "Upload videos"), and the videos of the
user's own signs shown in the Sign guide.

One video becomes several recordings: the video itself plus a few copies played slightly faster or
slower, zoomed, shifted and brighter or darker, the way real retakes differ. All copies of one video
share one recording group, so training never tests the model on a copy of a video it learned from.
A playable copy of every uploaded video and camera recording is kept in data/own/videos (named like
its recording, with a poster image), for the Sign guide and to show how the trained model reads it.
"""
from __future__ import annotations

import itertools
import time
from fractions import Fraction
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
VIDEO_EXT = {".mp4", ".webm", ".mov", ".m4v", ".avi", ".mkv"}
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

    save_video(frames, fps, VIDEOS_DIR / kind / saved.parent.name / f"{D.recording_id(saved.stem)}.mp4", len(frames))
    return {"file": filename, "label": saved.parent.name, "samples": len(VARIANTS)}


def save_video(frames, fps: float, path: Path, count: int | None = None) -> Path | None:
    """Small H.264 MP4 (plays in every browser) + a JPEG poster from the middle frame.

    `frames` may be a list or an iterator (then pass `count` for the poster); frames are shrunk and
    encoded one at a time, so memory stays small however long the video is."""
    if count is None and isinstance(frames, list):
        count = len(frames)
    mid = (count or 0) // 2
    frames = iter(frames)
    first = next(frames, None)
    if first is None:
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = first.shape[:2]
    k = min(1.0, MAX_WIDTH / w)
    w2, h2 = max(2, int(w * k) // 2 * 2), max(2, int(h * k) // 2 * 2)       # H.264 needs even sizes

    def small():
        for f in itertools.chain([first], frames):          # one frame at a time
            if f.shape[:2] == (h, w):
                yield cv2.resize(f, (w2, h2), interpolation=cv2.INTER_AREA)

    poster, n = None, 0
    try:
        import av
        out = av.open(str(path), "w", options={"movflags": "+faststart"})
        st = out.add_stream("libx264", rate=Fraction(fps).limit_denominator(1001))
        st.width, st.height, st.pix_fmt = w2, h2, "yuv420p"
        st.options = {"crf": "26", "preset": "veryfast"}
        for f in small():
            if n == 0 or n == mid:
                poster = f
            n += 1
            for pk in st.encode(av.VideoFrame.from_ndarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), format="rgb24")):
                out.mux(pk)
        for pk in st.encode(None):
            out.mux(pk)
        out.close()
    except Exception:                          # no H.264 encoder: OpenCV's (may not play in every browser)
        vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w2, h2))
        for f in small():
            if n == 0 or n == mid:
                poster = f
            n += 1
            vw.write(f)
        vw.release()
    if poster is not None:
        cv2.imwrite(str(path.with_suffix(".jpg")), poster, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return path


def _videos(folder: Path) -> list[Path]:
    return [f for f in folder.iterdir() if f.is_file() and f.suffix.lower() in VIDEO_EXT] if folder.is_dir() else []


def uploaded_videos(kind: str, limit: int = 12) -> list[tuple[str, Path]]:
    """(label, video path) of the newest videos (uploads and camera recordings) for this model, newest first."""
    root = VIDEOS_DIR / kind
    if not root.exists():
        return []
    files = [(d.name, f) for d in root.iterdir() if d.is_dir() for f in _videos(d)]
    return sorted(files, key=lambda x: x[1].name, reverse=True)[:limit]


def own_signs() -> list[dict]:
    """Every sign the user has a video of, with its newest video (for the Sign guide), newest first."""
    texts = D.sentence_texts()
    out = []
    for kind in C.KINDS:
        root = VIDEOS_DIR / kind
        for d in sorted(root.iterdir()) if root.exists() else []:
            vids = sorted(_videos(d), key=lambda f: f.name)
            if not vids:
                continue
            v = vids[-1]
            out.append({"kind": kind, "label": d.name, "count": len(vids), "newest": v.stem,
                        "text": texts.get(d.name, d.name) if kind == "sentence" else C.display_label(d.name),
                        "video": f"/api/own-videos/{kind}/{d.name}/{v.name}",
                        "poster": f"/api/own-videos/{kind}/{d.name}/{v.stem}.jpg" if v.with_suffix(".jpg").exists() else ""})
    return sorted(out, key=lambda x: x["newest"], reverse=True)
