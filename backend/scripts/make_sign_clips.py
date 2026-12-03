"""Makes the short "how to sign it" video clips shown in the Sign guide.

For every sentence (ISL-CSLTR) and word (INCLUDE Greetings) it takes one
example video, shrinks it to a small silent MP4 plus a poster image, and writes
frontend/public/clips/manifest.json. Run once after downloading the datasets:

    python -m scripts.make_sign_clips
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import tempfile
import zipfile
from fractions import Fraction
from pathlib import Path

import av
import cv2

from signvision import config as C
from signvision import data as D
from signvision.sentences import label_for, text_for

OUT = C.FRONTEND_DIST.parent / "public" / "clips"
CSLTR_ZIP = C.DATA_DIR / "raw" / "isl_csltr" / "ISL_CSLRT_Corpus.zip"
INCLUDE_DIR = C.DATA_DIR / "raw" / "include" / "extracted" / "Greetings"
VIDEO_EXT = (".mp4", ".mov", ".avi", ".mkv")


def transcode(src: Path, dst: Path, width: int, fps: int, max_seconds: float, crf: int = 23) -> bool:
    """H.264 MP4 (plays in every browser) + JPEG poster from the middle frame.

    Kept sharp enough to be recognised: people download these clips and upload them on the Translate
    page, and the hand tracker misses small, blurry hands (the app analyses frames up to 640 px wide).
    """
    cap = cv2.VideoCapture(str(src))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30
    frames = []
    while len(frames) < max_seconds * src_fps:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    if len(frames) < 5:
        return False
    step = max(1, round(src_fps / fps))
    frames = frames[::step]
    rate = Fraction(src_fps).limit_denominator(1001) / step     # real speed (25 fps / 2 = 12.5, not 15)
    h0, w0 = frames[0].shape[:2]
    h = int(round(h0 * width / w0 / 2) * 2)
    out = av.open(str(dst), "w", options={"movflags": "+faststart"})
    st = out.add_stream("libx264", rate=rate)
    st.width, st.height, st.pix_fmt = width, h, "yuv420p"
    st.options = {"crf": str(crf), "preset": "veryslow", "profile": "main"}
    for f in frames:
        rgb = cv2.cvtColor(cv2.resize(f, (width, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        for pk in st.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")):
            out.mux(pk)
    for pk in st.encode(None):
        out.mux(pk)
    out.close()
    mid = cv2.resize(frames[len(frames) // 2], (width, h), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(dst.with_suffix(".jpg")), mid, [cv2.IMWRITE_JPEG_QUALITY, 78])
    return True


def sentence_sources(z: zipfile.ZipFile) -> dict[str, list[str]]:
    """Sentence folder -> its videos, most typical first (closest to the median file size).

    Some takes in the corpus are cut to 1-2 seconds and miss part of the sentence; the median file is a
    normal, complete take."""
    found: dict[str, list[zipfile.ZipInfo]] = {}
    for info in sorted(z.infolist(), key=lambda i: i.filename):
        parts = info.filename.split("/")
        if "Videos_Sentence_Level" in parts and info.filename.lower().endswith(VIDEO_EXT) and len(parts) >= 3:
            found.setdefault(parts[-2], []).append(info)
    out = {}
    for folder, infos in found.items():
        median = sorted(i.file_size for i in infos)[len(infos) // 2]
        out[folder] = [i.filename for i in sorted(infos, key=lambda i: (abs(i.file_size - median), i.filename))]
    return out


def recognised(translator, clip: Path, label: str) -> bool:
    """Does the app read this guide clip as its sentence, confidently? (True if no model to ask.)"""
    if translator is None or translator.sentence is None:
        return True
    from signvision.engine import predict_video
    r = predict_video(translator, str(clip), "sentences")
    return bool(r.get("clip_top")) and r["clip_top"][0]["label"] == label and bool(r.get("confident"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--crf", type=int, default=23, help="H.264 quality: lower is sharper and bigger")
    ap.add_argument("--force", action="store_true", help="remake (overwrite) clips that already exist")
    ap.add_argument("--no-check", action="store_true",
                    help="don't check that the app recognises each sentence clip (just use the most typical take)")
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--max-seconds", type=float, default=8.0)
    ap.add_argument("--sentences-dir", help="a folder with one sub-folder of videos per sentence "
                                             "(instead of reading the ISL-CSLTR zip)")
    args = ap.parse_args()
    (OUT / "sentences").mkdir(parents=True, exist_ok=True)
    (OUT / "words").mkdir(parents=True, exist_ok=True)
    manifest = {"sentences": [], "words": []}
    old = json.loads((OUT / "manifest.json").read_text()) if (OUT / "manifest.json").exists() else {}

    dropped = D.dropped_sentences()          # sentences the model can't recognise reliably: no guide clip

    def add_sentence(folder: str, get_video):
        label = label_for(folder)
        if label in dropped:
            return
        dst = OUT / "sentences" / f"{label}.mp4"
        if (args.force or not dst.exists()) and not transcode(get_video(), dst, args.width, args.fps, args.max_seconds, args.crf):
            print("  skipped (unreadable):", folder)
            return
        manifest["sentences"].append({"label": label, "text": text_for(folder),
                                      "video": f"/clips/sentences/{label}.mp4",
                                      "poster": f"/clips/sentences/{label}.jpg"})
        print(f"  sentence: {text_for(folder)}", flush=True)

    if args.sentences_dir:
        for folder in sorted(p for p in Path(args.sentences_dir).iterdir() if p.is_dir()):
            vids = sorted(v for v in folder.iterdir() if v.suffix.lower() in VIDEO_EXT)
            if vids:
                add_sentence(folder.name, lambda v=vids[0]: v)
    elif CSLTR_ZIP.exists() and zipfile.is_zipfile(CSLTR_ZIP):
        with zipfile.ZipFile(CSLTR_ZIP) as z, tempfile.TemporaryDirectory() as tmp:
            translator = None
            if not args.no_check:
                from signvision.engine import Translator
                translator = Translator()
            for folder, members in sentence_sources(z).items():
                label = label_for(folder)
                if label in dropped:
                    continue
                dst = OUT / "sentences" / f"{label}.mp4"
                if args.force or not dst.exists():
                    # the guide shows a typical take that the app itself recognises, so people who
                    # download it and upload it on the Photo or video page get the right sentence
                    chosen = None
                    for member in members:
                        src = Path(tmp) / Path(member).name
                        with z.open(member) as fi, open(src, "wb") as fo:
                            shutil.copyfileobj(fi, fo)
                        ok = transcode(src, dst, args.width, args.fps, args.max_seconds, args.crf)
                        src.unlink()
                        if ok and recognised(translator, dst, label):
                            chosen = member
                            break
                    if chosen is None:           # none recognised confidently: use the most typical take
                        src = Path(tmp) / Path(members[0]).name
                        with z.open(members[0]) as fi, open(src, "wb") as fo:
                            shutil.copyfileobj(fi, fo)
                        ok = transcode(src, dst, args.width, args.fps, args.max_seconds, args.crf)
                        src.unlink()
                        if not ok:
                            print("  skipped (unreadable):", folder)
                            continue
                        print("  note: the app is not sure about any take of", folder)
                manifest["sentences"].append({"label": label, "text": text_for(folder),
                                              "video": f"/clips/sentences/{label}.mp4",
                                              "poster": f"/clips/sentences/{label}.jpg"})
                print(f"  sentence: {text_for(folder)}")
    else:
        print("ISL-CSLTR not found (or still downloading) at", CSLTR_ZIP)
        manifest["sentences"] = [x for x in old.get("sentences", [])
                                 if (OUT / x["video"].removeprefix("/clips/")).exists()]

    if INCLUDE_DIR.exists():
        for folder in sorted(p for p in INCLUDE_DIR.iterdir() if p.is_dir()):
            label = D.clean_label(folder.name, "dynamic")
            vids = sorted(p for p in folder.iterdir() if p.suffix.lower() in VIDEO_EXT)
            dst = OUT / "words" / f"{label}.mp4"
            if vids and ((dst.exists() and not args.force) or transcode(vids[0], dst, args.width, args.fps, args.max_seconds, args.crf)):
                manifest["words"].append({"label": label, "text": C.display_label(label),
                                          "video": f"/clips/words/{label}.mp4",
                                          "poster": f"/clips/words/{label}.jpg"})
                print(f"  word: {label}")
    else:                                   # words dataset not here: keep the word clips already made
        manifest["words"] = [w for w in old.get("words", []) if (OUT / w["video"].removeprefix("/clips/")).exists()]

    manifest["sentences"].sort(key=lambda s: s["text"].lower())
    manifest["credits"] = {
        "sentences": "ISL-CSLTR, Elakkiya R. & Natarajan B. (2021), Mendeley Data, doi:10.17632/kcmpdxky7p.1, CC BY 4.0",
        "words": "INCLUDE, Sridhar et al. (2020), Zenodo, doi:10.5281/zenodo.4010759, CC BY 4.0",
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1))
    size = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file()) / 1e6
    print(f"{len(manifest['sentences'])} sentences, {len(manifest['words'])} words, {size:.1f} MB -> {OUT}")


if __name__ == "__main__":
    main()
