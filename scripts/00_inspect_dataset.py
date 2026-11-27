"""
Quick check of the REHAB24-6 download. Lists the videos of each camera, opens a few of them
and prints some counts from Segmentation.csv (per exercise, label and person).

    python scripts/00_inspect_dataset.py --data data/REHAB24-6
"""
import argparse
import re
from pathlib import Path

import cv2
import pandas as pd

VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv"}
EXERCISES = {1: "Arm abduction", 2: "Arm VW", 3: "Push-ups",
             4: "Leg abduction", 5: "Leg lunge", 6: "Squats"}


def camera_of(path: Path) -> str:
    m = re.search(r"(?:cam(?:era)?)[ _-]?(17|18)", str(path), flags=re.IGNORECASE)
    return f"cam{m.group(1)}" if m else "unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--probe", type=int, default=3, help="videos per camera to open with OpenCV")
    args = ap.parse_args()

    # videos
    videos = sorted(p for p in args.data.rglob("*") if p.suffix.lower() in VIDEO_EXT)
    print(f"{len(videos)} video files in {args.data}")
    by_cam = {}
    for v in videos:
        by_cam.setdefault(camera_of(v), []).append(v)
    for cam, vs in sorted(by_cam.items()):
        print(f"\n{cam}: {len(vs)} files, for example")
        for v in vs[:5]:
            print("   ", v.relative_to(args.data))

    # open a few videos
    print("\nVideo properties:")
    for cam, vs in sorted(by_cam.items()):
        for v in vs[: args.probe]:
            cap = cv2.VideoCapture(str(v))
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cap.release()
            dur = n / fps if fps else float("nan")
            print(f"  {v.name}: {n} frames, {fps:.2f} fps, {w}x{h}, {dur:.1f} s")

    # segmentation file
    seg_path = args.data / "Segmentation.csv"
    if not seg_path.exists():
        print(f"\n{seg_path} not found")
        return
    seg = pd.read_csv(seg_path, sep=None, engine="python")  # separator can be , or ;
    seg.columns = [c.strip() for c in seg.columns]
    print(f"\nSegmentation.csv: {len(seg)} rows")
    print("columns:", list(seg.columns))
    print(seg.head(5).to_string())

    if {"exercise_id", "correctness"} <= set(seg.columns):
        t = pd.crosstab(seg["exercise_id"].map(lambda e: f"{e} {EXERCISES.get(e, '?')}"),
                        seg["correctness"].map({1: "correct", 0: "incorrect"}),
                        margins=True)
        print("\nRepetitions per exercise x correctness:\n", t.to_string())

    if "person_id" in seg.columns:
        print("\nRepetitions per person:\n",
              seg.groupby("person_id").size().to_string())

    for flag in ["mocap_erroneous", "lights_on", "cam17_orientation",
                 "extra_person_in_cam17", "extra_person_in_cam18", "exercise_subtype"]:
        if flag in seg.columns:
            print(f"\n{flag}:\n", seg[flag].value_counts(dropna=False).to_string())

    if {"first_frame", "last_frame"} <= set(seg.columns):
        L = seg["last_frame"] - seg["first_frame"] + 1
        print(f"\nRepetition length (frames @30fps): min {L.min()}, median {L.median():.0f}, "
              f"max {L.max()} (median {L.median()/30:.2f} s)")

    if "video_id" in seg.columns:
        print(f"\nUnique video_id values ({seg['video_id'].nunique()}), first 10:",
              sorted(seg["video_id"].unique())[:10])


if __name__ == "__main__":
    main()
