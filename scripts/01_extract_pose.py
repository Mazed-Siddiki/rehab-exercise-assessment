"""
Runs MediaPipe Pose Landmarker on the videos and saves the 33 landmarks of every frame.

mediapipe 0.10.30 and newer no longer have mp.solutions.pose, so this uses PoseLandmarker
from the Tasks API in VIDEO mode. Put the model file (about 9 MB) in models/:
https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task

    python scripts/01_extract_pose.py --videos data/REHAB24-6/videos \
        --model models/pose_landmarker_full.task --out outputs/pose --camera cam17

For a quick test, add --limit-videos 2 --max-frames 300.

One .npz file per video with: world (T, 33, 3) in metres with the hips at the origin (this is
what the next steps use), image (T, 33, 3) in image coordinates, vis (T, 33), detected (T,),
fps and source. Frames where no person is found are NaN. Videos that are already done are
skipped, so the script can be stopped and started again.
"""
import argparse
import re
import time
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv"}
N_LM = 33


def camera_of(path: Path) -> str:
    m = re.search(r"(?:cam(?:era)?)[ _-]?(17|18)", str(path), flags=re.IGNORECASE)
    return f"cam{m.group(1)}" if m else "unknown"


def make_landmarker(model_path: Path):
    opts = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return vision.PoseLandmarker.create_from_options(opts)


def extract_video(video: Path, model_path: Path, max_frames=None):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_hint = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if max_frames:
        n_hint = min(n_hint, max_frames) if n_hint > 0 else max_frames

    world, image, vis, det = [], [], [], []
    # new landmarker for each video, because VIDEO mode needs increasing timestamps
    with make_landmarker(model_path) as lm:
        i = 0
        while True:
            ok, frame_bgr = cap.read()
            if not ok or (max_frames and i >= max_frames):
                break
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts_ms = int(round(i * 1000.0 / fps))
            res = lm.detect_for_video(mp_img, ts_ms)

            if res.pose_world_landmarks:
                w = res.pose_world_landmarks[0]
                n = res.pose_landmarks[0]
                world.append([[p.x, p.y, p.z] for p in w])
                image.append([[p.x, p.y, p.z] for p in n])
                vis.append([p.visibility if p.visibility is not None else np.nan for p in n])
                det.append(True)
            else:
                world.append(np.full((N_LM, 3), np.nan))
                image.append(np.full((N_LM, 3), np.nan))
                vis.append(np.full(N_LM, np.nan))
                det.append(False)
            i += 1
            if i % 500 == 0:
                print(f"    frame {i}/{n_hint}", flush=True)
    cap.release()

    return dict(world=np.asarray(world, np.float32),
                image=np.asarray(image, np.float32),
                vis=np.asarray(vis, np.float32),
                detected=np.asarray(det, bool),
                fps=np.float32(fps),
                source=str(video))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True, type=Path)
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--camera", default="cam17", choices=["cam17", "cam18", "all"])
    ap.add_argument("--limit-videos", type=int, default=None)
    ap.add_argument("--max-frames", type=int, default=None)
    args = ap.parse_args()

    if not args.model.exists():
        raise SystemExit(f"model not found: {args.model} (see download link at top of script)")

    vids = sorted(p for p in args.videos.rglob("*") if p.suffix.lower() in VIDEO_EXT)
    if args.camera != "all":
        vids = [v for v in vids if camera_of(v) == args.camera]
    if args.limit_videos:
        vids = vids[: args.limit_videos]
    print(f"{len(vids)} videos to process (camera={args.camera})")

    summary = []
    t_all = time.time()
    for k, v in enumerate(vids, 1):
        out_dir = args.out / camera_of(v)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / f"{v.stem}.npz"
        if out_file.exists() and not args.max_frames:
            print(f"[{k}/{len(vids)}] skip {v.name} (done)")
            continue
        print(f"[{k}/{len(vids)}] {v.name}")
        t0 = time.time()
        r = extract_video(v, args.model, args.max_frames)
        dt = time.time() - t0
        np.savez_compressed(out_file, **r)
        T, rate = len(r["detected"]), r["detected"].mean() * 100 if len(r["detected"]) else 0
        print(f"    {T} frames in {dt:.1f} s ({T/dt:.1f} fps), person detected in {rate:.1f}% of frames")
        summary.append((v.name, T, rate, T / dt))

    if summary:
        print("\nSummary:")
        for name, T, rate, f in summary:
            flag = "  (check this one)" if rate < 95 else ""
            print(f"{name:40s} {T:6d} frames  det {rate:5.1f}%  {f:5.1f} fps{flag}")
        print(f"total time {time.time()-t_all:.0f} s")


if __name__ == "__main__":
    main()
