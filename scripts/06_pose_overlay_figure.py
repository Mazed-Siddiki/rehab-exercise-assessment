"""
Figure 0: checks that MediaPipe follows the person doing the exercise and not a second person
in the room.

It uses repetitions where the dataset says another person is visible in camera 17
(extra_person_in_cam17 >= 2). On these frames MediaPipe is run again with up to two people.
A frame is used when one detection matches the skeleton saved in step 1 and the other one
stands next to that person. The figure draws the saved step 1 skeleton (not a new detection)
and a yellow box around the second person. Exercises without a good frame are left out.
Faces are shown as in the public dataset; add --blur-faces to blur them.

    python scripts/06_pose_overlay_figure.py --videos data/REHAB24-6/videos --pose outputs/pose/cam17 \
        --seg data/REHAB24-6/Segmentation.csv --model models/pose_landmarker_full.task \
        --out figures/fig0_pose_overlay.png
"""
import argparse
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mediapipe as mp
import numpy as np
import pandas as pd
from mediapipe.tasks.python import BaseOptions, vision

EX_NAMES = {1: "Arm abduction", 2: "Arm VW", 3: "Push-ups",
            4: "Leg abduction", 5: "Leg lunge", 6: "Squats"}
USED = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]           # the 12 joints used in step 2
BONES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
         (23, 25), (25, 27), (24, 26), (26, 28), (27, 29), (29, 31), (27, 31), (28, 30), (30, 32), (28, 32),
         (15, 17), (15, 19), (15, 21), (16, 18), (16, 20), (16, 22)]
FACE = list(range(0, 11))
FRAME_BASE = 1                     # Segmentation.csv counts frames from 1
WIDTH = 960                        # smaller frames: faster and a lighter PNG
SAME_PERSON = 0.06                 # max mean landmark distance (in image units) to count as the same person
CONF = 0.3                         # lower than in step 1 (0.5), to also find a person in the dark background


def resize(bgr):
    s = WIDTH / bgr.shape[1]
    return cv2.resize(bgr, (WIDTH, int(round(bgr.shape[0] * s))), interpolation=cv2.INTER_AREA)


def two_person_landmarker(model):
    opts = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model)),
        running_mode=vision.RunningMode.IMAGE, num_poses=2,
        min_pose_detection_confidence=CONF, min_pose_presence_confidence=CONF)
    return vision.PoseLandmarker.create_from_options(opts)


def second_person(lm, rgb, saved_xy):
    """Detect up to two people. If one of them is the saved step 1 person, return the other one
    (33 x 3 array: x, y, visibility). Otherwise return None."""
    res = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
    if len(res.pose_landmarks) < 2:
        return None
    poses = [np.array([[p.x, p.y, p.visibility] for p in pl]) for pl in res.pose_landmarks]
    dist = [np.nanmean(np.linalg.norm(q[:, :2] - saved_xy, axis=1)) for q in poses]
    i = int(np.argmin(dist))
    if dist[i] > SAME_PERSON:                     # none of them is the step 1 person
        return None
    other = poses[1 - i]
    # the other person must stand next to the tracked one. With low confidence MediaPipe sometimes
    # finds the same person twice, so shoulders and hips must be outside the tracked person and
    # the boxes may overlap by at most 30 percent
    tx0, tx1 = np.nanmin(saved_xy[:, 0]) - 0.02, np.nanmax(saved_xy[:, 0]) + 0.02
    core = other[[11, 12, 23, 24], 0]
    if np.any((core > tx0) & (core < tx1)):
        return None
    vis = other[other[:, 2] >= 0.5, 0]
    if len(vis):
        ox0, ox1 = vis.min(), vis.max()
        overlap = max(0.0, min(ox1, tx1) - max(ox0, tx0))
        if overlap > 0.3 * max(ox1 - ox0, 1e-6):
            return None
    return other


def box_of(q, w, h, min_vis=0.5):
    v = q[q[:, 2] >= min_vis]
    if len(v) < 6:                                # too little of the person visible
        return None
    x0, x1 = np.clip([v[:, 0].min(), v[:, 0].max()], 0, 1) * w
    y0, y1 = np.clip([v[:, 1].min(), v[:, 1].max()], 0, 1) * h
    pad = 0.04 * h
    return (max(0, x0 - pad), max(0, y0 - 2 * pad), min(w, x1 + pad) - max(0, x0 - pad),
            min(h, y1 + pad) - max(0, y0 - 2 * pad))


def find_frame(seg, e, videos, pose_dir, lm, step=15, max_reps=25):
    """Pick the frame for exercise e where the box of the second person is the tallest."""
    reps = (seg[(seg.exercise_id == e) & (seg.extra_person_in_cam17 >= 2)]
            .sort_values(["extra_person_in_cam17", "video_id", "repetition_number"],
                         ascending=[False, True, True]).head(max_reps))
    best = None
    for r in reps.itertuples(index=False):
        pose = np.load(pose_dir / f"{r.video_id}-Camera17-30fps.npz")
        cap = cv2.VideoCapture(str(next(videos.rglob(f"{r.video_id}-Camera17-30fps.mp4"))))
        a, b = int(r.first_frame) - FRAME_BASE, int(r.last_frame) - FRAME_BASE
        cap.set(cv2.CAP_PROP_POS_FRAMES, a)
        for idx in range(a, b + 1):               # read every frame, but only check every step-th one
            if (idx - a) % step:
                if not cap.grab():
                    break
                continue
            ok, bgr = cap.read()
            if not ok:
                break
            if idx >= len(pose["detected"]) or not pose["detected"][idx]:
                continue
            rgb = cv2.cvtColor(resize(bgr), cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            other = second_person(lm, rgb, pose["image"][idx][:, :2])
            if other is None:
                continue
            box = box_of(other, w, h)
            if box is not None and (best is None or box[3] > best[3][3]):
                best = (r, idx, rgb, box, other)
        cap.release()
    return best


def blur_box(img, x0, y0, x1, y1):
    h, w = img.shape[:2]
    x0, y0, x1, y1 = max(0, int(x0)), max(0, int(y0)), min(w, int(x1)), min(h, int(y1))
    if x1 > x0 and y1 > y0:
        k = max(31, (min(x1 - x0, y1 - y0) // 2) * 2 + 1)
        img[y0:y1, x0:x1] = cv2.GaussianBlur(img[y0:y1, x0:x1], (k, k), 0)


def blur_face_landmarks(img, xy):
    h, w = img.shape[:2]
    f = xy[FACE] * [w, h]
    f = f[~np.isnan(f).any(1)]
    if len(f):
        cx, cy = f[:, 0].mean(), f[:, 1].mean()
        r = max(np.ptp(f[:, 0]), np.ptp(f[:, 1]), 0.025 * w) * 1.4
        blur_box(img, cx - r, cy - r, cx + r, cy + r)


def blur_other_faces(img):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    for name in ["haarcascade_frontalface_default.xml", "haarcascade_profileface.xml"]:
        det = cv2.CascadeClassifier(cv2.data.haarcascades + name)
        for (x, y, fw, fh) in det.detectMultiScale(gray, 1.1, 5, minSize=(20, 20)):
            blur_box(img, x - 0.2 * fw, y - 0.2 * fh, x + 1.2 * fw, y + 1.2 * fh)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True, type=Path)
    ap.add_argument("--pose", required=True, type=Path)
    ap.add_argument("--seg", required=True, type=Path)
    ap.add_argument("--model", default=Path("models/pose_landmarker_full.task"), type=Path)
    ap.add_argument("--out", default=Path("figures/fig0_pose_overlay.png"), type=Path)
    ap.add_argument("--blur-faces", action="store_true", help="blur the faces in the figure")
    args = ap.parse_args()

    seg = pd.read_csv(args.seg, sep=None, engine="python")
    hits = []
    with two_person_landmarker(args.model) as lm:
        for e in range(1, 7):
            hit = find_frame(seg, e, args.videos, args.pose, lm)
            if hit is None:
                print(f"Ex{e} ({EX_NAMES[e]}): no frame with a clearly separate second person; not shown")
            else:
                hits.append((e, hit))
    if not hits:
        raise SystemExit("no suitable frames found")

    # only exercises with a verified two-person frame are shown (2 columns)
    ncol = 2 if len(hits) > 1 else 1
    nrow = -(-len(hits) // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(7.5 * ncol, 4.6 * nrow + 0.9), squeeze=False)
    for ax in axes.flat[len(hits):]:
        ax.axis("off")
    for ax, (e, hit) in zip(axes.flat, hits):
        r, idx, img, (x, y, bw, bh), other = hit
        h, w = img.shape[:2]
        saved = np.load(args.pose / f"{r.video_id}-Camera17-30fps.npz")["image"][idx][:, :2]
        pts = saved * [w, h]

        img = img.copy()
        if args.blur_faces:
            blur_face_landmarks(img, saved)
            blur_face_landmarks(img, other[:, :2])
            blur_other_faces(img)
        ax.imshow(img)
        ax.add_patch(plt.Rectangle((x, y), bw, bh, fill=False, ec="#ffd600", lw=2, ls="dashed"))
        for a_, b_ in BONES:
            ax.plot(pts[[a_, b_], 0], pts[[a_, b_], 1], color="#00e5ff", lw=2, alpha=0.9)
        rest = [i for i in range(33) if i not in USED and i not in FACE]
        ax.scatter(pts[rest, 0], pts[rest, 1], s=6, c="white", zorder=3)
        ax.scatter(pts[USED, 0], pts[USED, 1], s=38, c="#ff3d00", edgecolors="white",
                   linewidths=0.8, zorder=4)
        ax.set_xlim(0, w); ax.set_ylim(h, 0)
        ax.set_title(f"{EX_NAMES[e]}\n{r.video_id}, frame {idx}, {r.cam17_orientation}, "
                     f"lights {'on' if r.lights_on else 'off'}", fontsize=9.5)
        ax.text(0.01, 0.02, "second person (yellow box) not tracked", transform=ax.transAxes,
                fontsize=8.5, color="white", bbox=dict(facecolor="black", alpha=0.55, pad=2, edgecolor="none"))
        ax.axis("off")
        print(f"Ex{e}: {r.video_id} rep {r.repetition_number} frame {idx}  "
              f"second person box x={x:.0f} y={y:.0f} w={bw:.0f} h={bh:.0f}")

    fig.suptitle("MediaPipe Pose (step 1) drawn on the same video frame: it follows the exerciser, "
                 "not the second person\n(orange = the 12 joints used in the analysis"
                 + ("; faces blurred)" if args.blur_faces else ")"),
                 fontsize=11.5)
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=1 - 0.9 / fig.get_figheight(),
                        wspace=0.03, hspace=0.22)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=130)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
