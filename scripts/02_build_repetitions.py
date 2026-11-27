"""
Builds the repetition dataset from the pose files and Segmentation.csv.

For each repetition: cut its frames (the csv counts frames from 1), keep 12 joints and flip y so
it points up, check for missed frames and big hip jumps, fill small gaps, and normalise. That means
hips at the origin, divide by the median torso length, turn the body so the hips face the camera,
and mirror the left side versions of exercises 4 and 5. At the end every repetition is resampled
to 60 time steps.

    python scripts/02_build_repetitions.py --pose outputs/pose/cam17 \
        --seg data/REHAB24-6/Segmentation.csv --out outputs/dataset_cam17_v2.npz

The .npz file has X with shape (N, 60, 12, 3), the labels, and some information per repetition
(exercise, person, duration, torso length, rotation, quality checks). A csv file with one row
per repetition is saved next to it.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

KEEP = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
JOINT_NAMES = ["L_shoulder", "R_shoulder", "L_elbow", "R_elbow", "L_wrist", "R_wrist",
               "L_hip", "R_hip", "L_knee", "R_knee", "L_ankle", "R_ankle"]
# indices inside the 12-joint array
LS, RS, LH, RH = 0, 1, 6, 7
MIRROR_SWAP = [1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10]      # swap left and right
LEFT_SUBTYPES = {"left leg", "front leg left"}

EX_NAMES = {1: "Arm abduction", 2: "Arm VW", 3: "Push-ups",
            4: "Leg abduction", 5: "Leg lunge", 6: "Squats"}


def interpolate_gaps(a):
    """Fill NaN frames by linear interpolation in time (start and end use the nearest value)."""
    T = a.shape[0]
    flat = a.reshape(T, -1)
    t = np.arange(T)
    ok = ~np.isnan(flat[:, 0])
    if ok.sum() == 0:
        return None
    out = np.empty_like(flat)
    for c in range(flat.shape[1]):
        out[:, c] = np.interp(t, t[ok], flat[ok, c])
    return out.reshape(a.shape)


def resample(a, T_out):
    """Resample (T, J, 3) to (T_out, J, 3). New step k comes from old position k*(T-1)/(T_out-1)."""
    T = a.shape[0]
    pos = np.linspace(0, T - 1, T_out)
    i0 = np.floor(pos).astype(int)
    i1 = np.minimum(i0 + 1, T - 1)
    f = (pos - i0)[:, None, None]
    return (1 - f) * a[i0] + f * a[i1]


def normalise(rep, mirror):
    """rep: (T, 12, 3), y up, hip-centred. Returns rep_norm, torso_len, yaw_deg."""
    mid_sh = (rep[:, LS] + rep[:, RS]) / 2
    mid_hip = (rep[:, LH] + rep[:, RH]) / 2
    rep = rep - mid_hip[:, None, :]                       # exact hip centring
    torso = float(np.median(np.linalg.norm(mid_sh - mid_hip, axis=1)))
    rep = rep / torso                                      # size

    v = (rep[:, LH] - rep[:, RH]).mean(axis=0)             # from right hip to left hip, averaged
    th = np.arctan2(v[2], v[0])                            # angle in the x-z (ground) plane
    c, s = np.cos(th), np.sin(th)
    x, y, z = rep[..., 0], rep[..., 1], rep[..., 2]
    rep = np.stack([x * c + z * s, y, -x * s + z * c], axis=-1)   # rotate by -th about y

    if mirror:
        rep = rep[:, MIRROR_SWAP].copy()
        rep[..., 0] *= -1
    return rep, torso, float(np.degrees(th))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pose", required=True, type=Path, help="folder with <video>.npz from step 1")
    ap.add_argument("--seg", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--camera-suffix", default="-Camera17-30fps")
    ap.add_argument("--T", type=int, default=60)
    ap.add_argument("--max-missing", type=float, default=0.20, help="drop rep if more frames missed")
    ap.add_argument("--max-jump", type=float, default=0.10, help="flag rep if hip jumps more (image width)")
    ap.add_argument("--frame-base", type=int, default=1, choices=[0, 1],
                    help="1 if Segmentation.csv counts frames from 1 (default), 0 if from 0")
    args = ap.parse_args()

    seg = pd.read_csv(args.seg, sep=None, engine="python")
    seg.columns = [c.strip() for c in seg.columns]
    cache, rows = {}, []
    X = []
    for r in seg.itertuples(index=False):
        f = args.pose / f"{r.video_id}{args.camera_suffix}.npz"
        rec = dict(video_id=r.video_id, rep=int(r.repetition_number), exercise=int(r.exercise_id),
                   person=int(r.person_id), correct=int(r.correctness),
                   orientation=str(r.cam17_orientation), subtype=str(r.exercise_subtype),
                   lights_on=int(r.lights_on), extra_person=int(r.extra_person_in_cam17),
                   duration_s=(r.last_frame - r.first_frame + 1) / 30.0)
        if not f.exists():
            rec.update(keep=False, reason="no pose file"); rows.append(rec)
            X.append(np.full((args.T, 12, 3), np.nan, np.float32)); continue
        if f not in cache:
            cache[f] = np.load(f)
        d = cache[f]
        # Segmentation.csv counts frames from `frame_base` (1 by default: no rep starts at 0,
        # and some reps end exactly at the last frame). Convert to 0-based Python indices.
        n_video = len(d["detected"])
        a = int(r.first_frame) - args.frame_base
        b = int(r.last_frame) - args.frame_base + 1            # exclusive end
        clipped = max(0, b - n_video)
        b = min(b, n_video)
        rec.update(clipped_frames=clipped)
        if b - a < 10:
            rec.update(keep=False, reason="fewer than 10 frames inside the video"); rows.append(rec)
            X.append(np.full((args.T, 12, 3), np.nan, np.float32)); continue

        rep = d["world"][a:b][:, KEEP].astype(np.float64)
        rep[..., 1] *= -1                                   # MediaPipe y is down -> make it up
        det = d["detected"][a:b]
        missing = 1 - det.mean()
        hip_img = d["image"][a:b][:, [23, 24], 0].mean(axis=1)    # mid-hip x in image
        jumps = np.abs(np.diff(hip_img[det]))
        max_jump = float(jumps.max()) if len(jumps) else np.nan
        rec.update(missing_frac=float(missing), max_jump=max_jump)

        rep = interpolate_gaps(rep) if missing > 0 else rep
        if rep is None or missing > args.max_missing:
            rec.update(keep=False, reason="too many missed frames"); rows.append(rec)
            X.append(np.full((args.T, 12, 3), np.nan, np.float32)); continue

        mirror = rec["subtype"] in LEFT_SUBTYPES
        rep, torso, yaw = normalise(rep, mirror)
        rec.update(torso_m=torso, yaw_deg=yaw, mirrored=mirror)
        flagged = (not np.isnan(max_jump)) and max_jump > args.max_jump
        rec.update(keep=not flagged, reason="hip jump (person switch?)" if flagged else "")
        X.append(resample(rep, args.T).astype(np.float32))
        rows.append(rec)

    meta = pd.DataFrame(rows)
    X = np.stack(X)
    for col in ["missing_frac", "max_jump", "torso_m", "yaw_deg", "clipped_frames"]:
        if col not in meta:
            meta[col] = np.nan
    meta["mirrored"] = meta.get("mirrored", pd.Series(False, index=meta.index)).fillna(False).astype(bool)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out, X=X, joint_names=np.array(JOINT_NAMES),
        correct=meta.correct.values, exercise=meta.exercise.values, person=meta.person.values,
        rep=meta.rep.values, video_id=meta.video_id.values.astype(str),
        duration_s=meta.duration_s.values, torso_m=meta.torso_m.values.astype(float),
        yaw_deg=meta.yaw_deg.values.astype(float), missing_frac=meta.missing_frac.values.astype(float),
        max_jump=meta.max_jump.values.astype(float), mirrored=meta.mirrored.values.astype(bool),
        keep=meta.keep.values.astype(bool), clipped_frames=meta.clipped_frames.fillna(0).values.astype(int), orientation=meta.orientation.values.astype(str),
        subtype=meta.subtype.values.astype(str), lights_on=meta.lights_on.values,
        extra_person=meta.extra_person.values)
    meta.to_csv(args.out.with_suffix(".csv"), index=False)

    # report
    print(f"saved {args.out}  X shape {X.shape}")
    print(f"\nkept {meta.keep.sum()} / {len(meta)} repetitions")
    print("\nreasons for dropping:\n", meta.loc[~meta.keep, "reason"].value_counts().to_string())
    k = meta[meta.keep]
    t = pd.crosstab(k.exercise.map(lambda e: f"{e} {EX_NAMES[e]}"),
                    k.correct.map({1: "correct", 0: "incorrect"}), margins=True)
    print("\nkept repetitions per exercise:\n", t.to_string())
    print(f"\ntorso length (m): median {k.torso_m.median():.3f}, "
          f"min {k.torso_m.min():.3f}, max {k.torso_m.max():.3f}")
    print(f"missed-frame share: mean {meta.missing_frac.mean()*100:.2f}%, "
          f"reps with any missed frame: {(meta.missing_frac > 0).sum()}")
    print("\nmean missed-frame share by condition:")
    for col in ["orientation", "lights_on", "extra_person"]:
        print(f"  {col}: " + ", ".join(f"{v}={g.missing_frac.mean()*100:.2f}%"
                                       for v, g in meta.groupby(col)))
    print(f"\nmirrored (left to right): {int(meta.mirrored.sum())}")
    c = meta[meta.clipped_frames.fillna(0) > 0]
    print(f"clipped at video end: {len(c)} reps "
          + ", ".join(f"{v} rep {r} ({int(n)} frame removed)" for v, r, n in zip(c.video_id, c.rep, c.clipped_frames)))


if __name__ == "__main__":
    main()
