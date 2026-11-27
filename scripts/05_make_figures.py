"""
Makes figures 1 and 2 of the README (fig1_trajectories.png and fig2_personalisation.png).

    python scripts/05_make_figures.py --data outputs/dataset_cam17_v2.npz \
        --step4 outputs/results_step4.csv --out figures
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

EX = {1: "Arm abduction", 2: "Arm VW", 3: "Push-ups", 4: "Leg abduction", 5: "Leg lunge", 6: "Squats"}
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"

plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})


def fig1(data, out):
    d = np.load(data)
    X, keep, ex, ok = d["X"], d["keep"], d["exercise"], d["correct"]
    names = list(d["joint_names"])
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5), sharex=True)
    for ax, e in zip(axes.ravel(), range(1, 7)):
        m = keep & (ex == e)
        mc = X[m & (ok == 1)].mean(0)
        j, c = np.unravel_index(np.argmax(mc.std(0)), mc.shape[1:])
        for x in X[m & (ok == 1)]:
            ax.plot(x[:, j, c], color=BLUE, alpha=.10, lw=.8)
        for x in X[m & (ok == 0)]:
            ax.plot(x[:, j, c], color=ORANGE, alpha=.10, lw=.8)
        ax.plot(X[m & (ok == 1)].mean(0)[:, j, c], color=BLUE, lw=2.5, label="correct (mean)")
        ax.plot(X[m & (ok == 0)].mean(0)[:, j, c], color=ORANGE, lw=2.5, ls="dashed", label="incorrect (mean)")
        ax.set_title(f"{EX[e]}: {names[j].replace('_', ' ')} ({'xyz'[c]})", fontsize=10, color=INK)
        ax.text(0.02, 0.95, f"{(m & (ok == 1)).sum()} correct, {(m & (ok == 0)).sum()} incorrect",
                transform=ax.transAxes, fontsize=8.5, color=INK2, va="top")
        ax.grid(color=GRID, lw=.6); ax.set_axisbelow(True)
    for ax in axes[1]:
        ax.set_xlabel("time (60 steps per repetition)")
    for ax in axes[:, 0]:
        ax.set_ylabel("position (torso lengths)")
    axes[0, 0].legend(frameon=False, fontsize=9, loc="lower center")
    fig.suptitle("Correct vs incorrect repetitions (MediaPipe, camera 17): the joint that moves most in each exercise",
                 fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(out / "fig1_trajectories.png", dpi=150)
    plt.close(fig)


def fig2(step4, out):
    r = pd.read_csv(step4)
    groups, labels = [], []
    for e in range(1, 7):
        g = r[r.exercise == e]
        if len(g):
            groups.append(g); labels.append(f"{EX[e]}\n({len(g)} person{'s' if len(g) > 1 else ''})")
    groups.append(r); labels.append(f"All\n({len(r)} pairs)")
    weak = r[r.general < 0.6]
    groups.append(weak); labels.append(f"Weak cases\n({len(weak)} pairs)")

    vers = [("general", "general model (other people only)", BLUE),
            ("add_5", "+ 5 reps of the new person", ORANGE),
            ("own_5", "only the new person's 5 reps", AQUA)]
    x = np.arange(len(groups)); w = 0.26
    fig, ax = plt.subplots(figsize=(13, 5))
    for k, (col, lab, colr) in enumerate(vers):
        vals = [g[col].mean() for g in groups]
        bars = ax.bar(x + (k - 1) * w, vals, w - 0.03, color=colr, label=lab, zorder=3)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.2f}", ha="center", fontsize=8, color=INK)
    ax.axhline(0.5, color=INK2, lw=1, ls=":", zorder=2, label="0.5 = random guessing")
    ax.axvline(len(groups) - 2.5, color=GRID, lw=1)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 1.08); ax.set_ylabel("AUROC (1.0 = perfect)")
    ax.grid(axis="y", color=GRID, lw=.6); ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=4, loc="upper left", fontsize=9)
    ax.set_title("Personalisation with kNN: detecting incorrect repetitions of an unseen person", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(out / "fig2_personalisation.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--step4", required=True, type=Path)
    ap.add_argument("--out", default=Path("figures"), type=Path)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    fig1(a.data, a.out)
    fig2(a.step4, a.out)
    print(f"saved {a.out / 'fig1_trajectories.png'} and {a.out / 'fig2_personalisation.png'}")


if __name__ == "__main__":
    main()
