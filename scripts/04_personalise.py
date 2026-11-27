"""
Simple personalisation with kNN. Does it help to give the method a few correct repetitions
of the new person?

    general  only the correct repetitions of the other people (like in 03)
    add_k    the other people's correct repetitions plus k of the new person
    own_k    only the k repetitions of the new person (k is 3 or 5)

For each person, 5 correct repetitions are chosen at random and removed from the test set for
all versions (k = 3 uses the first 3 of them), so every version is tested on the same
repetitions. This is repeated 10 times. Person and exercise pairs with fewer than 7 correct or
2 incorrect repetitions are skipped.

    python scripts/04_personalise.py --data outputs/dataset_cam17_v2.npz --out outputs/results_step4.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

EX_NAMES = {1: "Arm abduction", 2: "Arm VW", 3: "Push-ups",
            4: "Leg abduction", 5: "Leg lunge", 6: "Squats"}
VERSIONS = ["general", "add_3", "add_5", "own_3", "own_5"]


def knn_score(test, ref, n_neighbours=5):
    """Mean distance from each test rep to its n nearest reference reps."""
    d = np.linalg.norm(test[:, None, :] - ref[None, :, :], axis=2)
    n = min(n_neighbours, len(ref))
    return np.sort(d, axis=1)[:, :n].mean(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--draws", type=int, default=10)
    args = ap.parse_args()

    d = np.load(args.data)
    keep = d["keep"]
    X = d["X"][keep].reshape(keep.sum(), -1)
    y = d["correct"][keep]
    ex = d["exercise"][keep]
    person = d["person"][keep]

    rows = []
    for e in range(1, 7):
        for p in sorted(np.unique(person[ex == e])):
            if p == 10:
                continue
            own_c = np.where((ex == e) & (person == p) & (y == 1))[0]
            own_i = np.where((ex == e) & (person == p) & (y == 0))[0]
            if len(own_c) < 7 or len(own_i) < 2:
                print(f"Ex{e} person {p}: {len(own_c)} correct / {len(own_i)} incorrect, skipped")
                continue
            others_c = X[(ex == e) & (person != p) & (y == 1)]
            mean, scale = others_c.mean(0), others_c.std() + 1e-8   # scaling from other persons only
            G = (others_c - mean) / scale

            rng = np.random.default_rng(1000 * e + p)
            auc = {v: [] for v in VERSIONS}
            for _ in range(args.draws):
                calib = rng.choice(own_c, size=5, replace=False)
                test_idx = np.concatenate([np.setdiff1d(own_c, calib), own_i])
                T = (X[test_idx] - mean) / scale
                C = (X[calib] - mean) / scale
                yt = 1 - y[test_idx]                                 # 1 = incorrect
                s = {"general": knn_score(T, G),
                     "add_3": knn_score(T, np.vstack([G, C[:3]])),
                     "add_5": knn_score(T, np.vstack([G, C])),
                     "own_3": knn_score(T, C[:3]),
                     "own_5": knn_score(T, C)}
                for v in VERSIONS:
                    auc[v].append(roc_auc_score(yt, s[v]))
            row = dict(exercise=e, person=int(p), n_test=len(test_idx),
                       n_test_correct=len(own_c) - 5, n_test_incorrect=len(own_i))
            row.update({v: float(np.mean(auc[v])) for v in VERSIONS})
            rows.append(row)
            print(f"Ex{e} person {p}: test {row['n_test']:2d} reps | "
                  + "  ".join(f"{v} {row[v]:.2f}" for v in VERSIONS), flush=True)

    res = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(args.out, index=False)

    print(f"\nAUROC, mean over persons ({len(res)} person and exercise pairs, {args.draws} random draws each)")
    head = f"{'exercise':18s}" + "".join(f"{v:>10s}" for v in VERSIONS)
    print(head)
    for e in range(1, 7):
        r = res[res.exercise == e]
        if len(r):
            print(f"{e} {EX_NAMES[e]:16s}" + "".join(f"{r[v].mean():10.2f}" for v in VERSIONS))
    print(f"{'all':18s}" + "".join(f"{res[v].mean():10.2f}" for v in VERSIONS))

    weak = res[res.general < 0.6]
    print(f"\nweak cases (general AUROC < 0.6): {len(weak)}")
    if len(weak):
        print(weak[["exercise", "person", "n_test"] + VERSIONS].round(2).to_string(index=False))
        print("mean of weak cases: " + "  ".join(f"{v} {weak[v].mean():.2f}" for v in VERSIONS))
    print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()
