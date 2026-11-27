"""
Leave one person out evaluation.

For every exercise and every person p, the methods learn from the correct repetitions of the
other people and then give a score to every repetition of p (a high score means it does not
look like a correct repetition). The result is the AUROC for each person.

Methods: distance to the mean repetition (template), mean distance to the 5 closest correct
repetitions (knn), reconstruction error of PCA and of a small VAE with 8 latent values, and for
comparison a logistic regression that also sees the incorrect repetitions of the other people
(supervised). The VAE is trained with 3 seeds and the AUROC is averaged. The settings are fixed
and were not tuned on the test person.

    python scripts/03_evaluate.py --data outputs/dataset_cam17_v2.npz --out outputs/results_step3_v2.csv

Quick test: add --exercises 1 --epochs 100 --seeds 0
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

EX_NAMES = {1: "Arm abduction", 2: "Arm VW", 3: "Push-ups",
            4: "Leg abduction", 5: "Leg lunge", 6: "Squats"}
METHODS = ["template", "knn", "pca", "vae", "supervised"]


class VAE(nn.Module):
    def __init__(self, d_in, h1=256, h2=64, z=8):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d_in, h1), nn.ReLU(), nn.Linear(h1, h2), nn.ReLU())
        self.mu = nn.Linear(h2, z)
        self.logvar = nn.Linear(h2, z)
        self.dec = nn.Sequential(nn.Linear(z, h2), nn.ReLU(), nn.Linear(h2, h1), nn.ReLU(),
                                 nn.Linear(h1, d_in))

    def forward(self, x):
        h = self.enc(x)
        mu, logvar = self.mu(h), self.logvar(h)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)    # reparameterisation trick
        return self.dec(z), mu, logvar


def train_vae(Xtr, epochs, beta, lr, seed):
    torch.manual_seed(seed)
    model = VAE(Xtr.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    x = torch.tensor(Xtr, dtype=torch.float32)
    bs = 32
    for _ in range(epochs):
        perm = torch.randperm(len(x))
        for i in range(0, len(x), bs):
            xb = x[perm[i:i + bs]]
            xr, mu, logvar = model(xb)
            rec = ((xr - xb) ** 2).sum(1).mean()                          # reconstruction error
            kl = (-0.5 * (1 + logvar - mu ** 2 - logvar.exp()).sum(1)).mean()   # KL to N(0, I)
            loss = rec + beta * kl
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    return model


def vae_score(model, X):
    with torch.no_grad():
        x = torch.tensor(X, dtype=torch.float32)
        mu = model.mu(model.enc(x))
        xr = model.dec(mu)                         # deterministic: decode the mean
        return ((xr - x) ** 2).mean(1).numpy()


def run_fold(Xtr_c, Xtr_all, ytr_all, Xte, args, seeds):
    """Xtr_c: correct training reps; Xtr_all/ytr_all: all training reps (supervised only)."""
    # use only the training data for scaling: centre each feature, one global scale
    mean = Xtr_c.mean(0)
    scale = Xtr_c.std() + 1e-8
    A = (Xtr_c - mean) / scale
    T = (Xte - mean) / scale
    s = {}

    s["template"] = np.linalg.norm(T, axis=1)                 # distance to the mean (= origin now)

    d = np.linalg.norm(T[:, None, :] - A[None, :, :], axis=2)
    k = min(5, len(A))
    s["knn"] = np.sort(d, axis=1)[:, :k].mean(1)

    pca = PCA(n_components=min(args.latent, len(A) - 1), random_state=0).fit(A)
    s["pca"] = ((pca.inverse_transform(pca.transform(T)) - T) ** 2).mean(1)

    for sd in seeds:                                          # VAE training is random: repeat
        model = train_vae(A, args.epochs, args.beta, args.lr, sd)
        s[f"vae_s{sd}"] = vae_score(model, T)

    B = (Xtr_all - mean) / scale
    pca_s = PCA(n_components=min(20, len(B) - 1), random_state=0).fit(B)
    clf = LogisticRegression(C=0.1, max_iter=2000).fit(pca_s.transform(B), 1 - ytr_all)
    s["supervised"] = clf.predict_proba(pca_s.transform(T))[:, 1]
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--exercises", type=int, nargs="*", default=[1, 2, 3, 4, 5, 6])
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--latent", type=int, default=8)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2],
                    help="VAE is trained once per seed; reported vae = mean AUROC over seeds")
    args = ap.parse_args()
    torch.set_num_threads(max(1, torch.get_num_threads()))

    d = np.load(args.data)
    keep = d["keep"]
    X = d["X"][keep].reshape(keep.sum(), -1)                  # (N, 60*12*3 = 2160)
    y = d["correct"][keep]                                    # 1 = correct
    ex = d["exercise"][keep]
    person = d["person"][keep]
    print(f"{len(X)} repetitions, {X.shape[1]} numbers each\n")

    rows, t0 = [], time.time()
    for e in args.exercises:
        missing = sorted(int(v) for v in set(np.unique(person)) - set(np.unique(person[ex == e])))
        if missing:
            print(f"Ex{e}: no repetitions at all for person(s) {missing}")
        for p in sorted(np.unique(person[ex == e])):
            te = (ex == e) & (person == p)
            tr = (ex == e) & (person != p)
            tr_c = tr & (y == 1)
            yte = y[te]
            if len(np.unique(yte)) < 2:
                print(f"Ex{e} person {p}: only one class in test set, skipped"); continue
            scores = run_fold(X[tr_c], X[tr], y[tr], X[te], args, args.seeds)
            row = dict(exercise=e, person=p, n_test=int(te.sum()),
                       n_incorrect=int((yte == 0).sum()), n_train_correct=int(tr_c.sum()))
            for m in [k for k in scores]:
                row[m] = roc_auc_score(1 - yte, scores[m])     # positive class = incorrect
            row["vae"] = float(np.mean([row[f"vae_s{sd}"] for sd in args.seeds]))
            rows.append(row)
            print(f"Ex{e} person {p:2d}: test {row['n_test']:3d} reps ({row['n_incorrect']} incorrect), "
                  f"train {row['n_train_correct']:3d} correct | "
                  + "  ".join(f"{m} {row[m]:.2f}" for m in METHODS), flush=True)

    res = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(args.out, index=False)

    main_p = res[res.person != 10]
    print(f"\nAUROC, mean and std over test persons 1 to 9 ({time.time()-t0:.0f} s)")
    print("(0.5 = random guessing, 1.0 = perfect)\n")
    head = f"{'exercise':18s}" + "".join(f"{m:>15s}" for m in METHODS)
    print(head)
    for e in args.exercises:
        r = main_p[main_p.exercise == e]
        if len(r) == 0: continue
        print(f"{e} {EX_NAMES[e]:16s}" + "".join(f"{r[m].mean():8.2f} ({r[m].std():.2f})" for m in METHODS))
    print(f"{'all exercises':18s}" + "".join(f"{main_p[m].mean():8.2f} ({main_p[m].std():.2f})" for m in METHODS))
    if len(args.seeds) > 1:
        vs = [main_p[f"vae_s{sd}"].mean() for sd in args.seeds]
        print(f"\nVAE overall per seed: " + ", ".join(f"seed {sd} = {v:.3f}" for sd, v in zip(args.seeds, vs))
              + f"  (spread {max(vs) - min(vs):.3f})")
        sd_fold = main_p[[f"vae_s{sd}" for sd in args.seeds]].std(axis=1)
        worst = main_p.loc[sd_fold.idxmax()]
        print(f"VAE std between seeds per test: median {sd_fold.median():.3f}, max {sd_fold.max():.3f} "
              f"(Ex{int(worst['exercise'])} person {int(worst['person'])})")
    p10 = res[res.person == 10]
    if len(p10):
        print("\nperson 10 (separate):")
        print(p10[["exercise", "n_test", "n_incorrect"] + METHODS].round(2).to_string(index=False))
    print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()
