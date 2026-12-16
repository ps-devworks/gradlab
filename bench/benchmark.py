"""GradLab vs scikit-learn on identical data, plus gradient-check accuracy and speed.

    pip install scikit-learn   # only needed for the comparison
    python bench/benchmark.py  # writes bench/results.json
"""
import json
import os
import sys
import time
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "tests"))

from gradlab.data import DATASETS, featurize, load_digits, make_dataset, split  # noqa: E402
from gradlab.train import Config, Trainer  # noqa: E402

SEEDS = range(5)
F = ["x₁", "x₂"]
R = {}


def gradcheck_all():
    import test_engine as T
    worst = {}
    for name, (fn, arrays) in T.CASES.items():
        worst[name] = float(T.gradcheck(fn, *arrays, tol=1.0))
    R["gradcheck"] = {"ops": len(worst), "max_relative_error": max(worst.values()), "per_op": worst}
    print(f"gradcheck: {len(worst)} ops, worst relative error {max(worst.values()):.1e}")


def toy():
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.neural_network import MLPClassifier
    out = {}
    for ds in DATASETS:
        g, s, gt, st = [], [], [], []
        for seed in SEEDS:
            X, y = make_dataset(ds, 400, 0.15, seed)
            Xtr, ytr, Xte, yte = split(X, y, 0.3, seed)
            t = time.perf_counter()
            tr = Trainer(featurize(Xtr, F), ytr, featurize(Xte, F), yte, 2,
                         Config(hidden=(12, 12), activation="tanh", optimizer="Adam", lr=0.03, batch_size=32, seed=seed))
            tr.fit(300, record_every=300)
            gt.append(time.perf_counter() - t)
            g.append(tr.history.test_acc[-1])
            t = time.perf_counter()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                sk = MLPClassifier((12, 12), activation="tanh", solver="adam", learning_rate_init=0.03, batch_size=32,
                                   max_iter=300, random_state=seed, n_iter_no_change=1000, alpha=0.0).fit(Xtr, ytr)
            st.append(time.perf_counter() - t)
            s.append(sk.score(Xte, yte))
        out[ds] = {"gradlab_test_acc": round(float(np.mean(g)), 4), "sklearn_test_acc": round(float(np.mean(s)), 4),
                   "gradlab_s": round(float(np.mean(gt)), 2), "sklearn_s": round(float(np.mean(st)), 2)}
        print(f"{ds:13s} GradLab {out[ds]['gradlab_test_acc']:.3f}  sklearn {out[ds]['sklearn_test_acc']:.3f}")
    R["toy_2d"] = {"setup": "400 points, noise 0.15, 30% test, MLP 12-12 tanh, Adam lr 0.03, batch 32, 300 epochs, mean of 5 seeds",
                   "results": out}


def digits():
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    Xtr, ytr, Xte, yte = load_digits()
    rows = {}
    accs, ts = [], []
    for seed in SEEDS:
        t = time.perf_counter()
        tr = Trainer(Xtr, ytr, Xte, yte, 10, Config(hidden=(64,), activation="relu", lr=0.003, batch_size=64, l2=0.001, seed=seed))
        tr.fit(30, record_every=30)
        ts.append(time.perf_counter() - t)
        accs.append(tr.history.test_acc[-1])
    rows["GradLab MLP 64 (ReLU, Adam, 30 epochs)"] = (float(np.mean(accs)), float(np.mean(ts)))
    accs, ts = [], []
    for seed in SEEDS:
        t = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            sk = MLPClassifier((64,), activation="relu", solver="adam", learning_rate_init=0.003, batch_size=64,
                               max_iter=30, alpha=0.001, random_state=seed).fit(Xtr, ytr)
        ts.append(time.perf_counter() - t)
        accs.append(sk.score(Xte, yte))
    rows["scikit-learn MLPClassifier 64 (same settings)"] = (float(np.mean(accs)), float(np.mean(ts)))
    accs, ts = [], []
    for seed in SEEDS:
        t = time.perf_counter()
        tr = Trainer(Xtr, ytr, Xte, yte, 10, Config(hidden=(), lr=0.01, batch_size=64, l2=0.001, seed=seed))
        tr.fit(30, record_every=30)
        ts.append(time.perf_counter() - t)
        accs.append(tr.history.test_acc[-1])
    rows["GradLab softmax regression (no hidden layer)"] = (float(np.mean(accs)), float(np.mean(ts)))
    t = time.perf_counter()
    lr = LogisticRegression(max_iter=2000).fit(Xtr, ytr)
    rows["scikit-learn LogisticRegression"] = (lr.score(Xte, yte), time.perf_counter() - t)
    R["digits"] = {"setup": "1,797 8x8 digits, stratified 75/25 split, mean of 5 seeds",
                   "results": {k: {"test_acc": round(a, 4), "seconds": round(s, 2)} for k, (a, s) in rows.items()}}
    for k, (a, s) in rows.items():
        print(f"{k:48s} {a * 100:.1f}%  {s:.2f}s")


def speed():
    X, y = make_dataset("Spiral", 400, 0.15, 0)
    Xtr, ytr, Xte, yte = split(X, y)
    tr = Trainer(featurize(Xtr, F), ytr, featurize(Xte, F), yte, 2, Config(hidden=(8, 8)))
    t = time.perf_counter()
    for _ in range(200):
        tr.train_epoch()
    dt = time.perf_counter() - t
    steps = 200 * int(np.ceil(len(Xtr) / 32))
    R["speed"] = {"epochs_per_s": round(200 / dt), "steps_per_s": round(steps / dt),
                  "setup": "280 training points, 8-8 tanh, batch 32"}
    print(f"speed: {200 / dt:.0f} epochs/s, {steps / dt:.0f} optimizer steps/s")


if __name__ == "__main__":
    gradcheck_all()
    speed()
    toy()
    digits()
    json.dump(R, open(os.path.join(HERE, "results.json"), "w"), indent=2)
    print("wrote bench/results.json")
