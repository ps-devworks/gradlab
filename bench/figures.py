"""Regenerates the README images in docs/ from real training runs."""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from gradlab import viz  # noqa: E402
from gradlab.data import DATASETS, featurize, load_digits, make_dataset, split  # noqa: E402
from gradlab.train import LANDSCAPES, Config, Trainer, confusion_matrix, race  # noqa: E402

OUT = os.path.join(HERE, "..", "docs")
os.makedirs(OUT, exist_ok=True)
F = ["x₁", "x₂"]

fig, axes = plt.subplots(2, 3, figsize=(11, 7.6), dpi=110)
for ax, ds in zip(axes.ravel(), DATASETS):
    X, y = make_dataset(ds, 400, 0.15, 0)
    Xtr, ytr, Xte, yte = split(X, y)
    tr = Trainer(featurize(Xtr, F), ytr, featurize(Xte, F), yte, 2, Config(hidden=(12, 12)))
    tr.fit(300, record_every=300)
    gx, gy, P = viz.grid_points(2.4, 160)
    prob = tr.proba(featurize(P, F)).reshape(gx.shape)
    ax.contourf(gx, gy, prob, levels=np.linspace(0, 1, 21), cmap=viz.CMAP, alpha=0.9)
    ax.contour(gx, gy, prob, levels=[0.5], colors=[viz.WHITE], linewidths=1.2)
    for c, col in ((0, viz.C0), (1, viz.C1)):
        m = ytr == c
        ax.scatter(Xtr[m, 0], Xtr[m, 1], s=11, c=col, edgecolors="#f4f4f5", linewidths=0.4)
    ax.set_xlim(-2.4, 2.4)
    ax.set_ylim(-2.4, 2.4)
    ax.set_title(f"{ds} · test accuracy {tr.history.test_acc[-1] * 100:.1f}%", loc="left", fontsize=10)
    ax.set_aspect("equal")
    viz._clean(ax)
fig.tight_layout(pad=0.6)
fig.savefig(os.path.join(OUT, "datasets.png"))

X, y = make_dataset("Spiral", 400, 0.15, 0)
Xtr, ytr, Xte, yte = split(X, y)
tr = Trainer(featurize(Xtr, F), ytr, featurize(Xte, F), yte, 2, Config(hidden=(12, 12)))
tr.fit(300, record_every=5)
viz.boundary(tr, F, Xtr, ytr, Xte, yte, featurize).savefig(os.path.join(OUT, "spiral.png"))
viz.curves(tr.history).savefig(os.path.join(OUT, "curves.png"))
viz.neurons(tr, F, featurize, layer=0).savefig(os.path.join(OUT, "neurons.png"))

f, start, win, mn = LANDSCAPES["Himmelblau (4 minima)"]
viz.race_plot(f, win, race("Himmelblau (4 minima)", ["SGD", "Momentum", "RMSprop", "Adam"], 0.02, 200), mn).savefig(os.path.join(OUT, "race.png"))
f, start, win, mn = LANDSCAPES["Rosenbrock valley"]
viz.race_plot(f, win, race("Rosenbrock valley", ["SGD", "Momentum", "RMSprop", "Adam"], 0.02, 300), mn).savefig(os.path.join(OUT, "race_rosenbrock.png"))

Xtr, ytr, Xte, yte = load_digits()
d = Trainer(Xtr, ytr, Xte, yte, 10, Config(hidden=(64,), activation="relu", lr=0.003, batch_size=64, l2=0.001))
d.fit(30)
viz.confusion(confusion_matrix(yte, d.predict(Xte), 10)).savefig(os.path.join(OUT, "confusion.png"))
p = d.predict(Xte)
w = np.flatnonzero(p != yte)[:20]
viz.digit_row(Xte[w], [f"{yte[i]}→{p[i]}" for i in w], ["#f87171"] * len(w)).savefig(os.path.join(OUT, "mistakes.png"))
plt.close("all")
print("figures written")
