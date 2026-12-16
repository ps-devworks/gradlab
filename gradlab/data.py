"""Toy 2-D datasets, input features and the bundled handwritten-digits set."""
import os

import numpy as np

DATASETS = ("Moons", "Circles", "Spiral", "XOR", "Blobs", "Checkerboard")


def make_dataset(name, n=400, noise=0.15, seed=0):
    """Two-class points in roughly [-2, 2]^2. Returns X (n, 2) and y (n,) of 0/1."""
    rng = np.random.default_rng(seed)
    h = n // 2
    if name == "Moons":
        t1 = rng.uniform(0, np.pi, h)
        t2 = rng.uniform(0, np.pi, n - h)
        a = np.c_[np.cos(t1), np.sin(t1)]
        b = np.c_[1 - np.cos(t2), 0.5 - np.sin(t2)]
        X = np.r_[a, b] - [0.5, 0.25]
        X = X * 1.6 + rng.normal(0, noise, (n, 2)) * 1.2
        y = np.r_[np.zeros(h), np.ones(n - h)]
    elif name == "Circles":
        r = np.r_[rng.uniform(0, 0.8, h), rng.uniform(1.25, 1.9, n - h)]
        t = rng.uniform(0, 2 * np.pi, n)
        X = np.c_[r * np.cos(t), r * np.sin(t)] + rng.normal(0, noise, (n, 2))
        y = np.r_[np.zeros(h), np.ones(n - h)]
    elif name == "Spiral":
        X, y = [], []
        for c in (0, 1):
            m = h if c == 0 else n - h
            r = np.linspace(0.15, 1.9, m)
            t = np.linspace(0, 3.2 * np.pi / 2 * 1.5, m) + c * np.pi
            X.append(np.c_[r * np.cos(t), r * np.sin(t)] + rng.normal(0, noise * 0.6, (m, 2)))
            y.append(np.full(m, c))
        X, y = np.concatenate(X), np.concatenate(y)
    elif name == "XOR":
        X = rng.uniform(-1.9, 1.9, (n, 2))
        X += np.sign(X) * 0.12                       # a small gap around the axes
        y = ((X[:, 0] > 0) ^ (X[:, 1] > 0)).astype(float)
        X += rng.normal(0, noise, (n, 2))
    elif name == "Blobs":
        X = np.r_[rng.normal([-0.8, -0.6], 0.45 + noise, (h, 2)), rng.normal([0.8, 0.7], 0.45 + noise, (n - h, 2))]
        y = np.r_[np.zeros(h), np.ones(n - h)]
    elif name == "Checkerboard":
        X = rng.uniform(-1.9, 1.9, (n, 2))
        y = ((np.floor(X[:, 0] / 1.27) + np.floor(X[:, 1] / 1.27)) % 2).astype(float)
        X += rng.normal(0, noise * 0.5, (n, 2))
    else:
        raise ValueError(f"unknown dataset {name!r}")
    p = rng.permutation(n)
    return X[p], y[p].astype(int)


def split(X, y, test_fraction=0.3, seed=0):
    rng = np.random.default_rng(seed + 1)
    p = rng.permutation(len(X))
    k = int(round(len(X) * (1 - test_fraction)))
    return X[p[:k]], y[p[:k]], X[p[k:]], y[p[k:]]


FEATURES = {
    "x₁": lambda X: X[:, 0],
    "x₂": lambda X: X[:, 1],
    "x₁²": lambda X: X[:, 0] ** 2,
    "x₂²": lambda X: X[:, 1] ** 2,
    "x₁x₂": lambda X: X[:, 0] * X[:, 1],
    "sin x₁": lambda X: np.sin(X[:, 0]),
    "sin x₂": lambda X: np.sin(X[:, 1]),
}


def featurize(X, names):
    if not names:
        raise ValueError("pick at least one input feature")
    return np.stack([FEATURES[n](X) for n in names], axis=1)


def load_digits(test_fraction=0.25, seed=0):
    """8x8 handwritten digits (1,797 images, UCI ML repository, CC BY 4.0).
    Stratified split so every digit appears in both halves in the same proportion."""
    d = np.load(os.path.join(os.path.dirname(__file__), "digits.npz"))
    X, y = d["X"].astype(np.float64) / 16.0, d["y"].astype(int)
    rng = np.random.default_rng(seed)
    tr, te = [], []
    for c in range(10):
        idx = rng.permutation(np.flatnonzero(y == c))
        k = int(round(len(idx) * test_fraction))
        te.extend(idx[:k])
        tr.extend(idx[k:])
    tr, te = rng.permutation(tr), rng.permutation(te)
    return X[tr], y[tr], X[te], y[te]
