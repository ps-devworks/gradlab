"""Training loop with history, used by the app, the tests and the benchmarks."""
from dataclasses import dataclass, field

import numpy as np

from . import nn
from .optim import make_optimizer
from .tensor import Tensor, no_grad


@dataclass
class Config:
    hidden: tuple = (8, 8)
    activation: str = "tanh"
    optimizer: str = "Adam"
    lr: float = 0.03
    batch_size: int = 32
    l2: float = 0.0
    seed: int = 0


@dataclass
class History:
    epoch: list = field(default_factory=list)
    train_loss: list = field(default_factory=list)
    test_loss: list = field(default_factory=list)
    train_acc: list = field(default_factory=list)
    test_acc: list = field(default_factory=list)


class Trainer:
    """Binary classification when n_classes == 2 (one sigmoid output), otherwise softmax."""

    def __init__(self, X, y, Xt, yt, n_classes, cfg: Config):
        self.X, self.y, self.Xt, self.yt = X, y, Xt, yt
        self.k = n_classes
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        out = 1 if n_classes == 2 else n_classes
        self.model = nn.mlp([X.shape[1], *cfg.hidden, out], cfg.activation, rng=self.rng)
        self.opt = make_optimizer(cfg.optimizer, self.model.parameters(), cfg.lr)
        self.history = History()
        self.epochs = 0
        self.diverged = False
        self.record()

    # ------------------------------------------------------------ core
    def loss_of(self, logits, y):
        return nn.bce_with_logits(logits, y) if self.k == 2 else nn.cross_entropy(logits, y)

    def train_epoch(self):
        n = len(self.X)
        order = self.rng.permutation(n)
        bs = max(1, min(self.cfg.batch_size, n))
        for i in range(0, n, bs):
            idx = order[i:i + bs]
            loss = self.loss_of(self.model(self.X[idx]), self.y[idx])
            if self.cfg.l2:
                loss = loss + nn.l2_penalty(self.model, self.cfg.l2) * (1.0 / n) * len(idx)
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
        self.epochs += 1
        if not all(np.all(np.isfinite(p.data)) for p in self.model.parameters()):
            self.diverged = True

    def fit(self, epochs, record_every=1, callback=None):
        for _ in range(epochs):
            if self.diverged:
                break
            self.train_epoch()
            if self.epochs % record_every == 0:
                self.record()
                if callback and callback(self) is False:
                    break
        if self.history.epoch[-1] != self.epochs:
            self.record()
        return self.history

    # ------------------------------------------------------------ evaluation
    def scores(self, X):
        with no_grad():
            return self.model(X).data

    def proba(self, X):
        s = self.scores(X)
        if self.k == 2:
            return 1 / (1 + np.exp(-np.clip(s[:, 0], -500, 500)))
        z = s - s.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def predict(self, X):
        p = self.proba(X)
        return (p > 0.5).astype(int) if self.k == 2 else p.argmax(axis=1)

    def evaluate(self, X, y):
        with no_grad():
            loss = self.loss_of(self.model(X), y).item()
        return loss, float((self.predict(X) == y).mean())

    def record(self):
        h = self.history
        tl, ta = self.evaluate(self.X, self.y)
        h.epoch.append(self.epochs)
        h.train_loss.append(tl)
        h.train_acc.append(ta)
        if len(self.Xt):
            vl, va = self.evaluate(self.Xt, self.yt)
        else:
            vl, va = float("nan"), float("nan")
        h.test_loss.append(vl)
        h.test_acc.append(va)


def confusion_matrix(y_true, y_pred, k):
    m = np.zeros((k, k), dtype=int)
    np.add.at(m, (y_true, y_pred), 1)
    return m


# ------------------------------------------------------------ optimiser race on 2-D functions
LANDSCAPES = {
    # name: (function on Tensors x, y; start point; plot window; minimum)
    "Rosenbrock valley": (lambda x, y: (1 - x) ** 2 + 100 * (y - x * x) ** 2 * 0.05, (-1.6, 2.2), (-2, 2, -1, 3), (1.0, 1.0)),
    "Bowl (badly scaled)": (lambda x, y: x * x * 0.1 + y * y * 4, (-3.2, 1.6), (-3.5, 3.5, -2, 2), (0.0, 0.0)),
    "Saddle point": (lambda x, y: x * x - y * y + y ** 4 * 0.25, (-2.0, 0.001), (-2.5, 2.5, -2.5, 2.5), (0.0, 1.414)),
    "Himmelblau (4 minima)": (lambda x, y: ((x * x + y - 11) ** 2 + (x + y * y - 7) ** 2) * 0.02, (-0.3, -0.9), (-5, 5, -5, 5), (3.0, 2.0)),
}


def race(landscape, optimizers, lr, steps=200):
    """Run each optimiser from the same start on a 2-D function, using the
    autograd engine for gradients. Returns {name: (path (steps+1, 2), losses)}."""
    from .optim import make_optimizer as mk
    f, start, _, _ = LANDSCAPES[landscape]
    out = {}
    for name in optimizers:
        p = Tensor(np.array(start, dtype=float), requires_grad=True)
        opt = mk(name, [p], lr)
        path, losses = [p.data.copy()], []
        for _ in range(steps):
            loss = f(_idx(p, 0), _idx(p, 1))
            losses.append(loss.item())
            opt.zero_grad()
            loss.backward()
            opt.step()
            if not np.all(np.isfinite(p.data)) or np.abs(p.data).max() > 1e6:
                break
            path.append(p.data.copy())
        out[name] = (np.array(path), np.array(losses))
    return out


def _idx(t, i):
    """t[i] for a 1-D tensor, as a differentiable op."""
    def bw(out):
        g = np.zeros_like(t.data)
        g[i] = out.grad
        t._acc(g)
    return t._make(t.data[i], (t,), f"[{i}]", bw)
