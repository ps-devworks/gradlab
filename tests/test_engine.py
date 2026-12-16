"""Correctness of the autograd engine, layers, losses and optimisers."""
import numpy as np
import pytest

from gradlab import Tensor, nn, no_grad, optim
from gradlab.data import DATASETS, featurize, load_digits, make_dataset, split
from gradlab.train import Config, Trainer, race

RNG = np.random.default_rng(0)


def numeric_grad(f, x, eps=1e-6):
    g = np.zeros_like(x)
    for i in np.ndindex(x.shape):
        old = x[i]
        x[i] = old + eps
        hi = f()
        x[i] = old - eps
        lo = f()
        x[i] = old
        g[i] = (hi - lo) / (2 * eps)
    return g


def gradcheck(fn, *arrays, tol=1e-6):
    """Compare backprop gradients with central finite differences for every input."""
    ts = [Tensor(a.copy(), requires_grad=True) for a in arrays]
    fn(*ts).backward()
    worst = 0.0
    for t in ts:
        num = numeric_grad(lambda: fn(*[Tensor(u.data) for u in ts]).item(), t.data)
        rel = np.abs(num - t.grad) / (np.abs(num) + np.abs(t.grad) + 1e-8)
        worst = max(worst, rel.max())
    assert worst < tol, worst
    return worst


def r(*shape, positive=False):
    a = RNG.normal(size=shape)
    return np.abs(a) + 0.5 if positive else a


W35 = r(3, 5)
CASES = {
    "add (broadcast row)": (lambda a, b: ((a + b) ** 2).sum(), [r(3, 4), r(1, 4)]),
    "add (broadcast 1-D)": (lambda a, b: ((a + b) ** 2).sum(), [r(3, 4), r(4)]),
    "sub (scalar left)": (lambda a: ((2.0 - a) ** 3).sum(), [r(5)]),
    "mul (broadcast col)": (lambda a, b: (a * b).sum(), [r(3, 4), r(3, 1)]),
    "div": (lambda a, b: (a / b).sum(), [r(3, 4), r(3, 4, positive=True)]),
    "rdiv": (lambda a: (1.0 / a).sum(), [r(4, positive=True)]),
    "pow": (lambda a: (a ** 3).sum(), [r(6)]),
    "neg": (lambda a: (-a * a).sum(), [r(4)]),
    "matmul": (lambda a, b: ((a @ b) ** 2).sum(), [r(3, 4), r(4, 2)]),
    "sum axis": (lambda a: (a.sum(axis=1) ** 2).sum(), [r(3, 4)]),
    "sum keepdims": (lambda a: (a * a.sum(axis=0, keepdims=True)).sum(), [r(3, 4)]),
    "mean": (lambda a: (a.mean(axis=0) ** 2).sum(), [r(4, 3)]),
    "reshape + T": (lambda a: (a.T.reshape(2, 6) ** 2).sum(), [r(3, 4)]),
    "exp": (lambda a: a.exp().sum(), [r(5)]),
    "log": (lambda a: a.log().sum(), [r(5, positive=True)]),
    "sin": (lambda a: a.sin().sum(), [r(5)]),
    "tanh": (lambda a: a.tanh().sum(), [r(5)]),
    "sigmoid": (lambda a: a.sigmoid().sum(), [r(5) * 4]),
    "relu": (lambda a: (a.relu() * a).sum(), [r(6) + 0.05]),
    "leaky relu": (lambda a: (a.leaky_relu(0.1) ** 2).sum(), [r(6) + 0.05]),
    "gelu": (lambda a: a.gelu().sum(), [r(6)]),
    "log_softmax": (lambda a: (a.log_softmax(axis=1) * W35).sum(), [r(3, 5)]),
    "reused node": (lambda a: (a * a + a * 3.0).sum(), [r(4)]),
    "diamond graph": (lambda a: ((lambda h: h * h + h.exp())(a.tanh())).sum(), [r(4)]),
    "cross entropy": (lambda a: nn.cross_entropy(a, [1, 0, 4, 2]), [r(4, 5)]),
    "bce with logits": (lambda a: nn.bce_with_logits(a, [1, 0, 1, 1]), [r(4, 1) * 3]),
    "mse": (lambda a: nn.mse(a, [0.5, -1, 2]), [r(3, 1)]),
}


@pytest.mark.parametrize("name", list(CASES))
def test_gradients_match_finite_differences(name):
    fn, arrays = CASES[name]
    gradcheck(fn, *arrays)


def test_whole_network_gradcheck():
    """Every weight and bias of a 3-layer MLP with L2, against finite differences."""
    rng = np.random.default_rng(3)
    model = nn.mlp([3, 5, 4, 2], "tanh", rng=rng)
    X, y = rng.normal(size=(6, 3)), np.array([0, 1, 1, 0, 1, 0])

    def loss():
        return nn.cross_entropy(model(X), y) + nn.l2_penalty(model, 0.1)
    model.zero_grad()
    loss().backward()
    for p in model.parameters():
        num = numeric_grad(lambda: loss().item(), p.data)
        assert np.allclose(num, p.grad, atol=1e-7, rtol=1e-5)


def test_deep_graph_does_not_hit_recursion_limit():
    x = Tensor(1.0, requires_grad=True)
    y = x
    for _ in range(5000):
        y = y * 1.0001
    y.backward()
    assert np.isclose(x.grad, 1.0001 ** 5000)


def test_repeated_backward_accumulates_on_leaves_only():
    x = Tensor([2.0], requires_grad=True)
    h = x * 3
    (h * h).sum().backward()
    (h * h).sum().backward()                 # same graph again: intermediate grads restart, leaf accumulates
    assert np.allclose(x.grad, 36 * 2)            # d(9x²)/dx = 18x = 36 per pass


def test_no_grad_and_errors():
    x = Tensor([1.0, 2.0], requires_grad=True)
    with no_grad():
        y = (x * 2).sum()
    assert not y.requires_grad
    with pytest.raises(RuntimeError):
        y.backward()
    with pytest.raises(RuntimeError):
        (x * 2).backward()                   # non-scalar needs an explicit gradient
    with pytest.raises(TypeError):
        x ** x
    z = np.array([1.0, 1.0]) * x            # ndarray on the left still builds the graph
    z.sum().backward()
    assert np.allclose(x.grad, [1, 1])


def test_stable_losses():
    big = Tensor(np.array([[1000.0], [-1000.0]]), requires_grad=True)
    loss = nn.bce_with_logits(big, [1, 0])
    loss.backward()
    assert np.isfinite(loss.item()) and loss.item() < 1e-6 and np.all(np.isfinite(big.grad))
    logits = Tensor(np.array([[1000.0, 0.0, -1000.0]]), requires_grad=True)
    ce = nn.cross_entropy(logits, [2])
    ce.backward()
    assert np.isclose(ce.item(), 2000.0) and np.all(np.isfinite(logits.grad))
    # matches the textbook formula where that one is safe
    x = RNG.normal(size=(5, 1))
    y = np.array([1, 0, 1, 0, 1])
    p = 1 / (1 + np.exp(-x[:, 0]))
    ref = -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()
    assert np.isclose(nn.bce_with_logits(Tensor(x), y).item(), ref)


def test_optimizers():
    # Adam's first step has size lr in every coordinate (bias correction)
    p = Tensor(np.array([1.0, -2.0, 3.0]), requires_grad=True)
    opt = optim.Adam([p], lr=0.1)
    (p * p).sum().backward()
    opt.step()
    assert np.allclose(p.data, [0.9, -1.9, 2.9])
    # every optimiser minimises a convex quadratic
    for name in ["SGD", "Momentum", "RMSprop", "Adam"]:
        q = Tensor(np.array([3.0, -4.0]), requires_grad=True)
        o = optim.make_optimizer(name, [q], 0.05)
        for _ in range(800):
            o.zero_grad()
            ((q - 1.0) ** 2).sum().backward()
            o.step()
        assert np.allclose(q.data, [1, 1], atol=0.06), (name, q.data)
    # momentum: velocity accumulates
    s = Tensor(np.array([0.0]), requires_grad=True)
    m = optim.SGD([s], lr=1.0, momentum=0.5)
    for _ in range(3):
        s.grad = np.array([1.0])
        m.step()
    assert np.isclose(s.data[0], -(1 + 1.5 + 1.75))


@pytest.mark.parametrize("name", DATASETS)
def test_learns_every_dataset(name):
    need = {"Checkerboard": 0.75, "Blobs": 0.9}.get(name, 0.95)
    X, y = make_dataset(name, 400, 0.1, 0)
    Xtr, ytr, Xte, yte = split(X, y)
    f = ["x₁", "x₂"]
    tr = Trainer(featurize(Xtr, f), ytr, featurize(Xte, f), yte, 2, Config(hidden=(12, 12), activation="tanh", lr=0.03))
    tr.fit(300, record_every=50)
    assert tr.history.test_acc[-1] >= need, tr.history.test_acc[-1]


def test_features_make_circles_linear():
    """With x1² and x2² as inputs, a network with no hidden layer separates circles."""
    X, y = make_dataset("Circles", 400, 0.05, 0)
    Xtr, ytr, Xte, yte = split(X, y)
    f = ["x₁²", "x₂²"]
    tr = Trainer(featurize(Xtr, f), ytr, featurize(Xte, f), yte, 2, Config(hidden=(), lr=0.1))
    tr.fit(200, record_every=50)
    assert tr.history.test_acc[-1] > 0.97


def test_digits_and_reproducibility():
    Xtr, ytr, Xte, yte = load_digits()
    assert len(Xtr) + len(Xte) == 1797 and set(np.unique(yte)) == set(range(10))
    cfg = Config(hidden=(64,), activation="relu", lr=0.003, batch_size=64, l2=0.001)
    a = Trainer(Xtr, ytr, Xte, yte, 10, cfg)
    a.fit(30, record_every=30)
    b = Trainer(Xtr, ytr, Xte, yte, 10, cfg)
    b.fit(30, record_every=30)
    assert a.history.test_acc[-1] > 0.95
    assert a.history.test_acc == b.history.test_acc                  # same seed, same result


def test_optimizer_race_runs_everywhere():
    from gradlab.train import LANDSCAPES
    for land in LANDSCAPES:
        res = race(land, ["SGD", "Momentum", "RMSprop", "Adam"], 0.02, 50)
        assert set(res) == {"SGD", "Momentum", "RMSprop", "Adam"}
        for path, losses in res.values():
            assert np.all(np.isfinite(path)) and len(path) == len(losses) + 1 or len(path) == len(losses)
