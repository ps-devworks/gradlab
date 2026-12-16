"""Layers, networks and loss functions built on the autograd Tensor."""
import numpy as np

from .tensor import Tensor, _sigmoid


class Module:
    training = True

    def parameters(self):
        out = []
        for v in self.__dict__.values():
            if isinstance(v, Tensor) and v.requires_grad:
                out.append(v)
            elif isinstance(v, Module):
                out += v.parameters()
            elif isinstance(v, (list, tuple)):
                for m in v:
                    if isinstance(m, Module):
                        out += m.parameters()
        return out

    def zero_grad(self):
        for p in self.parameters():
            p.grad = None

    def num_parameters(self):
        return sum(p.size for p in self.parameters())

    def __call__(self, x):
        return self.forward(Tensor.wrap(x))


class Linear(Module):
    """y = x W + b. He initialisation suits ReLU-like activations, Xavier suits tanh/sigmoid."""

    def __init__(self, n_in, n_out, rng, init="he"):
        scale = np.sqrt(2.0 / n_in) if init == "he" else np.sqrt(1.0 / n_in)
        self.W = Tensor(rng.normal(0, scale, (n_in, n_out)), requires_grad=True)
        self.b = Tensor(np.zeros((1, n_out)), requires_grad=True)
        self.n_in, self.n_out = n_in, n_out

    def forward(self, x):
        return x @ self.W + self.b

    def __repr__(self):
        return f"Linear({self.n_in} → {self.n_out})"


class Activation(Module):
    FUNCS = {"relu": "relu", "tanh": "tanh", "sigmoid": "sigmoid", "leaky_relu": "leaky_relu", "gelu": "gelu", "linear": None}

    def __init__(self, name):
        if name not in self.FUNCS:
            raise ValueError(f"unknown activation {name!r}")
        self.name = name

    def forward(self, x):
        f = self.FUNCS[self.name]
        return x if f is None else getattr(x, f)()

    def __repr__(self):
        return self.name


class Sequential(Module):
    def __init__(self, *layers):
        self.layers = list(layers)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def activations(self, x):
        """Output of every layer (for visualising what hidden neurons compute)."""
        outs, x = [], Tensor.wrap(x)
        for layer in self.layers:
            x = layer(x)
            outs.append(x.data)
        return outs

    def linears(self):
        return [l for l in self.layers if isinstance(l, Linear)]

    def __repr__(self):
        return " → ".join(map(repr, self.layers))


def mlp(sizes, activation="relu", rng=None, seed=0):
    """mlp([2, 8, 8, 1]) -> Linear(2,8) act Linear(8,8) act Linear(8,1)."""
    rng = rng or np.random.default_rng(seed)
    init = "he" if activation in ("relu", "leaky_relu", "gelu") else "xavier"
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(Linear(sizes[i], sizes[i + 1], rng, init))
        if i < len(sizes) - 2:
            layers.append(Activation(activation))
    return Sequential(*layers)


# ------------------------------------------------------------ losses
def cross_entropy(logits, targets):
    """Mean softmax cross-entropy. `targets` are class indices."""
    targets = np.asarray(targets, dtype=int)
    n, k = logits.shape
    onehot = np.zeros((n, k))
    onehot[np.arange(n), targets] = 1.0
    return -(logits.log_softmax(axis=1) * onehot).sum() * (1.0 / n)


def bce_with_logits(logits, targets):
    """Mean binary cross-entropy computed from raw scores, stable for large |x|:
    loss = max(x, 0) - x*y + log(1 + e^-|x|),  d loss / dx = sigmoid(x) - y."""
    x = logits.data
    y = np.asarray(targets, dtype=np.float64).reshape(x.shape)
    n = x.size
    loss = (np.maximum(x, 0) - x * y + np.log1p(np.exp(-np.abs(x)))).mean()

    def bw(out):
        logits._acc(out.grad * (_sigmoid(x) - y) / n)
    return logits._make(np.asarray(loss), (logits,), "bce", bw)


def mse(pred, targets):
    d = pred - np.asarray(targets, dtype=np.float64).reshape(pred.shape)
    return (d * d).mean()


def l2_penalty(model, strength):
    """strength/2 * sum of squared weights (biases are not penalised)."""
    total = None
    for layer in model.linears():
        term = (layer.W * layer.W).sum()
        total = term if total is None else total + term
    return total * (strength / 2) if total is not None else Tensor(0.0)
