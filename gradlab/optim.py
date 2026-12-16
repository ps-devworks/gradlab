"""Optimisers: plain SGD, SGD with momentum, RMSprop and Adam."""
import numpy as np

from .tensor import no_grad


class Optimizer:
    def __init__(self, params, lr):
        self.params = list(params)
        self.lr = lr
        self.t = 0

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    def step(self):
        self.t += 1
        with no_grad():
            for i, p in enumerate(self.params):
                if p.grad is not None:
                    p.data -= self._update(i, p.grad)

    def _update(self, i, g):
        raise NotImplementedError


class SGD(Optimizer):
    def __init__(self, params, lr=0.1, momentum=0.0):
        super().__init__(params, lr)
        self.momentum = momentum
        self.v = [np.zeros_like(p.data) for p in self.params]

    def _update(self, i, g):
        if not self.momentum:
            return self.lr * g
        self.v[i] = self.momentum * self.v[i] + g
        return self.lr * self.v[i]


class RMSprop(Optimizer):
    def __init__(self, params, lr=0.01, decay=0.9, eps=1e-8):
        super().__init__(params, lr)
        self.decay, self.eps = decay, eps
        self.s = [np.zeros_like(p.data) for p in self.params]

    def _update(self, i, g):
        self.s[i] = self.decay * self.s[i] + (1 - self.decay) * g * g
        return self.lr * g / (np.sqrt(self.s[i]) + self.eps)


class Adam(Optimizer):
    def __init__(self, params, lr=0.01, beta1=0.9, beta2=0.999, eps=1e-8):
        super().__init__(params, lr)
        self.b1, self.b2, self.eps = beta1, beta2, eps
        self.m = [np.zeros_like(p.data) for p in self.params]
        self.v = [np.zeros_like(p.data) for p in self.params]

    def _update(self, i, g):
        self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * g
        self.v[i] = self.b2 * self.v[i] + (1 - self.b2) * g * g
        m_hat = self.m[i] / (1 - self.b1 ** self.t)          # bias correction: early averages start at 0
        v_hat = self.v[i] / (1 - self.b2 ** self.t)
        return self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


OPTIMIZERS = {
    "SGD": lambda p, lr: SGD(p, lr),
    "Momentum": lambda p, lr: SGD(p, lr, momentum=0.9),
    "RMSprop": lambda p, lr: RMSprop(p, lr),
    "Adam": lambda p, lr: Adam(p, lr),
}


def make_optimizer(name, params, lr):
    return OPTIMIZERS[name](params, lr)
