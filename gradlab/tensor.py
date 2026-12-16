"""A small reverse-mode automatic differentiation engine on top of NumPy.

    x = Tensor([[1., 2.]], requires_grad=True)
    w = Tensor([[3.], [4.]], requires_grad=True)
    y = (x @ w).tanh().sum()
    y.backward()
    x.grad, w.grad          # dy/dx, dy/dw

Every operation records its inputs and a closure that pushes the output's
gradient back to them (the chain rule). `backward()` visits the graph in
reverse topological order, so each node's gradient is complete before it is
propagated further. Broadcasting is supported: a gradient flowing into an
input that was broadcast is summed back to that input's shape.
"""
import contextlib

import numpy as np

_GRAD_ENABLED = True


@contextlib.contextmanager
def no_grad():
    """Run code without recording a graph (inference, parameter updates)."""
    global _GRAD_ENABLED
    old, _GRAD_ENABLED = _GRAD_ENABLED, False
    try:
        yield
    finally:
        _GRAD_ENABLED = old


def _unbroadcast(grad, shape):
    """Sum a gradient over the axes that broadcasting added or stretched."""
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    for i, n in enumerate(shape):
        if n == 1 and grad.shape[i] != 1:
            grad = grad.sum(axis=i, keepdims=True)
    return grad


class Tensor:
    __array_priority__ = 1000          # make `ndarray * Tensor` call Tensor.__rmul__

    def __init__(self, data, requires_grad=False, _parents=(), _op=""):
        self.data = np.asarray(data, dtype=np.float64)
        self.requires_grad = bool(requires_grad)
        self.grad = None
        self._parents = _parents
        self._backward = None
        self._op = _op
        self.label = ""

    # ------------------------------------------------------------ basics
    @property
    def shape(self):
        return self.data.shape

    @property
    def ndim(self):
        return self.data.ndim

    @property
    def size(self):
        return self.data.size

    def item(self):
        return float(self.data)

    def numpy(self):
        return self.data

    def __len__(self):
        return len(self.data)

    def __repr__(self):
        return f"Tensor({np.array2string(self.data, precision=4)}{', grad' if self.requires_grad else ''})"

    def zero_grad(self):
        self.grad = None

    def detach(self):
        return Tensor(self.data)

    @staticmethod
    def wrap(x):
        return x if isinstance(x, Tensor) else Tensor(x)

    def _make(self, data, parents, op, backward):
        """Create an output node; record the graph only when someone needs gradients."""
        track = _GRAD_ENABLED and any(p.requires_grad for p in parents)
        out = Tensor(data, requires_grad=track, _parents=parents if track else (), _op=op)
        if track:
            out._backward = backward
        return out

    def _acc(self, g):
        if self.requires_grad:
            self.grad = g.copy() if self.grad is None else self.grad + g

    # ------------------------------------------------------------ arithmetic
    def __add__(self, other):
        other = Tensor.wrap(other)

        def bw(out):
            self._acc(_unbroadcast(out.grad, self.shape))
            other._acc(_unbroadcast(out.grad, other.shape))
        return self._make(self.data + other.data, (self, other), "+", bw)

    __radd__ = __add__

    def __neg__(self):
        def bw(out):
            self._acc(-out.grad)
        return self._make(-self.data, (self,), "neg", bw)

    def __sub__(self, other):
        return self + (-Tensor.wrap(other))

    def __rsub__(self, other):
        return Tensor.wrap(other) + (-self)

    def __mul__(self, other):
        other = Tensor.wrap(other)

        def bw(out):
            self._acc(_unbroadcast(out.grad * other.data, self.shape))
            other._acc(_unbroadcast(out.grad * self.data, other.shape))
        return self._make(self.data * other.data, (self, other), "*", bw)

    __rmul__ = __mul__

    def __truediv__(self, other):
        other = Tensor.wrap(other)

        def bw(out):
            self._acc(_unbroadcast(out.grad / other.data, self.shape))
            other._acc(_unbroadcast(-out.grad * self.data / other.data ** 2, other.shape))
        return self._make(self.data / other.data, (self, other), "/", bw)

    def __rtruediv__(self, other):
        return Tensor.wrap(other) / self

    def __pow__(self, p):
        if isinstance(p, Tensor):
            raise TypeError("only constant exponents are supported")
        p = float(p)

        def bw(out):
            self._acc(out.grad * p * self.data ** (p - 1))
        return self._make(self.data ** p, (self,), f"**{p:g}", bw)

    def __matmul__(self, other):
        other = Tensor.wrap(other)
        if self.ndim != 2 or other.ndim != 2:
            raise ValueError("matmul expects two 2-D tensors")

        def bw(out):
            self._acc(out.grad @ other.data.T)
            other._acc(self.data.T @ out.grad)
        return self._make(self.data @ other.data, (self, other), "@", bw)

    # ------------------------------------------------------------ reductions and shapes
    def sum(self, axis=None, keepdims=False):
        def bw(out):
            g = out.grad
            if axis is not None and not keepdims:
                g = np.expand_dims(g, axis)
            self._acc(np.broadcast_to(g, self.shape).copy())
        return self._make(self.data.sum(axis=axis, keepdims=keepdims), (self,), "sum", bw)

    def mean(self, axis=None, keepdims=False):
        n = self.data.size if axis is None else self.data.shape[axis]
        return self.sum(axis=axis, keepdims=keepdims) * (1.0 / n)

    def reshape(self, *shape):
        def bw(out):
            self._acc(out.grad.reshape(self.shape))
        return self._make(self.data.reshape(*shape), (self,), "reshape", bw)

    @property
    def T(self):
        def bw(out):
            self._acc(out.grad.T)
        return self._make(self.data.T, (self,), "T", bw)

    # ------------------------------------------------------------ elementwise functions
    def exp(self):
        e = np.exp(self.data)

        def bw(out):
            self._acc(out.grad * e)
        return self._make(e, (self,), "exp", bw)

    def log(self):
        def bw(out):
            self._acc(out.grad / self.data)
        return self._make(np.log(self.data), (self,), "log", bw)

    def sin(self):
        def bw(out):
            self._acc(out.grad * np.cos(self.data))
        return self._make(np.sin(self.data), (self,), "sin", bw)

    def tanh(self):
        t = np.tanh(self.data)

        def bw(out):
            self._acc(out.grad * (1 - t * t))
        return self._make(t, (self,), "tanh", bw)

    def sigmoid(self):
        s = _sigmoid(self.data)

        def bw(out):
            self._acc(out.grad * s * (1 - s))
        return self._make(s, (self,), "sigmoid", bw)

    def relu(self):
        m = self.data > 0

        def bw(out):
            self._acc(out.grad * m)
        return self._make(self.data * m, (self,), "relu", bw)

    def leaky_relu(self, slope=0.01):
        m = np.where(self.data > 0, 1.0, slope)

        def bw(out):
            self._acc(out.grad * m)
        return self._make(self.data * m, (self,), "leaky_relu", bw)

    def gelu(self):
        """tanh approximation of GELU (as used by GPT-2)."""
        x = self.data
        c = np.sqrt(2 / np.pi)
        u = c * (x + 0.044715 * x ** 3)
        t = np.tanh(u)

        def bw(out):
            du = c * (1 + 3 * 0.044715 * x ** 2)
            self._acc(out.grad * (0.5 * (1 + t) + 0.5 * x * (1 - t * t) * du))
        return self._make(0.5 * x * (1 + t), (self,), "gelu", bw)

    def log_softmax(self, axis=-1):
        """Numerically stable: subtract the row max before exponentiating."""
        x = self.data
        z = x - x.max(axis=axis, keepdims=True)
        lse = np.log(np.exp(z).sum(axis=axis, keepdims=True))
        out_data = z - lse
        soft = np.exp(out_data)

        def bw(out):
            g = out.grad
            self._acc(g - soft * g.sum(axis=axis, keepdims=True))
        return self._make(out_data, (self,), "log_softmax", bw)

    # ------------------------------------------------------------ backprop
    def backward(self, grad=None):
        if not self.requires_grad:
            raise RuntimeError("this tensor doesn't require gradients")
        if grad is None:
            if self.data.size != 1:
                raise RuntimeError("backward() on a non-scalar needs an explicit gradient")
            grad = np.ones_like(self.data)
        order, seen, stack = [], set(), [(self, False)]
        while stack:                                   # iterative DFS: deep graphs can't hit the recursion limit
            node, done = stack.pop()
            if done:
                order.append(node)
                continue
            if id(node) in seen:
                continue
            seen.add(id(node))
            stack.append((node, True))
            for p in node._parents:
                if p.requires_grad and id(p) not in seen:
                    stack.append((p, False))
        for node in order:
            if node is not self and node._backward is not None:
                node.grad = None                       # intermediate results start fresh each backward pass
        self.grad = np.asarray(grad, dtype=np.float64).copy()
        for node in reversed(order):
            if node._backward is not None and node.grad is not None:
                node._backward(node)

    def graph(self):
        """(nodes, edges) of the computation graph below this tensor, for drawing."""
        nodes, edges, seen, stack = [], [], set(), [self]
        while stack:
            n = stack.pop()
            if id(n) in seen:
                continue
            seen.add(id(n))
            nodes.append(n)
            for p in n._parents:
                edges.append((p, n))
                stack.append(p)
        return nodes, edges


def _sigmoid(x):
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1 / (1 + np.exp(-x[pos]))
    e = np.exp(x[~pos])
    out[~pos] = e / (1 + e)
    return out


def tensor(data, requires_grad=False):
    return Tensor(data, requires_grad=requires_grad)
