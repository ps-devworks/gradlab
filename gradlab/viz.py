"""Matplotlib figures in a dark, minimal style that matches the app."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

BG = "#fffdf9"      # card paper
PANEL = "#fffdf9"
GRID = "#ebe5db"
TEXT = "#78716c"
WHITE = "#1c1917"   # the "foreground" colour: ink (name kept from the dark theme)
INK = "#1c1917"
C0 = "#f2643a"      # class 0: coral
C1 = "#0f9b8e"      # class 1: teal
ACCENT = "#1c1917"
OPT_COLORS = {"SGD": "#f2643a", "Momentum": "#e0a106", "RMSprop": "#0f9b8e", "Adam": "#4f46e5"}
CMAP = LinearSegmentedColormap.from_list("gl", ["#f7a585", "#fdf3ea", "#fffdf9", "#e3f3f0", "#7fcfc5"])
DOT = {0: "#d4471c", 1: "#0a7d72"}          # deeper shades so points stand out on the tinted background
DIVERGE = LinearSegmentedColormap.from_list("gld", [C0, "#fffdf9", C1])

plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": PANEL, "savefig.facecolor": BG,
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT, "text.color": WHITE,
    "xtick.color": TEXT, "ytick.color": TEXT, "grid.color": GRID, "font.size": 10,
    "axes.titlecolor": WHITE, "axes.titlesize": 11, "axes.titleweight": "normal",
    "legend.frameon": False, "legend.labelcolor": TEXT, "font.family": "DejaVu Sans", "axes.titlecolor": INK,
})


def _clean(ax, ticks=False):
    for s in ax.spines.values():
        s.set_visible(False)
    if not ticks:
        ax.set_xticks([])
        ax.set_yticks([])


def grid_points(lim=2.4, res=140):
    xs = np.linspace(-lim, lim, res)
    gx, gy = np.meshgrid(xs, xs)
    return gx, gy, np.c_[gx.ravel(), gy.ravel()]


def boundary(trainer, feats, Xtr, ytr, Xte, yte, featurize, lim=2.4, res=140, show_test=True, title=None):
    """Predicted probability over the plane, with the training (filled) and test (ringed) points."""
    gx, gy, P = grid_points(lim, res)
    prob = trainer.proba(featurize(P, feats)).reshape(gx.shape)
    fig, ax = plt.subplots(figsize=(5.2, 5.2), dpi=110)
    ax.contourf(gx, gy, prob, levels=np.linspace(0, 1, 21), cmap=CMAP, antialiased=True)
    ax.contour(gx, gy, prob, levels=[0.1, 0.3, 0.7, 0.9], colors=[INK], linewidths=0.5, alpha=0.18)
    ax.contour(gx, gy, prob, levels=[0.5], colors=[INK], linewidths=1.6)
    for c, col in ((0, DOT[0]), (1, DOT[1])):
        m = ytr == c
        ax.scatter(Xtr[m, 0], Xtr[m, 1], s=18, c=col, edgecolors="#fffdf9", linewidths=0.7, zorder=3)
        if show_test and len(Xte):
            m = yte == c
            ax.scatter(Xte[m, 0], Xte[m, 1], s=24, facecolors=BG, edgecolors=col, linewidths=1.4, zorder=3)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    _clean(ax)
    if title:
        ax.set_title(title, loc="left")
    fig.tight_layout(pad=0.4)
    return fig


def neurons(trainer, feats, featurize, layer=0, lim=2.4, res=60, max_n=16):
    """What each neuron in a hidden layer responds to, over the input plane."""
    gx, gy, P = grid_points(lim, res)
    acts = trainer.model.activations(featurize(P, feats))
    hidden = [a for i, a in enumerate(acts) if i % 2 == 1]           # outputs after each activation
    if not hidden:
        return None
    A = hidden[min(layer, len(hidden) - 1)][:, :max_n]
    n = A.shape[1]
    cols = min(n, 8)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.05, rows * 1.05), dpi=110, squeeze=False)
    for i, ax in enumerate(axes.ravel()):
        _clean(ax)
        if i < n:
            a = A[:, i].reshape(gx.shape)
            v = max(np.abs(a).max(), 1e-9)
            ax.imshow(a, cmap=DIVERGE, vmin=-v, vmax=v, origin="lower", extent=(-lim, lim, -lim, lim))
            ax.set_title(f"{i + 1}", fontsize=8, color=TEXT, pad=2)
        else:
            ax.set_visible(False)
    fig.tight_layout(pad=0.3)
    return fig


def curves(history, stacked=False, figsize=None):
    """Loss and accuracy per epoch, side by side or (for narrow columns) one above the other."""
    shape = (2, 1) if stacked else (1, 2)
    fig, (a1, a2) = plt.subplots(*shape, figsize=figsize or ((4.4, 4.4) if stacked else (7.6, 2.6)), dpi=110)
    e = history.epoch
    a1.plot(e, history.train_loss, color=INK, lw=1.8, label="train")
    if not np.all(np.isnan(history.test_loss)):
        a1.plot(e, history.test_loss, color=C1, lw=1.4, ls="--", label="test")
    a1.set_title("Loss", loc="left")
    a1.set_yscale("log")
    a2.plot(e, np.array(history.train_acc) * 100, color=INK, lw=1.8, label="train")
    if not np.all(np.isnan(history.test_acc)):
        a2.plot(e, np.array(history.test_acc) * 100, color=C1, lw=1.4, ls="--", label="test")
    a2.set_title("Accuracy %", loc="left")
    a2.set_ylim(min(45, np.nanmin(np.array(history.test_acc + history.train_acc) * 100) - 2), 101)
    for ax in (a1, a2):
        _clean(ax, ticks=True)
        ax.grid(alpha=0.6, lw=0.6)
        ax.set_xlabel("epoch")
        ax.legend(loc="best", fontsize=8)
    fig.tight_layout(pad=0.5)
    return fig


def confusion(cm):
    fig, ax = plt.subplots(figsize=(4.4, 4.0), dpi=110)
    ax.imshow(cm, cmap=LinearSegmentedColormap.from_list("cm", ["#fffdf9", "#bfe6e0", C1]))
    k = cm.shape[0]
    for i in range(k):
        for j in range(k):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                        color=C0 if i != j else "#fffdf9", fontweight="bold" if i == j else "normal")
    ax.set_xticks(range(k))
    ax.set_yticks(range(k))
    ax.set_xlabel("predicted")
    ax.set_ylabel("actual")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    fig.tight_layout(pad=0.4)
    return fig


def digit_row(images, captions, colors=None, cols=10, fontsize=8):
    n = len(images)
    rows = max(1, int(np.ceil(n / cols)))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 0.78, rows * (0.8 + fontsize * 0.022)), dpi=110, squeeze=False)
    for i, ax in enumerate(axes.ravel()):
        _clean(ax)
        if i < n:
            ax.imshow(images[i].reshape(8, 8), cmap="Greys", vmin=0, vmax=1)
            ax.set_title(captions[i], fontsize=fontsize, color=(colors[i] if colors else TEXT), pad=2)
        else:
            ax.set_visible(False)
    fig.tight_layout(pad=0.2, h_pad=0.6)
    return fig


def weight_images(W, max_n=16):
    """First-layer weights of a digits model, one 8x8 picture per hidden neuron."""
    n = min(W.shape[1], max_n)
    cols = 8
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 0.8, rows * 0.8), dpi=110, squeeze=False)
    for i, ax in enumerate(axes.ravel()):
        _clean(ax)
        if i < n:
            w = W[:, i].reshape(8, 8)
            v = np.abs(w).max() or 1
            ax.imshow(w, cmap=DIVERGE, vmin=-v, vmax=v)
        else:
            ax.set_visible(False)
    fig.tight_layout(pad=0.2, h_pad=0.8, w_pad=0.8)
    return fig


def race_plot(landscape_fn, window, results, minimum=None, res=220):
    x0, x1, y0, y1 = window
    xs, ys = np.linspace(x0, x1, res), np.linspace(y0, y1, res)
    gx, gy = np.meshgrid(xs, ys)
    z = landscape_fn(gx, gy)
    z = np.log1p(z - z.min())
    fig, (ax, al) = plt.subplots(1, 2, figsize=(9.2, 4.2), dpi=110, gridspec_kw={"width_ratios": [1.15, 1]})
    ax.contourf(gx, gy, z, levels=30, cmap=LinearSegmentedColormap.from_list("ls", ["#d8efe9", "#f6f2ea", "#fffdf9"]))
    ax.contour(gx, gy, z, levels=18, colors=[INK], linewidths=0.45, alpha=0.22)
    for name, (path, losses) in results.items():
        col = OPT_COLORS.get(name, WHITE)
        ax.plot(path[:, 0], path[:, 1], color=col, lw=1.8, label=name, alpha=0.95)
        ax.scatter(path[-1:, 0], path[-1:, 1], color=col, s=34, zorder=4, edgecolors="#fffdf9", linewidths=1.2)
        al.plot(np.arange(len(losses)), np.maximum(losses - (np.nanmin([l.min() for _, l in results.values()]) - 1e-6), 1e-9),
                color=col, lw=1.6, label=name)
    first = next(iter(results.values()))[0][0]
    ax.scatter([first[0]], [first[1]], marker="o", s=60, facecolors="#fffdf9", edgecolors=INK, linewidths=1.5, zorder=5, label="start")
    if minimum:
        ax.scatter([minimum[0]], [minimum[1]], marker="*", s=140, color=INK, zorder=5, label="a minimum")
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    _clean(ax)
    leg = ax.legend(loc="best", fontsize=8, frameon=True, facecolor="#fffdf9", edgecolor=GRID, framealpha=0.92)
    leg.get_frame().set_boxstyle("round,pad=0.4")
    al.set_yscale("log")
    al.set_title("Distance above the best value reached", loc="left", fontsize=10)
    al.set_xlabel("step")
    _clean(al, ticks=True)
    al.grid(alpha=0.6, lw=0.6)
    fig.tight_layout(pad=0.5)
    return fig


def graph_dot(root):
    """Graphviz DOT text for a computation graph, with values and gradients."""
    nodes, edges = root.graph()
    lines = ['digraph G { rankdir=LR; bgcolor="transparent"; node [shape=record, fontname="Helvetica", fontsize=11, '
             'color="#d9d1c4", fontcolor="#1c1917", style="rounded,filled", fillcolor="#fffdf9"]; '
             'edge [color="#a8a29e", arrowsize=0.6];']
    ids = {id(n): f"n{i}" for i, n in enumerate(nodes)}
    for n in nodes:
        val = np.array2string(n.data, precision=3, suppress_small=True)
        grad = "–" if n.grad is None else np.array2string(n.grad, precision=3, suppress_small=True)
        name = n.label or (n._op if n._op else "input")
        lines.append(f'{ids[id(n)]} [label="{name} | value {val} | grad {grad}"];')     # fields stacked: narrower graph, bigger text
    for a, b in edges:
        lines.append(f"{ids[id(a)]} -> {ids[id(b)]};")
    lines.append("}")
    return "\n".join(lines)
