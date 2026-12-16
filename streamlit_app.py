"""GradLab: train neural networks in the browser on an autograd engine written from scratch.

    streamlit run streamlit_app.py
"""
import time

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import streamlit.components.v1 as components

from gradlab import Tensor
from gradlab import ui, viz
from gradlab.data import DATASETS, FEATURES, featurize, load_digits, make_dataset, split
from gradlab.train import LANDSCAPES, Config, Trainer, confusion_matrix, race

st.set_page_config(page_title="GradLab: neural nets from scratch", page_icon="◆", layout="wide")

st.markdown(ui.CSS, unsafe_allow_html=True)

LRS = [0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
L2S = [0.0, 0.0001, 0.001, 0.01, 0.03, 0.1]


def show(placeholder, fig):
    placeholder.pyplot(fig, clear_figure=True)
    plt.close(fig)


@st.cache_data(show_spinner=False)
def dataset(name, n, noise, test_pct, seed):
    X, y = make_dataset(name, n, noise, seed)
    return split(X, y, test_pct / 100, seed)


@st.cache_data(show_spinner=False)
def digits():
    return load_digits()


def html(s):
    st.markdown(s, unsafe_allow_html=True)


components.html(ui.hero_html([(27, "ops verified", 0, "", ""), (96.5, "on real digits", 1, "", "%"),
                               (890, "epochs / sec", 0, "~", ""), (0, "DL libraries", 0, "", "")]), height=440)

tab_play, tab_digits, tab_race, tab_hood = st.tabs(["Playground", "Digits", "Optimizer race", "Under the hood"])

# ======================================================================== playground
with tab_play:
    html(ui.section("01 · Playground", "Teach a network to draw a boundary", accent="draw a boundary", text=
                    "Pick a shape, design the network and train it. The background shows what the network believes "
                    "at every point; the dark line is where it is unsure. Held-out points it never trains on keep it honest."))
    left, right = st.columns([1, 2.3], gap="large")
    with left:
        st.subheader("Data")
        ds = st.selectbox("Dataset", DATASETS, index=2, key="p_ds")
        noise = st.slider("Noise", 0.0, 0.5, 0.15, 0.05, key="p_noise")
        test_pct = st.slider("Held-out test data (%)", 10, 50, 30, 5, key="p_test")
        feats = st.multiselect("Input features", list(FEATURES), default=["x₁", "x₂"], key="p_feats",
                               help="Extra features like x₁² make some shapes easy even for a tiny network.")
        st.subheader("Network")
        n_layers = st.slider("Hidden layers", 0, 4, 2, key="p_layers")
        width = st.slider("Neurons per layer", 1, 16, 8, key="p_width")
        act = st.selectbox("Activation", ["tanh", "relu", "leaky_relu", "gelu", "sigmoid"], key="p_act")
        st.subheader("Training")
        opt = st.selectbox("Optimizer", ["Adam", "Momentum", "RMSprop", "SGD"], key="p_opt")
        lr = st.select_slider("Learning rate", LRS, value=0.03, key="p_lr")
        batch = st.select_slider("Batch size", [1, 8, 16, 32, 64, 128, 512], value=32, key="p_batch")
        l2 = st.select_slider("L2 regularisation", L2S, value=0.0, key="p_l2")
        epochs = st.select_slider("Epochs per run", [25, 50, 100, 200, 400], value=200, key="p_epochs")
        seed = st.number_input("Random seed", 0, 9999, 0, key="p_seed")

    if not feats:
        right.warning("Pick at least one input feature.")
    else:
        Xtr, ytr, Xte, yte = dataset(ds, 400, noise, test_pct, int(seed))
        cfg = Config(hidden=tuple([width] * n_layers), activation=act, optimizer=opt, lr=lr, batch_size=batch,
                     l2=l2, seed=int(seed))
        sig = (ds, noise, test_pct, tuple(feats), cfg)
        if st.session_state.get("p_sig") != sig:          # any setting changed: start from fresh weights
            st.session_state.p_sig = sig
            st.session_state.p_tr = Trainer(featurize(Xtr, feats), ytr, featurize(Xte, feats), yte, 2, cfg)
        tr = st.session_state.p_tr

        with right:
            b1, b2, b3, stat_col = st.columns([1.15, 0.8, 0.8, 1.6])
            run = b1.button(f"▶  Train {epochs} epochs", type="primary", key="p_run")
            step = b2.button("+1 epoch", key="p_step")
            reset = b3.button("↺  Reset", key="p_reset")
            if reset:
                st.session_state.p_tr = tr = Trainer(featurize(Xtr, feats), ytr, featurize(Xte, feats), yte, 2, cfg)
            status_ph = stat_col.empty()
            status_ph.markdown(ui.status(False, f"Ready · {tr.model.num_parameters()} parameters"), unsafe_allow_html=True)
            metrics = st.empty()
            pic, side = st.columns([1.05, 1])
            pic.markdown(ui.legend(), unsafe_allow_html=True)
            boundary_ph = pic.empty()
            curve_ph = side.empty()
            info_ph = side.empty()

            def paint(final=False):
                h = tr.history
                metrics.markdown(ui.cards([
                    ("Epoch", tr.epochs),
                    ("Train loss", f"{h.train_loss[-1]:.4f}"),
                    ("Test accuracy", f"{h.test_acc[-1] * 100:.1f}%", True, h.test_acc[-1]),
                    ("Train accuracy", f"{h.train_acc[-1] * 100:.1f}%", False, h.train_acc[-1]),
                ]), unsafe_allow_html=True)
                show(boundary_ph, viz.boundary(tr, feats, Xtr, ytr, Xte, yte, featurize))
                if final or len(h.epoch) % 3 == 0:
                    show(curve_ph, viz.curves(h, stacked=True))

            if run or step:
                n = epochs if run else 1
                every = max(1, n // 16)                     # about 16 live frames per run
                t0 = time.perf_counter()
                status_ph.markdown(ui.status(True, f"Training · {n} epoch{'s' if n > 1 else ''}"), unsafe_allow_html=True)
                for i in range(n):
                    tr.train_epoch()
                    if tr.diverged:
                        break
                    if (i + 1) % every == 0 or i == n - 1:
                        tr.record()
                        paint()
                if tr.history.epoch[-1] != tr.epochs:
                    tr.record()
                st.session_state.p_last = (n, time.perf_counter() - t0)
                status_ph.markdown(ui.status(False, f"Done · {n} epochs in {st.session_state.p_last[1]:.1f}s"), unsafe_allow_html=True)
            paint(final=True)
            if tr.diverged:
                info_ph.error("The weights blew up (the learning rate is too high for this setup). Lower it and press Reset.")
            else:
                gap = tr.history.train_acc[-1] - tr.history.test_acc[-1]
                tip = ("The network does much better on its training points than on held-out ones: it is memorising. "
                       "Try fewer neurons, more L2 or more noise." if gap > 0.08 else
                       "Tip: turn on x₁² and x₂² for Circles and a network with no hidden layer can solve it." if tr.history.test_acc[-1] < 0.9
                       else "Open “What each hidden neuron learned” to see how the boundary is built from simple pieces.")
                info_ph.markdown(ui.note(tip), unsafe_allow_html=True)

            if n_layers:
                with st.expander("What each hidden neuron learned", expanded=False):
                    layer = st.radio("Layer", list(range(1, n_layers + 1)), horizontal=True, key="p_nlayer") if n_layers > 1 else 1
                    fig = viz.neurons(tr, feats, featurize, layer=layer - 1)
                    if fig:
                        st.pyplot(fig, clear_figure=True)
                        plt.close(fig)
                    st.caption("Each square is one neuron's output over the same input plane (coral = negative, teal = positive). "
                               "Early neurons draw straight lines; later layers combine them into curves.")
            with st.expander("Architecture", expanded=False):
                st.code(repr(tr.model), language="text")

# ======================================================================== digits
with tab_digits:
    Xtr_d, ytr_d, Xte_d, yte_d = digits()
    html(ui.section("02 · Real data", "Read handwritten digits", accent="handwritten", text=
                    f"{len(Xtr_d) + len(Xte_d):,} digits written by real people, 8×8 pixels each (UCI repository). "
                    f"The network learns from {len(Xtr_d)} and is tested on {len(Xte_d)} it has never seen."))
    left, right = st.columns([1, 2.3], gap="large")
    with left:
        dh = st.select_slider("Hidden neurons", [0, 16, 32, 64, 128], value=64, key="d_hidden",
                              help="0 means no hidden layer: plain softmax (multinomial logistic) regression.")
        dact = st.selectbox("Activation", ["relu", "tanh", "gelu", "sigmoid"], key="d_act")
        dopt = st.selectbox("Optimizer", ["Adam", "Momentum", "RMSprop", "SGD"], key="d_opt")
        dlr = st.select_slider("Learning rate", LRS, value=0.003, key="d_lr")
        dl2 = st.select_slider("L2 regularisation", L2S, value=0.001, key="d_l2")
        dep = st.select_slider("Epochs", [5, 10, 20, 30, 50], value=30, key="d_epochs")
        go = st.button("▶  Train digit classifier", type="primary", key="d_run")

    with right:
        dcfg = Config(hidden=(dh,) if dh else (), activation=dact, optimizer=dopt, lr=dlr, batch_size=64, l2=dl2, seed=0)
        if go:
            prog = st.progress(0.0, text="Training…")
            dtr = Trainer(Xtr_d, ytr_d, Xte_d, yte_d, 10, dcfg)
            t0 = time.perf_counter()
            for e in range(dep):
                dtr.train_epoch()
                dtr.record()
                prog.progress((e + 1) / dep, text=f"Epoch {e + 1}/{dep} · test accuracy {dtr.history.test_acc[-1] * 100:.1f}%")
                if dtr.diverged:
                    break
            prog.empty()
            st.session_state.d_tr = dtr
            st.session_state.d_cfg = dcfg
            st.session_state.d_time = time.perf_counter() - t0
        dtr = st.session_state.get("d_tr")
        if dtr is None:
            st.info("Choose settings on the left and press **Train**. The default network reaches about 97% on unseen digits in under a second.")
            st.pyplot(viz.digit_row(Xte_d[:20], [str(v) for v in yte_d[:20]]), clear_figure=True)
        else:
            if st.session_state.get("d_cfg") != dcfg:
                st.caption("Settings changed since this model was trained. Press Train to retrain.")
            pred = dtr.predict(Xte_d)
            acc = float((pred == yte_d).mean())
            html(ui.cards([
                ("Test accuracy", f"{acc * 100:.1f}%", True, acc),
                ("Mistakes", f"{int((pred != yte_d).sum())} / {len(yte_d)}"),
                ("Parameters", f"{dtr.model.num_parameters():,}"),
                ("Training time", f"{st.session_state.get('d_time', 0):.2f}s"),
            ]))
            c1, c2 = st.columns([1, 1.25])
            with c1:
                st.markdown("**Confusion matrix** (test set)")
                st.pyplot(viz.confusion(confusion_matrix(yte_d, pred, 10)), clear_figure=True)
            with c2:
                st.markdown("**Learning curves**")
                st.pyplot(viz.curves(dtr.history, figsize=(5.4, 2.5)), clear_figure=True)
                wrong = np.flatnonzero(pred != yte_d)[:20]
                if len(wrong):
                    st.markdown("**Some mistakes**: true → predicted")
                    st.pyplot(viz.digit_row(Xte_d[wrong], [f"{yte_d[i]}→{pred[i]}" for i in wrong], ["#c2410c"] * len(wrong), cols=8, fontsize=11),
                              clear_figure=True)
            st.markdown("**Try one**")
            k1, k2 = st.columns([1, 2.2])
            idx = k1.slider("Test image", 0, len(Xte_d) - 1, 7, key="d_idx")
            k1.pyplot(viz.digit_row(Xte_d[idx:idx + 1], [f"true: {yte_d[idx]}"], cols=1), clear_figure=True)
            probs = dtr.proba(Xte_d[idx:idx + 1])[0]
            k2.bar_chart({"probability": {str(i): float(p) for i, p in enumerate(probs)}}, height=240, color=viz.C1)
            k2.caption(f"The network says **{int(probs.argmax())}** with {probs.max() * 100:.1f}% confidence.")
            if dh:
                with st.expander("What the first layer looks for"):
                    st.pyplot(viz.weight_images(dtr.model.linears()[0].W.data), clear_figure=True)
                    st.caption("Each square shows one hidden neuron's 64 input weights laid out as an 8×8 image: "
                               "teal pixels push the neuron on, coral pixels push it off.")
    plt.close("all")

# ======================================================================== optimizer race
with tab_race:
    html(ui.section("03 · Optimizers", "Four ways down a hill", accent="down a hill", text=
                    "Training is a search for the lowest point of a loss surface. Start four optimizers at the same spot "
                    "and compare the paths they take."))
    left, right = st.columns([1, 2.3], gap="large")
    with left:
        land = st.selectbox("Landscape", list(LANDSCAPES), key="r_land")
        chosen = st.multiselect("Optimizers", ["SGD", "Momentum", "RMSprop", "Adam"], default=["SGD", "Momentum", "RMSprop", "Adam"], key="r_opts")
        rlr = st.select_slider("Learning rate", [0.001, 0.003, 0.01, 0.02, 0.05, 0.1, 0.2], value=0.02, key="r_lr")
        steps = st.slider("Steps", 20, 500, 200, 20, key="r_steps")
        st.markdown("""<p class="gl-note"><b>SGD</b> steps straight downhill. <b>Momentum</b> keeps a running velocity, so it speeds up along
long valleys and can overshoot. <b>RMSprop</b> divides each step by a running size of recent gradients, so steep and
flat directions move at similar speeds. <b>Adam</b> combines both ideas. Every gradient here comes from GradLab's own
autograd engine.</p>""", unsafe_allow_html=True)
    with right:
        if chosen:
            res = race(land, chosen, rlr, steps)
            f, start, window, minimum = LANDSCAPES[land]
            st.pyplot(viz.race_plot(f, window, res, minimum), clear_figure=True)
            best = min(res, key=lambda k: res[k][1][-1] if len(res[k][1]) else float("inf"))
            html(ui.cards([(f"{name}{'  ★' if name == best else ''}", f"{losses[-1]:.4g}" if len(losses) else "–", name == best)
                           for name, (path, losses) in res.items()], cols=len(res)))
            st.caption("Final value of the function for each optimizer (lower is better). ★ marks the lowest.")
        else:
            st.info("Pick at least one optimizer.")
        plt.close("all")

# ======================================================================== under the hood
with tab_hood:
    html(ui.section("04 · Under the hood", "Watch the chain rule work", accent="chain rule", text=
                    "Every model in this app is trained by the same few hundred lines of autodiff. Here it runs on a "
                    "single expression, so you can see every value and every gradient."))
    left, right = st.columns([1, 2.3], gap="large")
    EXPRS = {
        "L = tanh(a·b + c)": lambda a, b, c: (a * b + c).tanh(),
        "L = σ(a)·b + c²": lambda a, b, c: a.sigmoid() * b + c ** 2,
        "L = log(1 + eᵃᵇ) − c": lambda a, b, c: (1 + (a * b).exp()).log() - c,
        "L = (a − b)² / (c² + 1)": lambda a, b, c: (a - b) ** 2 / (c ** 2 + 1),
    }
    with left:
        expr = st.selectbox("Expression", list(EXPRS), key="h_expr")
        av = st.number_input("a", value=0.8, step=0.1, key="h_a")
        bv = st.number_input("b", value=-1.5, step=0.1, key="h_b")
        cv = st.number_input("c", value=0.5, step=0.1, key="h_c")
    with right:
        a, b, c = (Tensor(float(v), requires_grad=True) for v in (av, bv, cv))
        a.label, b.label, c.label = "a", "b", "c"
        L = EXPRS[expr](a, b, c)
        L.label = "L"
        L.backward()
        st.graphviz_chart(viz.graph_dot(L))
        eps = 1e-6
        rows = []
        for name, t, v in (("a", a, av), ("b", b, bv), ("c", c, cv)):
            vals = {"a": float(av), "b": float(bv), "c": float(cv)}
            hi, lo = dict(vals), dict(vals)
            hi[name] += eps
            lo[name] -= eps
            num = (EXPRS[expr](*(Tensor(hi[k]) for k in "abc")).item() - EXPRS[expr](*(Tensor(lo[k]) for k in "abc")).item()) / (2 * eps)
            g = float(t.grad)
            rows.append({"input": name, "backprop dL/d·": f"{g:.8f}", "finite difference": f"{num:.8f}",
                         "difference": f"{abs(g - num):.1e}"})
        st.markdown(f"**L = {L.item():.6f}**. Gradients from backpropagation, checked against nudging each input by ±10⁻⁶:")
        st.dataframe(rows, hide_index=True)
        st.markdown("**The same engine, used directly**")
        st.code("""from gradlab import Tensor, nn, optim

model = nn.mlp([2, 8, 8, 1], activation="tanh")
opt = optim.Adam(model.parameters(), lr=0.03)
for epoch in range(200):
    loss = nn.bce_with_logits(model(X), y)   # forward pass builds the graph
    opt.zero_grad()
    loss.backward()                          # reverse-mode autodiff
    opt.step()""", language="python")

html(ui.footer())
