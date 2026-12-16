"""Runs streamlit_app.py top to bottom with a fake Streamlit, in several scenarios."""
import os
import runpy

import pytest

import st_stub

APP = os.path.join(os.path.dirname(__file__), "..", "streamlit_app.py")


def run(press=(), values=None):
    st_stub.install()
    st_stub.CALLS.clear()
    st_stub.PRESS.clear()
    st_stub.PRESS.update(press)
    st_stub.VALUES.clear()
    st_stub.VALUES.update(values or {})
    runpy.run_path(APP, run_name="__main__")
    return [c[0] for c in st_stub.CALLS]


def test_first_load():
    st_stub.module.session_state.clear()
    calls = run()
    assert calls.count("pyplot") >= 3 and "graphviz_chart" in calls
    hero = next(c for c in st_stub.CALLS if c[0] == "components.html")[1][0]
    assert 'data-count="96.5"' in hero and "__STATS__" not in hero and "<canvas" in hero


@pytest.mark.parametrize("ds", ["Moons", "Circles", "Spiral", "XOR", "Blobs", "Checkerboard"])
def test_train_every_dataset(ds):
    st_stub.module.session_state.clear()
    run(press={"p_run"}, values={"p_ds": ds, "p_epochs": 50})
    tr = st_stub.module.session_state["p_tr"]
    assert tr.epochs == 50 and tr.history.test_acc[-1] > 0.6


def test_settings_variants_and_step_and_reset():
    st_stub.module.session_state.clear()
    v = {"p_layers": 3, "p_width": 4, "p_act": "relu", "p_opt": "SGD", "p_lr": 0.1, "p_batch": 1, "p_l2": 0.01,
         "p_feats": ["x₁", "x₂", "x₁²", "x₂²", "x₁x₂", "sin x₁", "sin x₂"], "p_nlayer": 3}
    run(press={"p_step"}, values=v)
    assert st_stub.module.session_state["p_tr"].epochs == 1
    run(press={"p_step"}, values=v)
    assert st_stub.module.session_state["p_tr"].epochs == 2       # same settings: training continues
    run(press={"p_reset"}, values=v)
    assert st_stub.module.session_state["p_tr"].epochs == 0
    run(values={**v, "p_layers": 0})                               # no hidden layer: logistic regression
    run(values={**v, "p_feats": []})                               # no features: warning, no crash


def test_divergence_is_reported():
    st_stub.module.session_state.clear()
    calls = run(press={"p_run"}, values={"p_lr": 1.0, "p_opt": "SGD", "p_act": "relu", "p_epochs": 400, "p_width": 16, "p_layers": 4})
    tr = st_stub.module.session_state["p_tr"]
    assert tr.diverged == ("error" in calls)


def test_digits_tab():
    st_stub.module.session_state.clear()
    run(press={"d_run"}, values={"d_epochs": 10})
    assert st_stub.module.session_state["d_tr"].history.test_acc[-1] > 0.9
    calls = run(values={"d_idx": 3})                               # rerun shows the stored model
    assert "bar_chart" in calls
    run(press={"d_run"}, values={"d_hidden": 0, "d_epochs": 5})   # plain softmax regression


@pytest.mark.parametrize("land", ["Rosenbrock valley", "Bowl (badly scaled)", "Saddle point", "Himmelblau (4 minima)"])
def test_race_and_hood(land):
    st_stub.module.session_state.clear()
    for e in ["L = tanh(a·b + c)", "L = σ(a)·b + c²", "L = log(1 + eᵃᵇ) − c", "L = (a − b)² / (c² + 1)"]:
        run(values={"r_land": land, "r_lr": 0.2, "h_expr": e})
    run(values={"r_opts": []})
