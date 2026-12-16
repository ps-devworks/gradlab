# ◆ GradLab

**Neural networks trained live in the browser, on an automatic-differentiation engine written from scratch in NumPy.** It doesn't use PyTorch, TensorFlow or JAX: the backpropagation, layers, losses and optimisers are all implemented here (about 700 lines of library code).

A Streamlit app on top lets you:

- **Playground:** pick a dataset (moons, circles, spiral, XOR, blobs, checkerboard), design a network, then watch the decision boundary and loss curves change as it trains. You can also see what every hidden neuron has learned.
- **Handwritten digits:** train a classifier on 1,797 real handwritten digits and get about 97% accuracy in under a second. Then inspect the confusion matrix, the mistakes, the per-digit probabilities and the first-layer weights.
- **Optimizer race:** SGD, Momentum, RMSprop and Adam start from the same point on four loss landscapes, and you watch their paths.
- **Under the hood:** type numbers into an expression and see its computation graph, with every value and gradient. Each gradient is checked against finite differences.

The app has its own light "lab notebook" design: paper-white background, ink text, serif headings, and coral and teal accents. Its effects:
- **Interactive hero:** a live topographic map of a loss landscape, drawn on a canvas with marching-squares contour lines. SGD, Momentum, RMSprop and Adam roll downhill as glowing particles with trails. Moving the pointer drags a valley, and clicking drops new optimizers.
- **Count-up statistics.**
- **A Train button with a slowly rotating gradient ring** (an animated CSS `@property`).
- **Headings that get a highlighter-pen sweep.**
- **Cards that lift and tilt on hover.**
- **A shimmering "training" badge.**
- **Sections that blur-and-rise into view.**

All of it switches off for anyone whose device is set to reduce motion.

![Decision boundaries learned on six datasets](docs/datasets.png)

## Measured results

From `python bench/benchmark.py` (raw output in `bench/results.json`). GradLab and scikit-learn get identical data splits and the same architecture and optimiser settings. Every number is a mean over 5 random seeds.

**2-D datasets** (400 points, noise 0.15, 30% held out; MLP 12-12 tanh, Adam lr 0.03, batch 32, 300 epochs)

| Dataset | GradLab test accuracy | scikit-learn MLPClassifier |
|---|---|---|
| Moons | 99.5% | 99.5% |
| Circles | 99.0% | 99.3% |
| Spiral | 99.2% | 99.3% |
| XOR | 97.3% | 97.7% |
| Blobs | 94.5% | 94.3% |
| Checkerboard | 83.8% | 84.8% |

**Handwritten digits** (1,797 8×8 images, stratified 75/25 split)

| Model | Test accuracy | Training time |
|---|---|---|
| GradLab MLP, 64 ReLU units, Adam, 30 epochs | **96.5%** | 0.21 s |
| scikit-learn MLPClassifier, same settings | 96.4% | 0.14 s |
| GradLab softmax regression (no hidden layer) | 94.8% | 0.09 s |
| scikit-learn LogisticRegression (L-BFGS) | 96.0% | 0.05 s |

**Correctness and speed**

- **Gradients:** all 27 operations and losses match central finite differences, with the worst relative error at **7.3 × 10⁻⁸**. A whole 3-layer network, every weight and bias, passes the same check.
- **Speed:** about **890 epochs per second** (about 8,000 optimiser steps per second) on the playground's default network, on a 2-core cloud VM. That's why training looks live.

GradLab is within about 1 point of scikit-learn everywhere, which shows the engine computes the same thing as a mature library. scikit-learn is a little faster: it runs its hand-written backward pass without building a graph.

| | |
|---|---|
| ![Spiral decision boundary](docs/spiral.png) | ![Hidden neurons](docs/neurons.png) |
| ![Optimizer race on Rosenbrock](docs/race_rosenbrock.png) | ![Digits confusion matrix](docs/confusion.png) |

## How the engine works

`gradlab/tensor.py` is a reverse-mode autodiff engine, the same idea as PyTorch's autograd:

- **Recording the graph.** Every operation (`+`, `*`, `@`, `tanh`, `log_softmax`, …) creates a new `Tensor` that remembers its inputs and a small closure. The closure applies the chain rule: given the gradient of the output, it adds the right gradient into each input. Inside `with no_grad():` nothing is recorded, which is how the optimisers update weights.
- **`backward()`.** This orders the graph topologically (iteratively, so a 5,000-step chain doesn't hit Python's recursion limit). It then runs the closures from the loss back to the weights, so each node's gradient is complete before it's passed further back.
- **Broadcasting.** When a `(1, n)` bias is added to an `(m, n)` batch, the bias gradient is summed over the batch axis (`_unbroadcast`), so layers work on whole batches.
- **Numerical stability.**
  - `log_softmax` subtracts the row maximum before exponentiating.
  - Binary cross-entropy is computed from raw scores as `max(x,0) − xy + log(1+e^−|x|)`.
  - `sigmoid` uses a different formula for positive and negative inputs.

  Logits of ±1,000 still give finite losses and gradients, and there's a test for it.

On top of the engine:

- **`gradlab/nn.py`:**
  - `Linear` layers: He initialisation for ReLU and GELU, Xavier for tanh and sigmoid
  - activations: ReLU, leaky ReLU, tanh, sigmoid, GELU
  - an `mlp()` builder
  - losses: cross-entropy, BCE-with-logits, MSE
  - L2 regularisation
- **`gradlab/optim.py`:**
  - SGD and SGD with momentum
  - RMSprop
  - Adam with bias correction: its first step moves every weight by exactly `lr`, and there's a test for that
- **`gradlab/train.py`:**
  - the training loop with train/test history and divergence detection
  - the optimiser race, whose gradients come from the engine too

Using the library directly:

```python
from gradlab import nn, optim

model = nn.mlp([2, 8, 8, 1], activation="tanh")
opt = optim.Adam(model.parameters(), lr=0.03)
for epoch in range(200):
    loss = nn.bce_with_logits(model(X), y)   # the forward pass records the graph
    opt.zero_grad()
    loss.backward()                          # reverse-mode autodiff
    opt.step()
```

## Run it locally

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Tests and benchmarks:

```bash
pip install pytest scikit-learn
python -m pytest -q          # 56 tests: gradient checks, stability, optimisers, training, and every tab of the app
python bench/benchmark.py    # the tables above
python bench/figures.py      # regenerates the images in docs/
```

`tests/test_app.py` runs the whole Streamlit script with a stand-in Streamlit module. It covers every tab, every dataset, step/reset, divergence and empty inputs, so a broken app is caught without a browser.

## Deploy (free) on Streamlit Community Cloud

1. Push this repo to GitHub.
2. Go to **share.streamlit.io**, sign in with GitHub, click **Create app** and choose this repo.
3. Set the branch to `main` and the main file to `streamlit_app.py`, then click **Deploy**.

See [DEPLOY.md](DEPLOY.md) for the details. The app needs only `streamlit`, `numpy` and `matplotlib`.

## Layout

```
gradlab/
  tensor.py        autograd engine (Tensor, backward, no_grad)
  nn.py            layers, MLP builder, losses, L2
  optim.py         SGD, Momentum, RMSprop, Adam
  data.py          2-D datasets, input features, bundled digits (digits.npz)
  train.py         training loop, history, confusion matrix, optimizer race
  viz.py           all figures (matplotlib) and the computation-graph DOT export
streamlit_app.py   the app (4 tabs)
tests/             engine tests + headless app tests
bench/             benchmark vs scikit-learn, README figures
```

## Limits

- CPU and NumPy only. It's made for small networks you can watch train, not for large images or text.
- Only dense (fully connected) layers: no convolutions or attention.
- The digits are 8×8, much smaller than MNIST's 28×28.

## Credits

Digits data: *Optical Recognition of Handwritten Digits*, UCI Machine Learning Repository (Alpaydin & Kaynak, 1998), CC BY 4.0.
