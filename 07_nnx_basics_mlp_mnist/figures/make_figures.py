"""Regenerate the concept figures of THEORY.md for lab 07.

Run from the repository root:
    uv run python 07_nnx_basics_mlp_mnist/figures/make_figures.py

numpy and matplotlib only. Every figure illustrates a concept; none of them is
a training result of the course.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).parent
BLUE, ORANGE, GREEN, RED, GRAY = "#2b6cb0", "#dd6b20", "#2f855a", "#c53030", "#4a5568"

plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "legend.frameon": False,
})


def save(figure, name):
    figure.savefig(OUT / name, dpi=150, bbox_inches="tight")
    plt.close(figure)


def cross_entropy():
    """Cross-entropy as a function of the true-class probability and of the logit margin."""
    figure, (left, right) = plt.subplots(1, 2, figsize=(10, 3.7))

    p = np.linspace(0.005, 1.0, 400)
    left.plot(p, -np.log(p), color=BLUE)
    for value in (0.1, 0.5, 0.9):
        left.plot([value], [-np.log(value)], "o", color=ORANGE)
        left.annotate(f"p = {value}\nloss = {-np.log(value):.3f}", (value, -np.log(value)),
                      textcoords="offset points", xytext=(8, 8), fontsize=9)
    left.set(xlabel="probability given to the correct class, $p_y$", ylabel="loss  $-\\ln p_y$  (nats)",
             title="Cross-entropy of one example", ylim=(0, 5.5))

    margin = np.linspace(-6, 10, 400)
    loss = np.log1p(9 * np.exp(-margin))
    right.plot(margin, loss, color=BLUE, label="loss  $\\ln(1 + 9e^{-m})$")
    right.axhline(np.log(10), color=ORANGE, linestyle="--", linewidth=1)
    right.plot([0], [np.log(10)], "o", color=ORANGE)
    right.annotate("m = 0: uniform guess,\nloss = ln 10 = 2.303", (0, np.log(10)), textcoords="offset points",
                   xytext=(14, 10), fontsize=9, color=ORANGE)
    right.set(xlabel="margin $m$: correct logit minus each of the 9 wrong logits", ylabel="loss (nats)",
              title="10 classes, the 9 wrong logits equal")
    right.legend(loc="upper right")
    save(figure, "cross_entropy.png")


def dropout():
    """Inverted dropout on one vector, and the distribution of its mean over many masks."""
    rng = np.random.default_rng(0)
    rate = 0.25
    activations = np.round(rng.uniform(0.2, 1.6, size=16), 2)
    mask = rng.random(16) >= rate
    dropped = activations * mask / (1.0 - rate)

    figure, (left, right) = plt.subplots(1, 2, figsize=(10, 3.7))
    index = np.arange(16)
    left.bar(index - 0.2, activations, 0.4, color=GRAY, label="before dropout")
    left.bar(index + 0.2, dropped, 0.4, color=BLUE, label=f"after: zeroed, or divided by {1 - rate:.2f}")
    left.set(xlabel="hidden unit", ylabel="activation", title=f"One dropout mask, rate {rate}")
    left.set_xticks(index)
    left.set_ylim(0, dropped.max() * 1.35)
    left.legend(loc="upper left")

    masks = rng.random((20000, 16)) >= rate
    means = (activations * masks / (1.0 - rate)).mean(axis=1)
    right.hist(means, bins=50, color=BLUE, alpha=0.8)
    right.axvline(activations.mean(), color=ORANGE, linestyle="--",
                  label=f"mean without dropout = {activations.mean():.3f}")
    right.axvline(means.mean(), color=RED, linestyle=":",
                  label=f"average over 20,000 masks = {means.mean():.3f}")
    right.set(xlabel="mean activation of the layer under one mask", ylabel="number of masks",
              title="The scaling keeps the expected value")
    right.set_ylim(0, right.get_ylim()[1] * 1.35)
    right.legend(loc="upper left")
    save(figure, "dropout.png")


def init_scale():
    """How the kernel scale at initialization changes the signal size through a deep ReLU MLP."""
    rng = np.random.default_rng(0)
    width, depth = 256, 12
    x0 = rng.standard_normal((256, width))
    choices = (
        ("std = 2 / sqrt(fan_in): too large", 2.0, RED),
        ("std = sqrt(2 / fan_in): He normal", np.sqrt(2.0), GREEN),
        ("std = 1 / sqrt(fan_in): LeCun normal", 1.0, BLUE),
        ("std = 0.5 / sqrt(fan_in): too small", 0.5, GRAY),
    )
    figure, axis = plt.subplots(figsize=(7, 3.8))
    for label, gain, colour in choices:
        x, sizes = x0, [np.sqrt((x0 ** 2).mean())]
        for _ in range(depth):
            kernel = rng.standard_normal((width, width)) * gain / np.sqrt(width)
            x = np.maximum(x @ kernel, 0.0)
            sizes.append(np.sqrt((x ** 2).mean()))
        axis.plot(range(depth + 1), sizes, marker="o", markersize=3, color=colour, label=label)
    axis.set_yscale("log")
    axis.set(xlabel="number of Linear + ReLU layers applied", ylabel="RMS activation (log scale)",
             title="Signal size through a ReLU MLP of width 256 at initialization")
    axis.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    save(figure, "init_scale.png")


def adam_vs_sgd():
    """SGD and Adam on a badly conditioned quadratic."""
    curvature = np.array([1.0, 40.0])

    def grad(theta):
        return curvature * theta

    start = np.array([-9.0, 1.6])
    steps = 60

    theta, sgd_path = start.copy(), [start.copy()]
    for _ in range(steps):
        theta = theta - 0.045 * grad(theta)
        sgd_path.append(theta.copy())

    theta, adam_path = start.copy(), [start.copy()]
    m, v = np.zeros(2), np.zeros(2)
    b1, b2, eps, lr = 0.9, 0.999, 1e-8, 0.5
    for t in range(1, steps + 1):
        g = grad(theta)
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        theta = theta - lr * (m / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + eps)
        adam_path.append(theta.copy())

    sgd_path, adam_path = np.array(sgd_path), np.array(adam_path)

    def loss(path):
        return 0.5 * (curvature * path ** 2).sum(axis=1)

    figure, (left, right) = plt.subplots(1, 2, figsize=(10, 3.7))
    xs, ys = np.meshgrid(np.linspace(-10, 3, 200), np.linspace(-2.2, 2.2, 200))
    left.contour(xs, ys, 0.5 * (curvature[0] * xs ** 2 + curvature[1] * ys ** 2),
                 levels=[1, 5, 15, 30, 50, 80], colors=GRAY, linewidths=0.6, alpha=0.6)
    left.plot(*sgd_path.T, marker="o", markersize=2.5, linewidth=1, color=ORANGE, label="SGD, lr 0.045")
    left.plot(*adam_path.T, marker="o", markersize=2.5, linewidth=1, color=BLUE, label="Adam, lr 0.5")
    left.plot([0], [0], "*", color="black", markersize=10, label="minimum")
    left.set(xlabel="$\\theta_1$ (curvature 1)", ylabel="$\\theta_2$ (curvature 40)",
             title="Paths on $L = \\frac{1}{2}(\\theta_1^2 + 40\\,\\theta_2^2)$")
    left.grid(False)
    left.legend(loc="lower right", fontsize=9)

    right.semilogy(loss(sgd_path), color=ORANGE, label="SGD, lr 0.045")
    right.semilogy(loss(adam_path), color=BLUE, label="Adam, lr 0.5")
    right.set(xlabel="step", ylabel="loss (log scale)", title="Loss along the two paths")
    right.legend()
    save(figure, "adam_vs_sgd.png")


if __name__ == "__main__":
    cross_entropy()
    dropout()
    init_scale()
    adam_vs_sgd()
    print("wrote", sorted(path.name for path in OUT.glob("*.png")))
