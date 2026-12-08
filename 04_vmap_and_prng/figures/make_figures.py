"""Figures for 04 · vmap and random numbers (THEORY.md).

Run from the repository root:
    uv run python 04_vmap_and_prng/figures/make_figures.py

numpy + matplotlib only. Every figure illustrates a concept; none is a result
of running the notebook.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).parent
BLUE, ORANGE, GREEN, RED, GRAY = "#2f5d8a", "#d9822b", "#4a8c5f", "#b0413e", "#6b6b6b"

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.3,
    }
)


def save(figure, name):
    figure.savefig(OUT / name, dpi=150, bbox_inches="tight")
    plt.close(figure)
    print("wrote", name)


def nested_vmap_pairwise():
    """Two nested vmaps turn a function of two points into an all-pairs matrix."""
    rng = np.random.default_rng(0)
    points = rng.normal(size=(6, 2))
    difference = points[:, None, :] - points[None, :, :]
    distances = np.sum(difference**2, axis=-1)

    figure, (left, right) = plt.subplots(1, 2, figsize=(9.5, 4.2))
    left.scatter(points[:, 0], points[:, 1], s=60, color=BLUE, zorder=3)
    for index, (x, y) in enumerate(points):
        left.annotate(str(index), (x, y), textcoords="offset points", xytext=(7, 6))
    a, b = 1, 4
    left.plot(points[[a, b], 0], points[[a, b], 1], color=ORANGE, linewidth=2, zorder=2,
              label=f"squared_distance(points[{a}], points[{b}])")
    left.set_xlabel("coordinate 1")
    left.set_ylabel("coordinate 2")
    left.set_title("Six points: the function sees one pair")
    left.set_aspect("equal", adjustable="datalim")
    left.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), frameon=False)

    image = right.imshow(distances, cmap="Blues")
    for i in range(6):
        for j in range(6):
            value = distances[i, j]
            right.text(j, i, f"{value:.1f}", ha="center", va="center", fontsize=8,
                       color="white" if value > distances.max() * 0.55 else "black")
    right.add_patch(plt.Rectangle((b - 0.5, a - 0.5), 1, 1, fill=False, edgecolor=ORANGE, linewidth=2.5))
    right.set_xticks(range(6))
    right.set_yticks(range(6))
    right.set_xlabel("j  (inner vmap, in_axes=(None, 0))")
    right.set_ylabel("i  (outer vmap, in_axes=(0, None))")
    right.set_title("Two nested vmaps: out[i, j] for all pairs")
    right.grid(False)
    figure.colorbar(image, ax=right, fraction=0.046, pad=0.04, label="squared distance")
    figure.tight_layout()
    save(figure, "nested_vmap_pairwise.png")


def per_example_gradients():
    """Per-example gradients, their mean, and per-example clipping."""
    w = np.array([0.3, -0.2])
    x = np.array([[1.5, -1.0], [-0.6, 1.1], [0.9, -0.8], [-1.2, -0.3], [0.2, 1.3], [1.1, 1.0]])
    y = np.array([0.0, 1.0, 0.0, 1.0, 1.0, 1.0])
    prediction = np.tanh(x @ w)
    grads = (2.0 * (prediction - y) * (1.0 - prediction**2))[:, None] * x
    mean = grads.mean(axis=0)
    norms = np.linalg.norm(grads, axis=1)

    figure, (left, right) = plt.subplots(1, 2, figsize=(9.5, 4.2))
    for index, g in enumerate(grads):
        left.annotate("", xy=g, xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=BLUE, linewidth=1.5))
        shift = 11 * g / np.linalg.norm(g)
        left.annotate(str(index), g, textcoords="offset points", xytext=shift, color=BLUE,
                      ha="center", va="center")
    left.annotate("", xy=mean, xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=ORANGE, linewidth=3))
    left.plot([], [], color=BLUE, label="gradient of one example (vmap of grad)")
    left.plot([], [], color=ORANGE, linewidth=3, label="their mean = gradient of the mean loss")
    limit = np.abs(grads).max() * 1.25
    left.set_xlim(-limit, limit)
    left.set_ylim(-limit, limit)
    left.set_aspect("equal")
    left.set_xlabel("d loss / d w[0]")
    left.set_ylabel("d loss / d w[1]")
    left.set_title("Six per-example gradients in parameter space")
    left.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), frameon=False)

    threshold = float(np.median(norms))
    positions = np.arange(len(norms))
    right.bar(positions - 0.2, norms, width=0.4, color=BLUE, label="norm of each gradient")
    right.bar(positions + 0.2, np.minimum(norms, threshold), width=0.4, color=GREEN,
              label="after per-example clipping")
    right.axhline(threshold, color=RED, linestyle="--", label="clipping threshold C")
    right.set_xticks(positions)
    right.set_xlabel("example index")
    right.set_ylabel("gradient norm")
    right.set_title("What you can only do with per-example gradients")
    right.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), frameon=False)
    figure.tight_layout()
    save(figure, "per_example_gradients.png")


def monte_carlo_error():
    """Standard deviation of the Monte Carlo estimate of pi against sample count."""
    rng = np.random.default_rng(8)
    sizes = np.array([10, 30, 100, 300, 1000, 3000, 10000])
    repeats = 200
    empirical = []
    for n in sizes:
        xy = rng.uniform(size=(repeats, n, 2))
        estimates = 4.0 * np.mean(np.sum(xy**2, axis=2) < 1.0, axis=1)
        empirical.append(estimates.std())
    grid = np.logspace(1, 4, 100)
    theory = np.sqrt(np.pi * (4.0 - np.pi) / grid)

    figure, axis = plt.subplots(figsize=(6.5, 4))
    axis.plot(grid, theory, color=BLUE, label=r"theory: $\sqrt{\pi(4-\pi)/N}$")
    axis.scatter(sizes, empirical, color=ORANGE, zorder=3,
                 label=f"numpy simulation, {repeats} independent estimates per N")
    axis.axvline(2000, color=GRAY, linestyle="--", label="N = 2000 (the notebook's exercise)")
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_xlabel("points per estimate, N")
    axis.set_ylabel("standard deviation of the estimate of pi")
    axis.set_title("Monte Carlo error falls as 1 / sqrt(N)")
    axis.legend(frameon=False, loc="lower left")
    figure.tight_layout()
    save(figure, "monte_carlo_error.png")


def inverted_dropout():
    """Inverted dropout keeps the mean and inflates the variance."""
    rng = np.random.default_rng(0)
    rate = 0.5
    activations = np.ones(16)
    keep = rng.uniform(size=16) < (1.0 - rate)
    dropped = np.where(keep, activations / (1.0 - rate), 0.0)

    figure, (left, right) = plt.subplots(1, 2, figsize=(9.5, 3.9))
    positions = np.arange(16)
    left.bar(positions - 0.2, activations, width=0.4, color=GRAY, label="input x (all ones)")
    left.bar(positions + 0.2, dropped, width=0.4, color=BLUE, label="output: 0 or x / (1 - rate)")
    left.axhline(dropped.mean(), color=ORANGE, linestyle="--",
                 label=f"mean of this one output = {dropped.mean():.2f} (expected value: 1)")
    left.set_xlabel("unit index")
    left.set_ylabel("activation")
    left.set_title("One dropout mask, rate = 0.5")
    left.set_ylim(0, 2.9)
    left.legend(loc="upper left", frameon=False, ncol=1, fontsize=8.5)

    rates = np.linspace(0.0, 0.9, 200)
    right.plot(rates, 1.0 / (1.0 - rates), color=BLUE, label="scale of a kept unit, 1 / (1 - rate)")
    right.plot(rates, rates / (1.0 - rates), color=ORANGE,
               label=r"variance of the output for x = 1, rate / (1 - rate)")
    right.axhline(1.0, color=GRAY, linewidth=0.8)
    right.plot(rates, np.ones_like(rates), color=GREEN, linestyle="--", label="expected output (always x = 1)")
    right.set_xlabel("dropout rate")
    right.set_ylabel("value")
    right.set_ylim(0, 10)
    right.set_title("Mean is preserved, noise grows with the rate")
    right.legend(frameon=False, fontsize=8.5)
    figure.tight_layout()
    save(figure, "inverted_dropout.png")


def he_initialization():
    """Signal size through a deep ReLU stack for three weight scales."""
    rng = np.random.default_rng(2)
    width, depth, batch = 256, 30, 200
    figure, axis = plt.subplots(figsize=(6.5, 4))
    for gain, color, label in [
        (1.0, RED, "Var(w) = 1 / fan_in  (signal halves per layer)"),
        (2.0, BLUE, "Var(w) = 2 / fan_in  (He: used by init_mlp)"),
        (3.0, ORANGE, "Var(w) = 3 / fan_in  (signal grows 1.5x per layer)"),
    ]:
        x = rng.normal(size=(batch, width))
        sizes = [np.mean(x**2)]
        for _ in range(depth):
            weight = rng.normal(size=(width, width)) * np.sqrt(gain / width)
            x = np.maximum(x @ weight, 0.0)
            sizes.append(np.mean(x**2))
        axis.plot(sizes, color=color, label=label)
    axis.set_yscale("log")
    axis.set_xlabel("layer")
    axis.set_ylabel("mean squared activation")
    axis.set_title("ReLU network at initialization, width 256")
    axis.legend(frameon=False, fontsize=9)
    figure.tight_layout()
    save(figure, "he_initialization.png")


if __name__ == "__main__":
    nested_vmap_pairwise()
    per_example_gradients()
    monte_carlo_error()
    inverted_dropout()
    he_initialization()
