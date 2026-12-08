"""Figures for 05 · Pytrees and state (THEORY.md).

Run from the repository root:
    uv run python 05_pytrees_and_state/figures/make_figures.py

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
LIGHT_BLUE = "#a9c3dc"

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


def flatten_layout():
    """Where each leaf of the notebook's `arrays_only` tree lands in the flat vector."""
    leaves = [
        ("['encoder'][0]['b']", (4,)),
        ("['encoder'][0]['w']", (3, 4)),
        ("['encoder'][1]['b']", (4,)),
        ("['encoder'][1]['w']", (4, 4)),
        ("['head'][0]", (4, 2)),
        ("['head'][1]", (2,)),
    ]
    figure, axis = plt.subplots(figsize=(10, 2.9))
    offset = 0
    for index, (name, shape) in enumerate(leaves):
        size = int(np.prod(shape))
        color = BLUE if index % 2 == 0 else LIGHT_BLUE
        axis.barh(0, size, left=offset, height=0.5, color=color, edgecolor="white")
        axis.text(offset + size / 2, 0, str(size), ha="center", va="center",
                  color="white" if index % 2 == 0 else "black", fontsize=10)
        axis.text(offset + size / 2, 0.33, f"{name}\nshape {shape}", ha="left", va="bottom",
                  rotation=28, fontsize=8.5)
        axis.text(offset, -0.33, str(offset), ha="center", va="top", fontsize=8.5, color=GRAY)
        offset += size
    axis.text(offset, -0.33, str(offset), ha="center", va="top", fontsize=8.5, color=GRAY)
    axis.set_xlim(-0.5, offset + 6)
    axis.set_ylim(-0.75, 1.75)
    axis.set_yticks([])
    axis.set_xticks([])
    axis.grid(False)
    for spine in axis.spines.values():
        spine.set_visible(False)
    axis.set_xlabel("position in the flat vector returned by ravel_pytree (46 numbers in total)")
    axis.set_title("Flattening order: dict keys sorted ('b' before 'w'), lists and tuples in order",
                   loc="left", fontsize=10.5)
    save(figure, "flatten_layout.png")


def momentum_trajectories():
    """Plain gradient descent against the notebook's momentum update on a narrow valley."""
    curvature = np.array([1.0, 25.0])
    learning_rate, momentum, steps = 0.02, 0.9, 60
    start = np.array([-4.0, 1.5])

    def loss(p):
        return 0.5 * np.sum(curvature * p**2, axis=-1)

    plain = [start]
    for _ in range(steps):
        plain.append(plain[-1] - learning_rate * curvature * plain[-1])
    heavy, velocity = [start], np.zeros(2)
    for _ in range(steps):
        velocity = momentum * velocity + curvature * heavy[-1]
        heavy.append(heavy[-1] - learning_rate * velocity)
    plain, heavy = np.array(plain), np.array(heavy)

    figure, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
    gx, gy = np.meshgrid(np.linspace(-4.6, 2.6, 200), np.linspace(-2.2, 2.2, 200))
    left.contour(gx, gy, 0.5 * (curvature[0] * gx**2 + curvature[1] * gy**2),
                 levels=[0.5, 2, 5, 10, 20, 40], colors=GRAY, linewidths=0.7, alpha=0.6)
    left.plot(plain[:, 0], plain[:, 1], "o-", color=BLUE, markersize=3, linewidth=1, label="no momentum")
    left.plot(heavy[:, 0], heavy[:, 1], "o-", color=ORANGE, markersize=3, linewidth=1, label="momentum 0.9")
    left.scatter([0], [0], marker="*", s=120, color="black", zorder=5, label="minimum")
    left.set_xlabel("parameter 1 (low curvature)")
    left.set_ylabel("parameter 2 (high curvature)")
    left.set_title(f"{steps} steps, learning rate {learning_rate}")
    left.legend(frameon=False, loc="lower right", fontsize=9)
    left.grid(False)

    right.plot(loss(plain), color=BLUE, label="no momentum")
    right.plot(loss(heavy), color=ORANGE, label="momentum 0.9")
    right.set_yscale("log")
    right.set_xlabel("step")
    right.set_ylabel("loss")
    right.set_title("Loss on the same quadratic")
    right.legend(frameon=False)
    figure.suptitle("v = momentum * v + g,  p = p - learning_rate * v  on a toy quadratic", fontsize=11)
    figure.tight_layout()
    save(figure, "momentum_trajectories.png")


def cross_entropy():
    """The loss as a function of the probability of the true class, and its gradient."""
    figure, (left, right) = plt.subplots(1, 2, figsize=(10, 3.9))
    p = np.linspace(0.005, 1.0, 400)
    left.plot(p, -np.log(p), color=BLUE)
    left.scatter([1 / 3], [np.log(3)], color=ORANGE, zorder=3)
    left.annotate("uniform guess over 3 classes\nloss = ln 3 = 1.10", (1 / 3, np.log(3)),
                  textcoords="offset points", xytext=(25, 25), arrowprops=dict(arrowstyle="->", color=GRAY))
    left.set_xlabel("probability the model gives to the true class")
    left.set_ylabel("loss = -log p")
    left.set_ylim(0, 5.5)
    left.set_title("Cross-entropy for one example")

    logits = np.array([2.0, 1.0, -1.0])
    probabilities = np.exp(logits) / np.exp(logits).sum()
    one_hot = np.array([0.0, 1.0, 0.0])
    positions = np.arange(3)
    right.bar(positions - 0.27, probabilities, width=0.27, color=BLUE, label="softmax probability p")
    right.bar(positions, one_hot, width=0.27, color=GRAY, label="one-hot target y (true class 1)")
    right.bar(positions + 0.27, probabilities - one_hot, width=0.27, color=ORANGE,
              label="gradient w.r.t. logits = p - y")
    for x, value in zip(positions + 0.27, probabilities - one_hot):
        right.text(x, value + (0.03 if value >= 0 else -0.03), f"{value:+.2f}", ha="center",
                   va="bottom" if value >= 0 else "top", fontsize=8.5)
    right.axhline(0.0, color="black", linewidth=0.8)
    right.set_xticks(positions, [f"class {i}\nlogit {l:+.0f}" for i, l in zip(positions, logits)])
    right.set_ylabel("value")
    right.set_ylim(-1.0, 1.8)
    right.set_title("Logits (2, 1, -1), true class 1")
    right.legend(frameon=False, fontsize=8.5, loc="upper right")
    figure.tight_layout()
    save(figure, "cross_entropy.png")


def exponential_moving_average():
    """EMA weights and the lag/smoothing trade-off on a synthetic sequence."""
    rng = np.random.default_rng(4)
    figure, (left, right) = plt.subplots(1, 2, figsize=(10, 3.9))
    age = np.arange(0, 400)
    for decay, color in [(0.9, ORANGE), (0.99, BLUE)]:
        left.plot(age, (1 - decay) * decay**age, color=color,
                  label=f"decay {decay}: mean age {decay / (1 - decay):.0f} steps")
    left.set_yscale("log")
    left.set_ylim(1e-6, 0.3)
    left.set_xlabel("age of a past value, in steps")
    left.set_ylabel("weight in the average")
    left.set_title("EMA weights: (1 - decay) * decay^age")
    left.legend(frameon=False)

    steps = 500
    signal = 1.0 - np.exp(-np.arange(steps) / 60.0) + rng.normal(scale=0.08, size=steps)
    right.plot(signal, color=GRAY, linewidth=0.8, alpha=0.7, label="synthetic noisy sequence")
    for decay, color in [(0.9, ORANGE), (0.99, BLUE)]:
        ema, values = signal[0], []
        for value in signal:
            ema = decay * ema + (1 - decay) * value
            values.append(ema)
        right.plot(values, color=color, label=f"EMA, decay {decay}")
    right.set_xlabel("step")
    right.set_ylabel("value")
    right.set_title("Higher decay: smoother, but it lags")
    right.legend(frameon=False, loc="lower right")
    figure.tight_layout()
    save(figure, "exponential_moving_average.png")


def global_norm_clipping():
    """Clipping by global norm rescales the whole tree by one factor."""
    figure, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
    norm = np.linspace(0.01, 4.0, 400)
    scale = np.minimum(1.0, 1.0 / norm)
    left.plot(norm, scale, color=BLUE, label="scale = min(1, max_norm / norm)")
    left.plot(norm, norm * scale, color=ORANGE, label="norm after clipping")
    left.axvline(1.0, color=GRAY, linestyle="--", label="max_norm = 1")
    left.set_xlabel("global norm of the tree before clipping")
    left.set_ylabel("value")
    left.set_title("One scalar factor for every leaf")
    left.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)

    angles = np.linspace(0.3, 2 * np.pi + 0.1, 7, endpoint=False)
    lengths = np.array([0.5, 1.6, 0.8, 2.4, 1.2, 0.3, 1.9])
    vectors = np.stack([np.cos(angles), np.sin(angles)], axis=1) * lengths[:, None]
    theta = np.linspace(0, 2 * np.pi, 200)
    right.plot(np.cos(theta), np.sin(theta), color=GRAY, linestyle="--", label="norm = max_norm")
    for vector, length in zip(vectors, lengths):
        clipped = vector * min(1.0, 1.0 / length)
        if length > 1.0:
            right.annotate("", xy=vector, xytext=(0, 0),
                           arrowprops=dict(arrowstyle="->", color=LIGHT_BLUE, linewidth=1.5))
        right.annotate("", xy=clipped, xytext=(0, 0),
                       arrowprops=dict(arrowstyle="->", color=ORANGE if length > 1.0 else BLUE, linewidth=2))
    right.plot([], [], color=LIGHT_BLUE, label="before (too long)")
    right.plot([], [], color=ORANGE, linewidth=2, label="after: same direction, norm 1")
    right.plot([], [], color=BLUE, linewidth=2, label="already short: unchanged")
    right.set_xlim(-2.7, 2.7)
    right.set_ylim(-2.7, 2.7)
    right.set_aspect("equal")
    right.set_xlabel("component 1")
    right.set_ylabel("component 2")
    right.set_title("Direction is kept, only length changes")
    right.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    figure.tight_layout()
    save(figure, "global_norm_clipping.png")


if __name__ == "__main__":
    flatten_layout()
    momentum_trajectories()
    cross_entropy()
    exponential_moving_average()
    global_norm_clipping()
