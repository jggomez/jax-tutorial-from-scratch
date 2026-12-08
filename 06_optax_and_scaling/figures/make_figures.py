"""Figures for 06 · Optax and scaling up (THEORY.md).

Run from the repository root:
    uv run python 06_optax_and_scaling/figures/make_figures.py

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


def warmup_cosine(step, init_value, peak_value, warmup_steps, decay_steps, end_value):
    """The formula of optax.warmup_cosine_decay_schedule, written with numpy."""
    step = np.asarray(step, dtype=float)
    warm = init_value + (peak_value - init_value) * step / warmup_steps
    progress = np.clip((step - warmup_steps) / (decay_steps - warmup_steps), 0.0, 1.0)
    cosine = end_value + (peak_value - end_value) * 0.5 * (1.0 + np.cos(np.pi * progress))
    return np.where(step < warmup_steps, warm, cosine)


def schedule():
    """The notebook's schedule at full size: 640 steps, 64 of warmup."""
    total, warmup, peak, end = 640, 64, 3e-3, 1e-5
    steps = np.arange(total + 1)
    values = warmup_cosine(steps, 0.0, peak, warmup, total, end)

    figure, axis = plt.subplots(figsize=(7, 4))
    axis.plot(steps, values * 1e3, color=BLUE, label="warmup + cosine decay")
    axis.axhline(1.0, color=ORANGE, linestyle="--", label="constant 1e-3 (the first Adam run)")
    axis.axvline(warmup, color=GRAY, linestyle=":", label="end of warmup (step 64)")
    midpoint = warmup + (total - warmup) // 2
    axis.scatter([midpoint], [warmup_cosine(midpoint, 0.0, peak, warmup, total, end) * 1e3], color=BLUE, zorder=3)
    axis.annotate("halfway through the cosine:\n(peak + end) / 2 = 1.505e-3", (midpoint, 1.505),
                  textcoords="offset points", xytext=(18, 22), arrowprops=dict(arrowstyle="->", color=GRAY))
    axis.annotate("peak 3e-3", (warmup, 3.0), textcoords="offset points", xytext=(4, 7))
    axis.annotate("end 1e-5", (total, 0.01), textcoords="offset points", xytext=(-38, 38),
                  arrowprops=dict(arrowstyle="->", color=GRAY))
    axis.set_ylim(-0.15, 3.45)
    axis.set_xlabel("optimizer step")
    axis.set_ylabel("learning rate (x 1e-3)")
    axis.set_title("Linear warmup from 0, then half a cosine down to the end value")
    axis.legend(frameon=False, loc="upper right")
    figure.tight_layout()
    save(figure, "warmup_cosine_schedule.png")


def adam_bias_correction():
    """Why Adam divides its moments by 1 - beta^t."""
    figure, (left, right) = plt.subplots(1, 2, figsize=(10, 3.9))
    steps = np.arange(1, 5001)
    left.plot(steps, 1.0 / (1.0 - 0.9**steps), color=ORANGE, label="first moment, b1 = 0.9")
    left.plot(steps, 1.0 / (1.0 - 0.999**steps), color=BLUE, label="second moment, b2 = 0.999")
    left.set_xscale("log")
    left.set_yscale("log")
    left.set_xlabel("step t")
    left.set_ylabel("correction factor 1 / (1 - beta^t)")
    left.set_title("The correction matters only early on")
    left.legend(frameon=False)

    rng = np.random.default_rng(5)
    count = 60
    gradient = 1.0 + rng.normal(scale=0.3, size=count)
    raw, corrected, moment = [], [], 0.0
    for t, g in enumerate(gradient, start=1):
        moment = 0.9 * moment + 0.1 * g
        raw.append(moment)
        corrected.append(moment / (1.0 - 0.9**t))
    t_axis = np.arange(1, count + 1)
    right.plot(t_axis, gradient, color=GRAY, linewidth=0.8, alpha=0.7, label="synthetic gradient, mean 1")
    right.plot(t_axis, raw, color=RED, label="m (starts at 0, biased low)")
    right.plot(t_axis, corrected, color=BLUE, label="m / (1 - b1^t)")
    right.axhline(1.0, color="black", linewidth=0.8, linestyle=":")
    right.set_xlabel("step t")
    right.set_ylabel("value")
    right.set_title("First moment with and without correction")
    right.legend(frameon=False, fontsize=8.5, loc="lower right")
    figure.tight_layout()
    save(figure, "adam_bias_correction.png")


def sgd_vs_adam():
    """Per-coordinate scaling: SGD and Adam on a quadratic with unequal curvature."""
    curvature = np.array([1.0, 50.0])
    start = np.array([-4.0, 1.5])
    steps = 80

    sgd = [start]
    for _ in range(steps):
        sgd.append(sgd[-1] - 0.035 * curvature * sgd[-1])

    adam, m, v = [start], np.zeros(2), np.zeros(2)
    for t in range(1, steps + 1):
        g = curvature * adam[-1]
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g**2
        adam.append(adam[-1] - 0.15 * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8))
    sgd, adam = np.array(sgd), np.array(adam)

    figure, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
    gx, gy = np.meshgrid(np.linspace(-4.6, 1.6, 200), np.linspace(-1.9, 1.9, 200))
    left.contour(gx, gy, 0.5 * (curvature[0] * gx**2 + curvature[1] * gy**2),
                 levels=[1, 4, 10, 25, 50, 90], colors=GRAY, linewidths=0.7, alpha=0.6)
    left.plot(sgd[:, 0], sgd[:, 1], "o-", color=BLUE, markersize=3, linewidth=1, label="SGD, learning rate 0.035")
    left.plot(adam[:, 0], adam[:, 1], "o-", color=ORANGE, markersize=3, linewidth=1, label="Adam, learning rate 0.15")
    left.scatter([0], [0], marker="*", s=120, color="black", zorder=5, label="minimum")
    left.set_xlabel("parameter 1 (curvature 1)")
    left.set_ylabel("parameter 2 (curvature 50)")
    left.set_title(f"{steps} steps on a toy quadratic")
    left.legend(frameon=False, fontsize=8.5, loc="lower right")
    left.grid(False)

    t_axis = np.arange(steps + 1)
    right.plot(t_axis, np.abs(sgd[:, 0]), color=BLUE, label="SGD, parameter 1")
    right.plot(t_axis, np.abs(sgd[:, 1]), color=BLUE, linestyle="--", label="SGD, parameter 2")
    right.plot(t_axis, np.abs(adam[:, 0]), color=ORANGE, label="Adam, parameter 1")
    right.plot(t_axis, np.abs(adam[:, 1]), color=ORANGE, linestyle="--", label="Adam, parameter 2")
    right.set_yscale("log")
    right.set_ylim(1e-4, 10)
    right.set_xlabel("step")
    right.set_ylabel("distance to the minimum, per coordinate")
    right.set_title("Per-coordinate progress")
    right.legend(frameon=False, fontsize=8.5, ncol=2, loc="lower left")
    figure.tight_layout()
    save(figure, "sgd_vs_adam.png")


def weight_decay():
    """Decay applied to a weight per step: L2 inside Adam against decoupled decay."""
    learning_rate, decay, weight = 1e-3, 1e-2, 1.0
    gradient = np.logspace(-5, 1, 300)
    coupled = learning_rate * decay * weight / (gradient + decay * weight)
    decoupled = np.full_like(gradient, learning_rate * decay * weight)

    figure, axis = plt.subplots(figsize=(7, 4))
    axis.plot(gradient, decoupled, color=BLUE, label="decoupled (AdamW): lr * lambda * w")
    axis.plot(gradient, coupled, color=ORANGE,
              label="L2 term added to the gradient, then Adam:\nlr * lambda * w / (|g| + lambda * w)")
    axis.axvline(decay * weight, color=GRAY, linestyle=":", label="|g| = lambda * w")
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_xlabel("size of the loss gradient |g| for this weight (steady, same sign as w)")
    axis.set_ylabel("shrinkage of the weight per step")
    axis.set_title("w = 1, lr = 1e-3, lambda = 1e-2, steady-state Adam")
    axis.set_ylim(5e-7, 2e-2)
    axis.legend(frameon=False, fontsize=8.5, loc="upper right")
    figure.tight_layout()
    save(figure, "weight_decay_coupled_vs_decoupled.png")


def sharding_layout():
    """A batch split along the "data" mesh axis and parameters replicated."""
    colors = [BLUE, ORANGE, GREEN, RED]
    figure, (left, right) = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw={"width_ratios": [1, 1.25]})

    for device in range(4):
        left.add_patch(plt.Rectangle((0, 3 - device), 3, 1, facecolor=colors[device], alpha=0.75, edgecolor="white"))
        left.text(1.5, 3.5 - device, f"device {device}\nrows {32 * device}-{32 * device + 31}",
                  ha="center", va="center", color="white", fontsize=10)
    left.annotate("", xy=(3.35, 0), xytext=(3.35, 4), arrowprops=dict(arrowstyle="<->", color=GRAY))
    left.text(3.5, 2, "axis 0: 128 examples\nsplit along mesh axis \"data\"", va="center", fontsize=9)
    left.annotate("", xy=(0, 4.25), xytext=(3, 4.25), arrowprops=dict(arrowstyle="<->", color=GRAY))
    left.text(1.5, 4.4, "axis 1: 20 features, not split", ha="center", fontsize=9)
    left.set_xlim(-0.2, 6.2)
    left.set_ylim(-0.3, 5.2)
    left.set_title('Batch x, shape (128, 20): P("data")', fontsize=10.5)
    left.axis("off")

    for device in range(4):
        x0 = device * 1.55
        right.add_patch(plt.Rectangle((x0, 0.6), 1.3, 2.6, facecolor="none", edgecolor=colors[device], linewidth=2))
        right.text(x0 + 0.65, 3.35, f"device {device}", ha="center", color=colors[device], fontsize=10)
        right.add_patch(plt.Rectangle((x0 + 0.15, 1.9), 1.0, 1.1, facecolor=LIGHT_BLUE, edgecolor="white"))
        right.text(x0 + 0.65, 2.45, "all of\nparams", ha="center", va="center", fontsize=9)
        right.add_patch(plt.Rectangle((x0 + 0.15, 0.8), 1.0, 0.9, facecolor=colors[device], alpha=0.75, edgecolor="white"))
        right.text(x0 + 0.65, 1.25, "32 rows\nof x, y", ha="center", va="center", color="white", fontsize=9)
    right.text(3.0, 0.1, "each device computes the loss sum of its 32 rows;\n"
                         "the compiled program combines them into one mean and one gradient",
               ha="center", va="center", fontsize=9)
    right.set_xlim(-0.2, 6.2)
    right.set_ylim(-0.4, 3.8)
    right.set_title("What each device holds: params are P(), fully replicated", fontsize=10.5)
    right.axis("off")
    figure.tight_layout()
    save(figure, "sharding_layout.png")


if __name__ == "__main__":
    schedule()
    adam_bias_correction()
    sgd_vs_adam()
    weight_decay()
    sharding_layout()
