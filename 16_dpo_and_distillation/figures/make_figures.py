"""Figures for 16_dpo_and_distillation/THEORY.md.

Run from the repository root:

    uv run python 16_dpo_and_distillation/figures/make_figures.py

numpy and matplotlib only. Every figure illustrates a formula with toy numbers;
none of them is a training result.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
BLUE_RAMP = ("#84b9f3", "#257de0", "#0e3d7e")      # light to dark, for an ordered quantity
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e7e7e7"
STYLES = ("-", "--", "-.")

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelcolor": INK,
    "axes.edgecolor": MUTED,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "axes.axisbelow": True,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "text.color": INK,
    "legend.frameon": False,
    "legend.fontsize": 9,
    "lines.linewidth": 2.0,
})


def save(figure, name):
    figure.savefig(HERE / name, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    print("wrote", name)


def softplus(value):
    """log(1 + exp(value)), computed stably."""
    return np.logaddexp(0.0, value)


def softmax(logits, temperature=1.0):
    scaled = logits / temperature
    scaled = scaled - scaled.max(axis=-1, keepdims=True)
    weights = np.exp(scaled)
    return weights / weights.sum(axis=-1, keepdims=True)


# ---------------------------------------------------------------------------
# 1. DPO loss and its gradient as functions of delta
# ---------------------------------------------------------------------------
def figure_dpo_loss():
    delta = np.linspace(-60, 60, 481)
    figure, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for beta, color, style in zip((0.05, 0.1, 0.5), (BLUE, ORANGE, AQUA), STYLES):
        axes[0].plot(delta, softplus(-beta * delta), color=color, linestyle=style, label=rf"$\beta$ = {beta}")
        axes[1].plot(delta, beta / (1.0 + np.exp(beta * delta)), color=color, linestyle=style,
                     label=rf"$\beta$ = {beta}")
    axes[0].axhline(np.log(2), color=MUTED, linestyle=":", linewidth=1.2)
    axes[0].annotate("ln 2: every pair starts here", xy=(0, np.log(2)), xytext=(8, 1.6),
                     arrowprops={"arrowstyle": "-", "color": MUTED}, color=MUTED, fontsize=9)
    axes[0].plot([0], [np.log(2)], marker="o", color=INK, markersize=5)
    axes[0].set(xlabel=r"$\delta$ (nats)", ylabel=r"loss  $-\log\,\sigma(\beta\delta)$", ylim=(0, 4),
                title="DPO loss of one pair")
    axes[1].set(xlabel=r"$\delta$ (nats)", ylabel=r"$|\partial L / \partial \delta|$",
                title=r"How hard the pair pushes: $\beta\,\sigma(-\beta\delta)$")
    axes[0].legend(loc="upper right")
    axes[1].legend(loc="upper right")
    figure.tight_layout()
    save(figure, "dpo_loss_margin.png")


# ---------------------------------------------------------------------------
# 2. Label smoothing puts a minimum in the DPO loss
# ---------------------------------------------------------------------------
def figure_label_smoothing():
    beta = 0.1
    delta = np.linspace(-40, 80, 481)
    figure, axis = plt.subplots(figsize=(7.2, 3.9))
    for smoothing, color, style in zip((0.0, 0.1, 0.2), (BLUE, ORANGE, AQUA), STYLES):
        loss = (1 - smoothing) * softplus(-beta * delta) + smoothing * softplus(beta * delta)
        axis.plot(delta, loss, color=color, linestyle=style, label=f"s = {smoothing}")
        if smoothing > 0:
            best = np.log((1 - smoothing) / smoothing) / beta
            floor = -(smoothing * np.log(smoothing) + (1 - smoothing) * np.log(1 - smoothing))
            axis.plot([best], [floor], marker="o", color=color, markersize=7, markeredgecolor="white")
            target = (56, 1.75) if smoothing == 0.1 else (44, 2.35)
            axis.annotate(rf"s = {smoothing}: minimum at $\delta$ = {best:.1f}", xy=(best, floor),
                          xytext=target,
                          arrowprops={"arrowstyle": "-", "color": MUTED}, fontsize=9, color=INK, ha="center")
    axis.set(xlabel=r"$\delta$ (nats)", ylabel="loss", ylim=(0, 3.2),
             title=r"Smoothed DPO loss, $\beta$ = 0.1")
    axis.legend(loc="upper center")
    figure.tight_layout()
    save(figure, "dpo_label_smoothing.png")


# ---------------------------------------------------------------------------
# 3. ORPO: odds and the odds-ratio term
# ---------------------------------------------------------------------------
def figure_orpo():
    probability = np.linspace(0.005, 0.995, 400)
    figure, axes = plt.subplots(1, 2, figsize=(11, 3.8))

    axes[0].plot(probability, np.log(probability), color=BLUE, linestyle="-", label=r"$\log p$")
    axes[0].plot(probability, np.log(probability / (1 - probability)), color=ORANGE, linestyle="--",
                 label=r"$\log\,\mathrm{odds}(p) = \log\frac{p}{1-p}$")
    axes[0].axhline(0, color=MUTED, linewidth=0.8)
    axes[0].set(xlabel="p (per-token average probability of a response)", ylabel="nats", ylim=(-5.5, 5.5),
                title="Log-probability and log-odds")
    axes[0].legend(loc="lower right")

    for rejected, color, style in zip((0.2, 0.5, 0.8), (BLUE, ORANGE, AQUA), STYLES):
        log_ratio = np.log(probability / (1 - probability)) - np.log(rejected / (1 - rejected))
        axes[1].plot(probability, softplus(-log_ratio), color=color, linestyle=style,
                     label=rf"$p_r$ = {rejected}")
        axes[1].plot([rejected], [np.log(2)], marker="o", color=color, markersize=7, markeredgecolor="white")
    axes[1].axhline(np.log(2), color=MUTED, linestyle=":", linewidth=1.2, label=r"ln 2, where $p_c = p_r$")
    axes[1].set(xlabel=r"$p_c$ (chosen response)", ylabel=r"$-\log\,\sigma(\log\,\mathrm{OR})$", ylim=(0, 4),
                title="ORPO preference term")
    axes[1].legend(loc="upper right", title="rejected response")
    figure.tight_layout()
    save(figure, "orpo_odds_ratio.png")


# ---------------------------------------------------------------------------
# 4. Temperature: what it does to a distribution, and why the loss carries T^2
# ---------------------------------------------------------------------------
def figure_temperature():
    logits = np.array([6.0, 4.5, 3.5, 2.0, 1.0, 0.0, -1.0, -2.0])   # a toy 8-token vocabulary
    figure, axes = plt.subplots(1, 2, figsize=(11.5, 3.9))

    width = 0.27
    positions = np.arange(len(logits))
    for offset, (temperature, color) in enumerate(zip((1.0, 2.0, 4.0), BLUE_RAMP)):
        probabilities = softmax(logits, temperature)
        axes[0].bar(positions + (offset - 1) * width, probabilities, width=width - 0.03, color=color,
                    label=f"T = {temperature:g}  (top token {probabilities[0]:.2f})")
    axes[0].set_xticks(positions, [f"token {index + 1}" for index in positions], fontsize=8)
    axes[0].set(ylabel="probability", title="Softmax of the same toy logits at three temperatures")
    axes[0].grid(axis="x", visible=False)
    axes[0].legend(loc="upper right")

    rng = np.random.default_rng(0)
    teacher = rng.normal(size=(200, 50)) * 2.0
    student = teacher + rng.normal(size=(200, 50))
    temperatures = np.logspace(0, np.log10(20), 40)
    raw = []
    for temperature in temperatures:
        gradient = (softmax(student, temperature) - softmax(teacher, temperature)) / temperature
        raw.append(np.linalg.norm(gradient, axis=-1).mean())
    raw = np.array(raw)
    axes[1].loglog(temperatures, raw, color=ORANGE, linestyle="--", label="KL term alone")
    axes[1].loglog(temperatures, temperatures**2 * raw, color=BLUE, linestyle="-", label=r"KL term $\times\ T^2$")
    reference = raw[-1] * (temperatures[-1] / temperatures) ** 2
    axes[1].loglog(temperatures, reference, color=MUTED, linestyle=":", linewidth=1.2, label=r"slope $1/T^2$")
    axes[1].set(xlabel="temperature T", ylabel="mean gradient norm w.r.t. student logits",
                title="Gradient size of the soft term (toy random logits)")
    axes[1].legend(loc="lower left")
    figure.tight_layout()
    save(figure, "distillation_temperature.png")


# ---------------------------------------------------------------------------
# 5. The two directions of the KL divergence
# ---------------------------------------------------------------------------
def figure_kl_direction():
    x = np.linspace(-7, 7, 701)
    step = x[1] - x[0]

    def normal(mean, sigma):
        return np.exp(-0.5 * ((x - mean) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))

    teacher = 0.5 * normal(-2.0, 0.6) + 0.5 * normal(2.0, 0.6)

    # Forward KL(teacher || student): for a Gaussian student the minimum matches mean and variance.
    forward_mean = (x * teacher).sum() * step
    forward_sigma = np.sqrt((((x - forward_mean) ** 2) * teacher).sum() * step)
    forward = normal(forward_mean, forward_sigma)

    # Reverse KL(student || teacher): no closed form, a small grid search is enough.
    best = (np.inf, 0.0, 1.0)
    for mean in np.linspace(0.0, 3.0, 61):
        for sigma in np.linspace(0.3, 3.0, 55):
            student = normal(mean, sigma)
            value = (student * (np.log(student + 1e-300) - np.log(teacher + 1e-300))).sum() * step
            if value < best[0]:
                best = (value, mean, sigma)
    reverse = normal(best[1], best[2])

    figure, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for axis, student, color, title, note in (
        (axes[0], forward, BLUE, "KL(teacher || student): the distillation direction",
         "covers both modes,\nputs mass between them"),
        (axes[1], reverse, ORANGE, "KL(student || teacher): the reverse direction",
         "locks on one mode,\nignores the other"),
    ):
        axis.fill_between(x, teacher, color="#d9d9d9", label="teacher (two modes)")
        axis.plot(x, student, color=color, label="best single-Gaussian student")
        axis.set(xlabel="outcome", title=title)
        axis.text(0.03, 0.72, note, transform=axis.transAxes, fontsize=9, color=MUTED, va="top")
        axis.legend(loc="upper left", fontsize=8)
    axes[0].set_ylabel("density")
    axes[0].set_ylim(0, 0.95)
    figure.tight_layout()
    save(figure, "kl_direction.png")


if __name__ == "__main__":
    figure_dpo_loss()
    figure_label_smoothing()
    figure_orpo()
    figure_temperature()
    figure_kl_direction()
