"""Figures for 10 · A GPT-style transformer from scratch (THEORY.md).

Run from the repository root:

    uv run python 10_transformer_minigpt/figures/make_figures.py

numpy + matplotlib only. Every figure illustrates a concept; none of them is a
training result of the course.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).parent
BLUE, ORANGE, GREEN, GRAY, RED = "#2f6f9f", "#d9822b", "#4c9a6a", "#7a7a7a", "#b5403a"

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 100,
    }
)


def save(figure, name):
    figure.savefig(OUT / name, dpi=150, bbox_inches="tight")
    plt.close(figure)


def softmax(x, axis=-1):
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def causal_mask_figure():
    """Raw scores, the causal mask, and the weights after the masked softmax."""
    rng = np.random.default_rng(0)
    tokens = ["RO", "ME", "O", ":", "\\n", "But", ",", "soft"]
    time = len(tokens)
    scores = rng.normal(size=(time, time))
    allowed = np.tril(np.ones((time, time), dtype=bool))
    weights = softmax(np.where(allowed, scores, -np.inf))

    figure, axes = plt.subplots(1, 3, figsize=(13, 4.3), constrained_layout=True)

    image = axes[0].imshow(scores, cmap="RdBu_r", vmin=-2.5, vmax=2.5)
    axes[0].set_title("1. Raw scores $q_t \\cdot k_s / \\sqrt{d}$")
    figure.colorbar(image, ax=axes[0], shrink=0.75)

    axes[1].imshow(allowed, cmap="Greys", vmin=0, vmax=1.6)
    for row in range(time):
        for column in range(time):
            axes[1].text(
                column, row, "0" if allowed[row, column] else "$-\\infty$",
                ha="center", va="center", fontsize=8, color="white" if allowed[row, column] else GRAY,
            )
    axes[1].set_title("2. Additive causal mask (lower triangle allowed)")

    image = axes[2].imshow(weights, cmap="viridis", vmin=0, vmax=1)
    axes[2].set_title("3. Weights after softmax (each row sums to 1)")
    figure.colorbar(image, ax=axes[2], shrink=0.75)

    for axis in axes:
        axis.set_xticks(range(time), tokens, rotation=90)
        axis.set_yticks(range(time), tokens)
        axis.set_xlabel("attended position $s$ (key)")
        axis.spines[:].set_visible(False)
    axes[0].set_ylabel("position doing the lookup $t$ (query)")
    figure.suptitle("Causal self-attention on 8 tokens: position $t$ only sees positions $s \\leq t$")
    save(figure, "causal_mask.png")


def scaling_figure():
    """Why the scores are divided by sqrt(d)."""
    rng = np.random.default_rng(1)
    widths = np.array([4, 8, 16, 32, 64, 128, 256, 512])
    keys, trials = 16, 400
    std_raw, std_scaled, peak_raw, peak_scaled = [], [], [], []
    for width in widths:
        q = rng.normal(size=(trials, 1, width))
        k = rng.normal(size=(trials, keys, width))
        raw = (q * k).sum(-1)                               # (trials, keys)
        scaled = raw / np.sqrt(width)
        std_raw.append(raw.std())
        std_scaled.append(scaled.std())
        peak_raw.append(softmax(raw).max(-1).mean())
        peak_scaled.append(softmax(scaled).max(-1).mean())

    figure, (left, right) = plt.subplots(1, 2, figsize=(11, 3.8), constrained_layout=True)
    left.plot(widths, std_raw, marker="o", color=ORANGE, label="$q \\cdot k$ (no scaling)")
    left.plot(widths, np.sqrt(widths), linestyle=":", color=GRAY, label="$\\sqrt{d}$ (theory)")
    left.plot(widths, std_scaled, marker="s", color=BLUE, label="$q \\cdot k / \\sqrt{d}$")
    left.set_xscale("log", base=2)
    left.set_yscale("log")
    left.set(xlabel="head width $d$", ylabel="standard deviation of the score",
             title="Score spread grows as $\\sqrt{d}$ unless it is divided out")
    left.legend(frameon=False)

    right.plot(widths, peak_raw, marker="o", color=ORANGE, label="no scaling")
    right.plot(widths, peak_scaled, marker="s", color=BLUE, label="scaled by $1/\\sqrt{d}$")
    right.axhline(1 / keys, linestyle="--", color=GRAY, label=f"uniform over {keys} keys")
    right.set_xscale("log", base=2)
    right.set(xlabel="head width $d$", ylabel="mean of the largest attention weight", ylim=(0, 1.05),
              title="Without scaling the softmax saturates to one-hot")
    right.legend(frameon=False, loc="center right")
    figure.suptitle("Random unit-variance queries and keys, 16 keys per query")
    save(figure, "score_scaling.png")


def position_figure():
    """Attention is order-blind; sinusoidal position vectors as one way to add order."""
    context, width = 64, 64
    positions = np.arange(context)[:, None]
    rates = 1.0 / (10000 ** (np.arange(0, width, 2) / width))
    table = np.zeros((context, width))
    table[:, 0::2] = np.sin(positions * rates)
    table[:, 1::2] = np.cos(positions * rates)
    unit = table / np.linalg.norm(table, axis=-1, keepdims=True)
    similarity = unit @ unit.T

    figure, axes = plt.subplots(1, 3, figsize=(13.5, 3.9), constrained_layout=True)
    image = axes[0].imshow(table.T, cmap="RdBu_r", aspect="auto", vmin=-1, vmax=1, origin="lower")
    axes[0].set(xlabel="position $t$", ylabel="embedding dimension $i$",
                title="Sinusoidal position table $P[t, i]$")
    figure.colorbar(image, ax=axes[0], shrink=0.85)

    image = axes[1].imshow(similarity, cmap="viridis", vmin=0, vmax=1)
    axes[1].set(xlabel="position $s$", ylabel="position $t$",
                title="Cosine similarity between position vectors")
    figure.colorbar(image, ax=axes[1], shrink=0.85)

    for reference, color in ((8, BLUE), (32, ORANGE), (56, GREEN)):
        axes[2].plot(similarity[reference], color=color, label=f"{reference}")
        axes[2].axvline(reference, color=color, linestyle=":", linewidth=0.8)
    axes[2].set(xlabel="position $s$", ylabel="cosine similarity with the reference",
                title="Similarity depends on the offset $t - s$", ylim=(0.38, 1.22))
    axes[2].legend(frameon=False, fontsize=8, loc="upper center", ncol=3, title="reference position $t$",
                   title_fontsize=8)
    for axis in axes[:2]:
        axis.spines[:].set_visible(False)
    figure.suptitle("Position information: fixed sinusoidal vectors (exercise 2). "
                    "The notebook learns its table instead.")
    save(figure, "position_encoding.png")


def warmup_cosine(step, peak, warmup_steps, decay_steps, end_value, init_value=0.0):
    """Same formula as optax.warmup_cosine_decay_schedule (exponent 1)."""
    step = np.asarray(step, dtype=float)
    warm = init_value + (peak - init_value) * step / warmup_steps
    progress = np.clip((step - warmup_steps) / (decay_steps - warmup_steps), 0.0, 1.0)
    alpha = end_value / peak
    cosine = peak * ((1 - alpha) * 0.5 * (1 + np.cos(np.pi * progress)) + alpha)
    return np.where(step < warmup_steps, warm, cosine)


def schedule_figure():
    """The schedule of the notebook's full configuration, on linear and log axes."""
    steps_total, peak, end_value = 4000, 1e-3, 1e-5
    warmup = steps_total // 20
    steps = np.arange(steps_total + 1)
    rates = warmup_cosine(steps, peak, warmup, steps_total, end_value)

    figure, (left, right) = plt.subplots(1, 2, figsize=(11, 3.6), constrained_layout=True)
    for axis in (left, right):
        axis.axvspan(0, warmup, color=ORANGE, alpha=0.15, label=f"linear warmup ({warmup} steps)")
        axis.plot(steps[1:], rates[1:], color=BLUE, label="learning rate")
        axis.set_xlabel("training step")
    left.set(ylabel="learning rate", title="Linear axis: the cosine shape")
    left.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    left.legend(frameon=False)
    right.set_yscale("log")
    right.axhline(end_value, linestyle="--", color=GRAY, label="end value $10^{-5}$")
    right.set(ylabel="learning rate (log scale)", title="Log axis: two orders of magnitude of decay")
    right.legend(frameon=False, loc="center", bbox_to_anchor=(0.5, 0.38))
    figure.suptitle("warmup_cosine_decay_schedule(0, 1e-3, warmup_steps=200, decay_steps=4000, end_value=1e-5)")
    save(figure, "lr_schedule.png")


def kv_cache_figure():
    """Counted work of naive and cached generation (operation counts, not timings)."""
    context = 256
    generated = np.arange(1, context + 1)

    # Query-key scores computed per layer and head at generation step n.
    naive_fixed = np.full_like(generated, context * context)       # full buffer every step (the notebook)
    naive_growing = generated**2                                    # recompute only the n real positions
    cached_fixed = np.full_like(generated, context)                 # one query against the whole cache
    cached_growing = generated                                      # one query against n filled slots

    figure, (left, right) = plt.subplots(1, 2, figsize=(11.5, 4.0), constrained_layout=True)
    left.plot(generated, naive_fixed, color=RED, label="naive, fixed buffer of $C$ (notebook): $C^2$")
    left.plot(generated, naive_growing, color=ORANGE, linestyle="--", label="naive, growing sequence: $n^2$")
    left.plot(generated, cached_fixed, color=BLUE, label="KV cache, $C$ slots (notebook): $C$")
    left.plot(generated, cached_growing, color=GREEN, linestyle="--", label="KV cache, filled slots only: $n$")
    left.set_yscale("log")
    left.set(xlabel="position being generated $n$", ylabel="query-key scores at this step (log scale)",
             title="Attention work per generated token")
    left.legend(frameon=False, fontsize=8, loc="lower right")

    right.plot(generated, generated * context, color=RED, label="naive: $n \\cdot C$ positions through every layer")
    right.plot(generated, generated, color=BLUE, label="KV cache: $n$ positions through every layer")
    right.set_yscale("log")
    right.set(xlabel="tokens generated so far $n$", ylabel="token positions processed in total (log scale)",
              title="Cumulative MLP and projection work")
    right.legend(frameon=False, fontsize=8, loc="lower right")
    figure.suptitle(f"Operation counts for context $C = {context}$, per layer (counts, not measured timings)")
    save(figure, "kv_cache_cost.png")


if __name__ == "__main__":
    causal_mask_figure()
    scaling_figure()
    position_figure()
    schedule_figure()
    kv_cache_figure()
    print("wrote", sorted(path.name for path in OUT.glob("*.png")))
