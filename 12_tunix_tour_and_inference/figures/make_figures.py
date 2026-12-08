"""Figures for 12_tunix_tour_and_inference/THEORY.md.

Run from the repository root:
    uv run python 12_tunix_tour_and_inference/figures/make_figures.py

numpy + matplotlib only. Every figure illustrates a concept with toy numbers;
none of them is an output of the course's model.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

HERE = Path(__file__).parent
NAVY, ORANGE, TEAL, GRAY, LIGHT = "#2b4c7e", "#d9822b", "#3a8f85", "#6f6f6f", "#d9d9d9"

plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 11,
})


def save(figure, name):
    figure.savefig(HERE / name, dpi=150, bbox_inches="tight")
    plt.close(figure)


def softmax(logits):
    shifted = logits - logits.max()
    exp = np.exp(shifted)
    return exp / exp.sum()


def temperature_figure():
    logits = np.array([4.0, 3.2, 2.5, 1.5, 1.0, 0.4, 0.0, -0.5, -1.0, -1.6])
    figure, (bars, curve) = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={"width_ratios": [1.5, 1]})

    positions = np.arange(len(logits))
    for offset, temperature, color in ((-0.27, 0.5, NAVY), (0.0, 1.0, TEAL), (0.27, 1.5, ORANGE)):
        bars.bar(positions + offset, softmax(logits / temperature), width=0.27, color=color,
                 label=f"T = {temperature}")
    bars.set_xticks(positions, [f"t{index}" for index in positions])
    bars.set(xlabel="token (sorted by logit)", ylabel="probability",
             title="The same ten logits at three temperatures")
    bars.legend(frameon=False)

    temperatures = np.linspace(0.05, 3.0, 200)
    entropies = []
    for temperature in temperatures:
        p = softmax(logits / temperature)
        entropies.append(-(p * np.log(p + 1e-30)).sum())
    curve.plot(temperatures, entropies, color=NAVY)
    curve.axhline(np.log(len(logits)), color=GRAY, linestyle="--", linewidth=1)
    curve.text(2.95, np.log(len(logits)) - 0.05, "uniform: ln 10", ha="right", va="top", color=GRAY, fontsize=9)
    for temperature, color in ((0.5, NAVY), (1.0, TEAL), (1.5, ORANGE)):
        p = softmax(logits / temperature)
        curve.plot([temperature], [-(p * np.log(p)).sum()], "o", color=color)
    curve.set(xlabel="temperature T", ylabel="entropy (nats)", title="Entropy of softmax(z / T)", ylim=(0, 2.5))
    figure.tight_layout()
    save(figure, "temperature_softmax.png")


def truncation_figure():
    p = np.array([0.38, 0.22, 0.14, 0.09, 0.06, 0.04, 0.03, 0.02, 0.01, 0.01])
    positions = np.arange(len(p))
    k = 3
    top_p = 0.8
    keep_k = positions < k
    cumulative = np.cumsum(p)
    nucleus_size = int(np.searchsorted(cumulative, top_p) + 1)       # smallest prefix with mass >= top_p
    keep_p = positions < nucleus_size

    figure, axes = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True)
    axes[0].bar(positions, p, color=NAVY)
    axes[0].plot(positions, cumulative, color=ORANGE, marker=".", label="cumulative probability")
    axes[0].axhline(top_p, color=GRAY, linestyle="--", linewidth=1)
    axes[0].text(9.4, top_p + 0.02, "0.8", color=GRAY, ha="right", fontsize=9)
    axes[0].set(title="Full distribution", ylabel="probability")
    axes[0].legend(frameon=False, loc="center right", fontsize=9)

    for axis, keep, title in (
        (axes[1], keep_k, f"top-k, k = {k}"),
        (axes[2], keep_p, f"top-p, p = {top_p} (keeps {nucleus_size} tokens)"),
    ):
        renormalised = np.where(keep, p, 0.0) / p[keep].sum()
        axis.bar(positions, p, color=LIGHT, label="before")
        axis.bar(positions[keep], renormalised[keep], color=TEAL, width=0.5, label="after renormalising")
        axis.set_title(title)
        axis.legend(frameon=False, fontsize=9)
    for axis in axes:
        axis.set_xticks(positions, [f"t{index}" for index in positions])
        axis.set_xlabel("token (sorted by probability)")
        axis.set_ylim(0, 1.08)
    figure.tight_layout()
    save(figure, "topk_topp_truncation.png")


def mask_figure():
    length, padding = 7, 2
    valid = np.arange(length) >= padding                                # left padding: first two are pad
    causal = np.tril(np.ones((length, length), bool))
    columns = np.broadcast_to(valid[None, :], (length, length))
    combined = causal & columns
    labels = ["pad"] * padding + [f"x{index}" for index in range(1, length - padding + 1)]
    colormap = ListedColormap(["#f1f1f1", NAVY])

    figure, axes = plt.subplots(1, 3, figsize=(11.5, 4.1))
    for axis, matrix, title in (
        (axes[0], causal, "Causal: key j <= query i"),
        (axes[1], columns, "Padding: key j is a real token"),
        (axes[2], combined, "attention_mask = causal AND padding"),
    ):
        axis.imshow(matrix, cmap=colormap, vmin=0, vmax=1)
        axis.set_xticks(range(length), labels, fontsize=9)
        axis.set_yticks(range(length), labels, fontsize=9)
        axis.set_xticks(np.arange(-0.5, length), minor=True)
        axis.set_yticks(np.arange(-0.5, length), minor=True)
        axis.grid(which="minor", color="white", linewidth=1.5)
        axis.tick_params(which="both", length=0)
        axis.set_xlabel("key position j (attended to)")
        axis.set_title(title)
        for spine in axis.spines.values():
            spine.set_visible(False)
    axes[0].set_ylabel("query position i (attending)")
    figure.suptitle("One row of a [batch, length, length] attention mask; dark = may attend", y=1.0)
    figure.tight_layout()
    save(figure, "causal_padding_mask.png")


def kv_cache_figure():
    figure, (work, memory) = plt.subplots(1, 2, figsize=(11, 3.7))

    prompt = 32
    new_tokens = np.arange(1, 129)
    without_cache = np.cumsum(prompt + new_tokens - 1)                  # step t re-reads the whole prefix
    with_cache = prompt + new_tokens - 1                                # the prompt once, then one token per step
    work.plot(new_tokens, without_cache, color=ORANGE, label="no cache: full pass per step")
    work.plot(new_tokens, with_cache, color=NAVY, label="KV cache: one new token per step")
    work.set_yscale("log")
    work.set(xlabel="generated tokens n (prompt of 32 tokens)", ylabel="token positions run through the layers",
             title="Work to generate n tokens")
    work.legend(frameon=False, fontsize=9)

    cache_sizes = np.array([128, 256, 512, 1024, 2048])
    layers, head_dim = 24, 64
    for kv_heads, color, label in ((14, ORANGE, "14 key/value heads (no grouping)"),
                                   (2, NAVY, "2 key/value heads (grouped-query)")):
        values = 2 * layers * kv_heads * head_dim * cache_sizes / 1e6
        memory.plot(cache_sizes, values, marker="o", color=color, label=label)
    memory.set_xscale("log", base=2)
    memory.set_xticks(cache_sizes, cache_sizes)
    memory.set(xlabel="cache_size (tokens)", ylabel="cached numbers per batch row (millions)",
               title="Cache size = 2 x layers x kv heads x head_dim x cache_size")
    memory.legend(frameon=False, fontsize=9)
    figure.tight_layout()
    save(figure, "kv_cache_cost.png")


def rope_figure():
    figure = plt.figure(figsize=(11, 3.9))
    circle = figure.add_subplot(1, 2, 1)
    waves = figure.add_subplot(1, 2, 2)

    theta = 0.45
    angles = np.linspace(0, 2 * np.pi, 200)
    circle.plot(np.cos(angles), np.sin(angles), color=LIGHT)
    shades = plt.cm.Blues(np.linspace(0.35, 0.95, 6))
    for position in range(6):
        angle = 0.3 + position * theta
        circle.annotate("", xy=(np.cos(angle), np.sin(angle)), xytext=(0, 0),
                        arrowprops={"arrowstyle": "->", "color": shades[position], "linewidth": 1.8})
        circle.text(1.14 * np.cos(angle), 1.14 * np.sin(angle), f"m={position}", ha="center", va="center",
                    fontsize=9)
    circle.set_aspect("equal")
    circle.set(xlim=(-1.35, 1.35), ylim=(-1.35, 1.35), xticks=[], yticks=[],
               title="One pair of coordinates, rotated by m x theta")
    for spine in circle.spines.values():
        spine.set_visible(False)

    head_dim = 64
    pair = np.arange(head_dim // 2)
    for base, color in ((10_000, GRAY), (1_000_000, NAVY)):
        frequency = base ** (-2.0 * pair / head_dim)
        waves.plot(pair, 2 * np.pi / frequency, color=color, marker=".", label=f"base = {base:,}")
    waves.set_yscale("log")
    waves.set(xlabel="coordinate pair index i (head_dim = 64, 32 pairs)",
              ylabel="wavelength 2 pi / theta_i (tokens)", title="Each pair rotates at its own speed")
    waves.legend(frameon=False)
    figure.tight_layout()
    save(figure, "rotary_positions.png")


if __name__ == "__main__":
    temperature_figure()
    truncation_figure()
    mask_figure()
    kv_cache_figure()
    rope_figure()
    print("wrote", sorted(path.name for path in HERE.glob("*.png")))
