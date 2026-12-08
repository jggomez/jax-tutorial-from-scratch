"""Figures for 13_lora_qlora_finetuning/THEORY.md.

Run from the repository root:
    uv run python 13_lora_qlora_finetuning/figures/make_figures.py

numpy + matplotlib only. Every figure illustrates a concept with toy numbers
or with a formula; none of them is a training result of the course.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

HERE = Path(__file__).parent
NAVY, ORANGE, TEAL, GRAY, LIGHT = "#2b4c7e", "#d9822b", "#3a8f85", "#6f6f6f", "#d9d9d9"

plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 11,
})

# The 16 NF4 levels as published with the QLoRA paper's reference implementation (bitsandbytes).
NF4_LEVELS = np.array([
    -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453, -0.28444138169288635,
    -0.18477343022823334, -0.09105003625154495, 0.0, 0.07958029955625534, 0.16093020141124725,
    0.24611230194568634, 0.33791524171829224, 0.44070982933044434, 0.5626170039176941,
    0.7229568362236023, 1.0,
])
UNIFORM_LEVELS = np.linspace(-1.0, 1.0, 16)


def save(figure, name):
    figure.savefig(HERE / name, dpi=150, bbox_inches="tight")
    plt.close(figure)


def nearest(values, levels):
    return levels[np.abs(values[..., None] - levels).argmin(axis=-1)]


def low_rank_figure():
    rng = np.random.default_rng(0)
    rows, columns, rank = 12, 16, 2
    a = rng.normal(size=(rows, rank))
    b = rng.normal(size=(rank, columns))
    delta = a @ b
    full = rng.normal(size=(rows, columns))
    limit = np.abs(delta).max()

    figure = plt.figure(figsize=(12, 3.8))
    grid = figure.add_gridspec(1, 5, width_ratios=[0.35, 1.9, 2.0, 0.25, 2.3], wspace=0.35)
    axis_a = figure.add_subplot(grid[0, 0])
    axis_b = figure.add_subplot(grid[0, 1])
    axis_delta = figure.add_subplot(grid[0, 2])
    axis_spectrum = figure.add_subplot(grid[0, 4])

    for axis, matrix, title in (
        (axis_a, a, f"A\n{rows} x {rank}"),
        (axis_b, b, f"B   ({rank} x {columns})"),
        (axis_delta, delta, f"A B   ({rows} x {columns}, rank {rank})"),
    ):
        axis.imshow(matrix, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="equal")
        axis.set(xticks=[], yticks=[], title=title)
        for spine in axis.spines.values():
            spine.set_visible(True)
            spine.set_color(GRAY)

    index = np.arange(1, rows + 1)
    axis_spectrum.bar(index - 0.2, np.linalg.svd(full, compute_uv=False), width=0.4, color=LIGHT,
                      label="a full random 12 x 16 matrix")
    axis_spectrum.bar(index + 0.2, np.linalg.svd(delta, compute_uv=False), width=0.4, color=NAVY,
                      label="A B: only 2 are non-zero")
    axis_spectrum.set_xticks(index)
    axis_spectrum.set(xlabel="singular value index", ylabel="singular value", title="Singular values")
    axis_spectrum.set_ylim(0, 14.5)
    axis_spectrum.legend(frameon=False, fontsize=9, loc="upper right")
    figure.suptitle(f"{rows * rank + rank * columns} numbers in A and B describe a "
                    f"{rows * columns}-entry update", y=1.02)
    save(figure, "low_rank_update.png")


def parameter_cost_figure():
    figure, (ratio, counts) = plt.subplots(1, 2, figsize=(11.5, 3.8))
    ranks = np.array([1, 2, 4, 8, 16, 32, 64, 128])
    for (n_in, n_out), color, label in (
        ((896, 4864), NAVY, "896 x 4864 (MLP up / gate)"),
        ((896, 896), TEAL, "896 x 896"),
        ((896, 128), ORANGE, "896 x 128"),
    ):
        ratio.plot(ranks, 100 * ranks * (n_in + n_out) / (n_in * n_out), marker="o", color=color, label=label)
    ratio.axhline(100, color=GRAY, linestyle="--", linewidth=1)
    ratio.text(1, 118, "100%: as many values as the matrix itself", color=GRAY, fontsize=9)
    ratio.set_xscale("log", base=2)
    ratio.set_yscale("log")
    ratio.set_xticks(ranks, ranks)
    ratio.set(xlabel="rank r", ylabel="r (in + out) / (in x out)   [%]",
              title="Adapter size relative to the matrix it adapts")
    ratio.legend(frameon=False, fontsize=9)

    n_in, n_out = 896, 4864
    labels = ["full matrix", "rank 64", "rank 16", "rank 4"]
    values = [n_in * n_out] + [rank * (n_in + n_out) for rank in (64, 16, 4)]
    bars = counts.barh(labels, values, color=[GRAY, NAVY, NAVY, NAVY])
    counts.bar_label(bars, labels=[f"{value:,}" for value in values], padding=4, fontsize=9)
    counts.set_xscale("log")
    counts.set_xlim(1e4, 6e7)
    counts.invert_yaxis()
    counts.set(xlabel="number of values (log scale)", title="One 896 x 4864 matrix: trainable values")
    figure.tight_layout()
    save(figure, "lora_parameter_cost.png")


def nf4_levels_figure():
    figure, (density, staircase) = plt.subplots(1, 2, figsize=(11.5, 3.9))
    x = np.linspace(-1.05, 1.05, 600)
    sigma = 0.36                                    # a normal density scaled so that most mass is in [-1, 1]
    pdf = np.exp(-0.5 * (x / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))
    density.fill_between(x, pdf, color=LIGHT, label="weights in one block, divided by their largest |w|")
    density.vlines(NF4_LEVELS, 0, 0.62 * pdf.max(), color=NAVY, linewidth=1.6, label="NF4 levels (16)")
    density.vlines(UNIFORM_LEVELS, -0.16 * pdf.max(), -0.03 * pdf.max(), color=ORANGE, linewidth=1.6,
                   label="evenly spaced levels (16)")
    density.axhline(0, color=GRAY, linewidth=0.6)
    density.set(xlabel="normalised weight", yticks=[], title="Where the 16 levels are placed",
                ylim=(-0.2 * pdf.max(), 1.55 * pdf.max()))
    density.legend(frameon=False, fontsize=9, loc="upper left")
    density.spines["left"].set_visible(False)

    staircase.plot(x, x, color=LIGHT, linewidth=1, label="no quantization")
    staircase.plot(x, nearest(np.clip(x, -1, 1), UNIFORM_LEVELS), color=ORANGE, linewidth=1.3,
                   label="evenly spaced")
    staircase.plot(x, nearest(np.clip(x, -1, 1), NF4_LEVELS), color=NAVY, linewidth=1.6, label="NF4")
    staircase.set(xlabel="normalised weight", ylabel="stored value", title="Round to the nearest level")
    staircase.legend(frameon=False, fontsize=9)
    figure.tight_layout()
    save(figure, "nf4_levels.png")


def tile_size_figure():
    rng = np.random.default_rng(0)
    weights = rng.normal(scale=0.02, size=2 ** 15)
    tile_sizes = np.array([16, 32, 64, 128, 256, 512, 1024, 4096])
    errors = {"NF4": [], "evenly spaced": []}
    for tile in tile_sizes:
        tiles = weights.reshape(-1, tile)
        scale = np.abs(tiles).max(axis=1, keepdims=True)
        for name, levels in (("NF4", NF4_LEVELS), ("evenly spaced", UNIFORM_LEVELS)):
            restored = nearest(tiles / scale, levels) * scale
            errors[name].append(np.sqrt(np.mean((restored - tiles) ** 2)) / weights.std())

    figure, (error_axis, bits_axis) = plt.subplots(1, 2, figsize=(11.5, 3.7))
    error_axis.plot(tile_sizes, errors["evenly spaced"], marker="o", color=ORANGE, label="evenly spaced, 4 bits")
    error_axis.plot(tile_sizes, errors["NF4"], marker="o", color=NAVY, label="NF4, 4 bits")
    error_axis.set_xscale("log", base=2)
    error_axis.set_xticks(tile_sizes, tile_sizes)
    error_axis.set_ylim(0, None)
    error_axis.set(xlabel="weights per scale (tile size)", ylabel="RMS error / std of the weights",
                   title="Rounding error on synthetic normal weights")
    error_axis.legend(frameon=False, fontsize=9)

    bits_axis.plot(tile_sizes, 4 + 16 / tile_sizes, marker="o", color=TEAL)
    bits_axis.axhline(4, color=GRAY, linestyle="--", linewidth=1)
    bits_axis.text(tile_sizes[-1], 4.03, "4 bits: codes only", ha="right", color=GRAY, fontsize=9)
    bits_axis.set_xscale("log", base=2)
    bits_axis.set_xticks(tile_sizes, tile_sizes)
    bits_axis.set(xlabel="weights per scale (tile size)", ylabel="bits per weight, codes + scales",
                  title="Cost of the scales (assuming one 16-bit scale per tile)")
    figure.tight_layout()
    save(figure, "nf4_tile_size.png")


def completion_mask_figure():
    tokens = ["<|im_start|>", "system ...", "<|im_end|>", "<|im_start|>", "user ...", "<|im_end|>",
              "<|im_start|>", "assistant", "\\n", '{"item"', ': "latte"', ", ...", "}", "<|im_end|>",
              "pad", "pad", "pad"]
    count = len(tokens)
    prompt_length, total_length = 9, 14
    position = np.arange(count)
    input_mask = position < total_length
    completion_mask = (position >= prompt_length) & (position < total_length)
    loss_weight = np.append(completion_mask[1:], False)          # position t predicts token t + 1

    rows = (
        ("input_mask", input_mask, GRAY),
        ("completion_mask", completion_mask, TEAL),
        ("loss weight at t\n(predicts token t + 1)", loss_weight, NAVY),
    )
    pitch = 1.5
    figure, axis = plt.subplots(figsize=(12, 4.6))
    for row, (_, mask, color) in enumerate(rows):
        for column in range(count):
            axis.add_patch(Rectangle((column, -pitch * row), 0.94, 0.8,
                                     facecolor=color if mask[column] else "#f1f1f1", edgecolor="white"))
            axis.text(column + 0.47, -pitch * row + 0.4, "1" if mask[column] else "0", ha="center", va="center",
                      color="white" if mask[column] else GRAY, fontsize=9)
    for column, token in enumerate(tokens):
        axis.text(column + 0.47, 1.0, token, rotation=55, ha="left", va="bottom", fontsize=9,
                  color=GRAY if token == "pad" else "black")
        axis.text(column + 0.47, -2 * pitch - 0.35, str(column), ha="center", va="center", fontsize=8, color=GRAY)
    axis.text(-0.2, -2 * pitch - 0.35, "position t", ha="right", va="center", fontsize=9, color=GRAY)
    for row, (label, _, _) in enumerate(rows):
        axis.text(-0.2, -pitch * row + 0.4, label, ha="right", va="center", fontsize=9)
    for column in range(prompt_length, total_length):
        axis.annotate("", xy=(column - 0.53, -2 * pitch + 0.84), xytext=(column + 0.47, -pitch - 0.04),
                      arrowprops={"arrowstyle": "->", "color": ORANGE, "linewidth": 1.3})
    axis.text(prompt_length + 2.0, -2 * pitch - 1.0,
              "shift by one: the last prompt position is the one that predicts the first answer token",
              color=ORANGE, fontsize=9, ha="center")
    axis.set_xlim(-3.6, count + 1.2)
    axis.set_ylim(-2 * pitch - 1.3, 2.9)
    axis.axis("off")
    axis.set_title("Which positions enter the completion-masked loss (schematic tokens)", pad=4)
    save(figure, "completion_mask.png")


if __name__ == "__main__":
    low_rank_figure()
    parameter_cost_figure()
    nf4_levels_figure()
    tile_size_figure()
    completion_mask_figure()
    print("wrote", sorted(path.name for path in HERE.glob("*.png")))
