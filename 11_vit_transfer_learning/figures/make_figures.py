"""Figures for 11 · Transfer learning with a Vision Transformer (THEORY.md).

Run from the repository root:

    uv run python 11_vit_transfer_learning/figures/make_figures.py

numpy + matplotlib only. Every figure illustrates a concept; none of them is a
training result of the course, and no model or dataset is loaded.
"""

from math import erf
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

OUT = Path(__file__).parent
BLUE, ORANGE, GREEN, GRAY, RED = "#2f6f9f", "#d9822b", "#4c9a6a", "#7a7a7a", "#b5403a"
LIGHT = "#e3e6ea"

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def save(figure, name):
    figure.savefig(OUT / name, dpi=150, bbox_inches="tight")
    plt.close(figure)


def synthetic_image(size=224):
    """A smooth synthetic picture: a leaf-like blob with spots. Not a dataset image."""
    rng = np.random.default_rng(0)
    y, x = np.mgrid[0:size, 0:size] / size
    leaf = np.exp(-(((x - 0.5) / 0.32) ** 2 + ((y - 0.52) / 0.42) ** 2) ** 2)
    image = np.stack([0.25 + 0.2 * x, 0.35 + 0.45 * leaf, 0.2 + 0.15 * y], axis=-1)
    for _ in range(14):
        cx, cy, radius = rng.uniform(0.3, 0.7), rng.uniform(0.25, 0.8), rng.uniform(0.012, 0.03)
        spot = np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / radius**2)[..., None]
        image = image * (1 - spot) + spot * np.array([0.55, 0.35, 0.15])
    return np.clip(image, 0, 1)


def patch_figure():
    """An image cut into 16 x 16 patches and laid out as a token sequence."""
    size, patch = 224, 16
    grid = size // patch
    image = synthetic_image(size)
    patches = image.reshape(grid, patch, grid, patch, 3).transpose(0, 2, 1, 3, 4).reshape(-1, patch, patch, 3)

    shown, first_row, first_column = 6, 7, 4
    first = first_row * grid + first_column                    # row-major index of the first patch shown

    figure = plt.figure(figsize=(12, 4.6), constrained_layout=True)
    left, right = figure.subfigures(1, 2, width_ratios=[1, 1.75])

    axis = left.subplots()
    axis.imshow(image)
    for line in range(0, size + 1, patch):
        axis.axhline(line - 0.5, color="white", linewidth=0.5)
        axis.axvline(line - 0.5, color="white", linewidth=0.5)
    axis.add_patch(Rectangle((first_column * patch - 0.5, first_row * patch - 0.5), shown * patch, patch,
                             fill=False, edgecolor=RED, linewidth=2))
    axis.set_xticks(np.arange(0, size + 1, 32))
    axis.set_yticks(np.arange(0, size + 1, 32))
    axis.set(xlabel="pixel column", ylabel="pixel row",
             title="224 x 224 image, 14 x 14 = 196 patches of 16 x 16")

    axes = right.subplots(2, shown + 2, gridspec_kw={"height_ratios": [1, 1.5]})
    labels = ["[CLS]"] + [f"patch {first + index}" for index in range(shown)] + ["..."]
    rng = np.random.default_rng(1)
    for column in range(shown + 2):
        top, bottom = axes[0, column], axes[1, column]
        top.set_xticks([])
        top.set_yticks([])
        top.set_box_aspect(1)
        if column == 0:
            top.set_facecolor(LIGHT)
            top.text(0.5, 0.5, "learned\nvector", ha="center", va="center", fontsize=8, transform=top.transAxes)
        elif column <= shown:
            top.imshow(patches[first + column - 1], interpolation="nearest")
        else:
            top.set_facecolor("white")
            top.text(0.5, 0.5, "...", ha="center", va="center", fontsize=16, transform=top.transAxes)
            top.spines[:].set_visible(False)
        top.set_title(labels[column], fontsize=8)

        # A token vector is drawn as a column of coloured cells (illustrative values).
        if column <= shown:
            vector = rng.normal(size=(12, 1))
            bottom.imshow(vector, cmap="RdBu_r", vmin=-2.5, vmax=2.5, aspect="auto")
            bottom.set_xticks([])
            bottom.set_yticks([])
            bottom.set_xlabel(f"token {column and first + column}", fontsize=8)
        else:
            bottom.axis("off")
    axes[1, 0].set_ylabel("width $D$ (768 in ViT-B)", fontsize=8)
    right.suptitle("Each patch of 16 x 16 x 3 = 768 numbers is projected to one vector.\n"
                   "Patches are numbered row by row; [CLS] is token 0, so patch $p$ is token $p + 1$",
                   fontsize=10)
    save(figure, "patch_embedding.png")


def gelu_figure():
    """Exact GELU against the tanh approximation that jax.nn.gelu uses by default."""
    x = np.linspace(-4, 4, 801)
    exact = 0.5 * x * (1 + np.vectorize(erf)(x / np.sqrt(2)))
    approximate = 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x**3)))
    relu = np.maximum(x, 0)

    figure, (left, right) = plt.subplots(1, 2, figsize=(11, 3.7), constrained_layout=True)
    left.plot(x, relu, color=GRAY, linestyle=":", label="ReLU")
    left.plot(x, exact, color=BLUE, label="GELU, exact: $x\\,\\Phi(x)$")
    left.plot(x, approximate, color=ORANGE, linestyle="--", label="GELU, tanh approximation")
    left.set(xlabel="$x$", ylabel="activation", title="The two GELU curves overlap at this scale")
    left.legend(frameon=False)

    right.plot(x, approximate - exact, color=RED)
    right.axhline(0, color=GRAY, linewidth=0.8)
    right.set(xlabel="$x$", ylabel="tanh approximation minus exact",
              title="The difference per activation is below $5 \\times 10^{-4}$")
    right.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    figure.suptitle("GELU: approximate=False reproduces the PyTorch reference; the default (True) does not")
    save(figure, "gelu_exact_vs_tanh.png")


def transpose_figure():
    """A forgotten transpose on a square layer: no error raised, output wrong by order 1."""
    rng = np.random.default_rng(2)
    widths = [16, 64, 192, 768]
    correct, wrong = [], []
    for width in widths:
        torch_weight = rng.normal(size=(width, width)) / np.sqrt(width)       # PyTorch layout (out, in)
        x = rng.normal(size=(8, width))
        reference = x @ torch_weight.T                                         # float64 reference
        x32, w32 = x.astype(np.float32), torch_weight.astype(np.float32)
        scale = np.abs(reference).max()
        correct.append(np.abs(x32 @ w32.T - reference).max() / scale)          # kernel = weight.T
        wrong.append(np.abs(x32 @ w32 - reference).max() / scale)              # kernel = weight (bug)

    figure, (left, right) = plt.subplots(1, 2, figsize=(11.5, 3.8), constrained_layout=True,
                                         gridspec_kw={"width_ratios": [1, 1.25]})
    small = np.arange(1, 7).reshape(2, 3)
    left.axis("off")
    left.set_title("Same numbers, two layouts (out = 2, in = 3)")
    for (origin_x, matrix, label) in ((0.02, small, "PyTorch weight\n(out, in) = (2, 3)"),
                                      (0.58, small.T, "Flax kernel\n(in, out) = (3, 2)")):
        rows, columns = matrix.shape
        cell = 0.12
        for row in range(rows):
            for column in range(columns):
                left.add_patch(Rectangle((origin_x + column * cell, 0.62 - row * cell), cell, cell,
                                         facecolor=LIGHT, edgecolor="white", transform=left.transAxes))
                left.text(origin_x + (column + 0.5) * cell, 0.62 - (row - 0.5) * cell, str(matrix[row, column]),
                          ha="center", va="center", transform=left.transAxes)
        left.text(origin_x + columns * cell / 2, 0.88, label, ha="center", va="bottom", transform=left.transAxes)
    left.annotate("", xy=(0.56, 0.6), xytext=(0.41, 0.6), xycoords="axes fraction",
                  arrowprops={"arrowstyle": "->", "color": GRAY})
    left.text(0.485, 0.64, ".T", ha="center", color=GRAY, transform=left.transAxes)
    left.text(0.5, 0.08, "y = x @ kernel + bias    (Flax)\ny = x @ weight.T + bias  (PyTorch)",
              ha="center", va="bottom", family="monospace", fontsize=9, transform=left.transAxes)

    positions = np.arange(len(widths))
    bar = 0.38
    right.bar(positions - bar / 2, correct, bar, color=BLUE, label="kernel = weight.T (correct)")
    right.bar(positions + bar / 2, wrong, bar, color=RED, label="kernel = weight (transpose forgotten)")
    right.set_yscale("log")
    right.set_ylim(1e-8, 30)
    right.set_xticks(positions, [f"{width} x {width}" for width in widths])
    right.set(xlabel="square linear layer", ylabel="max output error / max output (log scale)",
              title="Square shapes hide the bug from every shape check")
    right.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=8)
    figure.suptitle("Converting a PyTorch linear weight: float32 rounding when right, order 1 when wrong")
    save(figure, "transpose_trap.png")


def lora_figure():
    """Parameter count of a LoRA update and the spectrum of a rank-r matrix."""
    width = 768
    ranks = np.array([1, 2, 4, 8, 16, 32, 64, 128, 256, 384, 768])
    lora_parameters = 2 * width * ranks

    rng = np.random.default_rng(4)
    rank = 8
    a = rng.normal(size=(width, rank)) / np.sqrt(rank)
    b = rng.normal(size=(rank, width)) * 0.02
    low_rank_values = np.linalg.svd(a @ b, compute_uv=False)
    full_values = np.linalg.svd(rng.normal(size=(width, width)) * 0.02, compute_uv=False)

    figure, (left, right) = plt.subplots(1, 2, figsize=(11.5, 3.9), constrained_layout=True)
    left.plot(ranks, lora_parameters, marker="o", color=BLUE, label="LoRA: $2 \\cdot d \\cdot r$")
    left.axhline(width * width, linestyle="--", color=GRAY, label="full matrix: $d^2$ = 589,824")
    left.scatter([8], [2 * width * 8], color=ORANGE, zorder=3, s=60, label="notebook: $r = 8$ (12,288)")
    left.axvline(width / 2, linestyle=":", color=RED, linewidth=0.9)
    left.text(width / 2 * 0.9, 3e3, "break-even\n$r = d/2$", ha="right", color=RED, fontsize=8)
    left.set_xscale("log", base=2)
    left.set_yscale("log")
    left.set(xlabel="rank $r$", ylabel="trainable parameters per adapted matrix (log scale)",
             title="A 768 x 768 projection: LoRA against the full matrix", ylim=(1e3, 3e7))
    left.legend(frameon=False, fontsize=8, loc="upper left")

    index = np.arange(1, 41)
    right.semilogy(index, np.maximum(low_rank_values[:40], 1e-17), marker="o", markersize=3.5, color=BLUE,
                   label="$\\Delta W = AB$ with $r = 8$")
    right.semilogy(index, full_values[:40], marker="s", markersize=3, color=GRAY,
                   label="unconstrained random 768 x 768 matrix")
    right.axvline(rank + 0.5, linestyle=":", color=RED, linewidth=0.9)
    right.set(xlabel="singular value index", ylabel="singular value (log scale)",
              title="$AB$ has at most $r$ non-zero singular values")
    right.legend(frameon=False, fontsize=8, loc="center right")
    figure.suptitle("What rank 8 buys and what it restricts (random matrices, for illustration)")
    save(figure, "lora_low_rank.png")


def vit_parameter_counts(width=768, layers=12, mlp_width=3072, patch=16, tokens=197, classes=3, rank=8):
    """Parameter counts derived from the layer shapes of ViT-B/16 as the notebook builds it."""
    patch_embed = patch * patch * 3 * width + width
    block = 2 * (2 * width) + 4 * (width * width + width) + (width * mlp_width + mlp_width) + (mlp_width * width + width)
    backbone = patch_embed + width + tokens * width + layers * block + 2 * width
    head = width * classes + classes
    lora = layers * 2 * (width * rank + rank * width)
    return backbone, head, lora


def strategy_figure():
    """Which parts are trained by each strategy, and how many parameters that is."""
    backbone, head, lora = vit_parameter_counts()
    assert (backbone, head, lora) == (85_798_656, 2_307, 294_912)

    rows = ["patch embedding,\n[CLS], positions", "12 blocks:\nquery / value", "12 blocks:\nkey, out, MLP, norms",
            "final LayerNorm", "head (new)"]
    strategies = ["linear probe", "full fine-tuning", "LoRA (rank 8)"]
    # 0 frozen, 1 trained, 2 frozen with a trained low-rank side path
    state = np.array([[0, 1, 0], [0, 1, 2], [0, 1, 0], [0, 1, 0], [1, 1, 1]])
    colors = {0: LIGHT, 1: BLUE, 2: ORANGE}
    names = {0: "frozen", 1: "trained", 2: "frozen + LoRA"}

    figure, (left, right) = plt.subplots(1, 2, figsize=(12, 4.2), constrained_layout=True,
                                         gridspec_kw={"width_ratios": [1.25, 1]})
    for row in range(len(rows)):
        for column in range(len(strategies)):
            value = state[row, column]
            left.add_patch(Rectangle((column, len(rows) - 1 - row), 0.94, 0.9, facecolor=colors[value], edgecolor="white"))
            left.text(column + 0.47, len(rows) - 1 - row + 0.45, names[value], ha="center", va="center",
                      color="white" if value else "#444444", fontsize=9)
    left.set_xlim(0, 3)
    left.set_ylim(0, len(rows))
    left.set_xticks(np.arange(3) + 0.47, strategies)
    left.set_yticks(len(rows) - 1 - np.arange(len(rows)) + 0.45, rows, fontsize=8)
    left.tick_params(length=0)
    left.spines[:].set_visible(False)
    left.xaxis.tick_top()
    left.set_title("What each strategy trains (data flows from top to bottom)", pad=28)

    counts = [head, backbone + head, lora + head]
    bars = right.bar(["linear\nprobe", "full\nfine-tuning", "LoRA\n(rank 8)"], counts, color=[GRAY, BLUE, ORANGE])
    total = backbone + head
    right.bar_label(bars, labels=[f"{count:,}\n({100 * count / total:.3g}%)" for count in counts], fontsize=8)
    right.set_yscale("log")
    right.set_ylim(1e2, 5e9)
    right.set(ylabel="trained parameters (log scale)",
              title="Counts from the layer shapes of ViT-B/16, 3 classes")
    figure.suptitle("Three filters over the same model (parameter arithmetic, not a training result)")
    save(figure, "finetuning_strategies.png")


if __name__ == "__main__":
    patch_figure()
    gelu_figure()
    transpose_figure()
    lora_figure()
    strategy_figure()
    print("wrote", sorted(path.name for path in OUT.glob("*.png")))
