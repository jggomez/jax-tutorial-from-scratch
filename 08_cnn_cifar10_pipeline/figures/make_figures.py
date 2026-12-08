"""Regenerate the concept figures of THEORY.md for lab 08.

Run from the repository root:
    uv run python 08_cnn_cifar10_pipeline/figures/make_figures.py

numpy and matplotlib only. Every figure illustrates a concept on synthetic
data; none of them is a training result of the course.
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
    "legend.frameon": False,
})


def save(figure, name):
    figure.savefig(OUT / name, dpi=150, bbox_inches="tight")
    plt.close(figure)


def synthetic_image(size=32):
    """A grey-scale test image: a bright disc and a dark bar on a gradient."""
    ys, xs = np.mgrid[0:size, 0:size]
    image = 0.25 + 0.25 * xs / size
    image[(ys - 12) ** 2 + (xs - 11) ** 2 < 49] = 0.95
    image[20:27, 15:29] = 0.05
    return image.astype(np.float32)


def convolve_same(image, kernel, stride):
    """3x3 cross-correlation with SAME zero padding, as a convolution layer computes it."""
    size = image.shape[0]
    out_size = -(-size // stride)                             # ceil(size / stride)
    total = max((out_size - 1) * stride + 3 - size, 0)
    before = total // 2
    padded = np.pad(image, ((before, total - before), (before, total - before)))
    out = np.zeros((out_size, out_size), np.float32)
    for row in range(out_size):
        for column in range(out_size):
            patch = padded[row * stride : row * stride + 3, column * stride : column * stride + 3]
            out[row, column] = (patch * kernel).sum()
    return out


def convolution():
    image = synthetic_image()
    kernel = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], np.float32)   # horizontal-gradient filter
    stride1 = convolve_same(image, kernel, 1)
    stride2 = convolve_same(image, kernel, 2)

    figure, axes = plt.subplots(1, 4, figsize=(11.5, 3.2), gridspec_kw={"width_ratios": [1, 0.55, 1, 1]})
    axes[0].imshow(image, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("input, 32 x 32, 1 channel")
    axes[1].imshow(kernel, cmap="coolwarm", vmin=-2, vmax=2)
    for (row, column), value in np.ndenumerate(kernel):
        axes[1].text(column, row, f"{value:+.0f}", ha="center", va="center", fontsize=11)
    axes[1].set_title("3 x 3 kernel")
    limit = np.abs(stride1).max()
    axes[2].imshow(stride1, cmap="coolwarm", vmin=-limit, vmax=limit)
    axes[2].set_title(f"stride 1, SAME: {stride1.shape[0]} x {stride1.shape[1]}")
    axes[3].imshow(stride2, cmap="coolwarm", vmin=-limit, vmax=limit)
    axes[3].set_title(f"stride 2, SAME: {stride2.shape[0]} x {stride2.shape[1]}")
    for axis in axes:
        axis.set_xticks([])
        axis.set_yticks([])
    figure.suptitle("One convolution filter slid over an image (synthetic example)", y=1.03)
    save(figure, "convolution.png")


def batchnorm_running_average():
    rng = np.random.default_rng(0)
    steps = 400
    true_mean = 1.5
    batch_means = true_mean + 0.15 * rng.standard_normal(steps)

    figure, axis = plt.subplots(figsize=(7.5, 3.8))
    axis.plot(np.arange(1, steps + 1), batch_means, color=GRAY, linewidth=0.6, alpha=0.6,
              label="mean of each batch (noisy)")
    for momentum, colour in ((0.9, BLUE), (0.99, ORANGE)):
        running, track = 0.0, []
        for value in batch_means:
            running = momentum * running + (1.0 - momentum) * value
            track.append(running)
        axis.plot(np.arange(1, steps + 1), track, color=colour, linewidth=1.8,
                  label=f"running mean, momentum {momentum}")
        axis.plot(np.arange(1, steps + 1), true_mean * (1 - momentum ** np.arange(1, steps + 1)),
                  color=colour, linewidth=0.8, linestyle=":")
    axis.axhline(true_mean, color="black", linestyle="--", linewidth=0.8, label="true mean of the activations")
    axis.set(xlabel="training step", ylabel="value of one channel's statistic",
             title="Batch-norm running mean, started at 0 (dotted: expected value)")
    axis.grid(alpha=0.25)
    axis.legend(loc="lower right")
    save(figure, "batchnorm_running_average.png")


def lr_schedule():
    """Warmup plus cosine decay with the constants of the notebook's full-size configuration."""
    steps_per_epoch, epochs, peak = 390, 8, 2e-3          # 50,000 // 128 batches, 8 epochs
    total = steps_per_epoch * epochs
    warmup = max(1, total // 20)
    step = np.arange(total + 1)
    cosine = 0.5 * peak * (1 + np.cos(np.pi * (step - warmup) / (total - warmup)))
    rate = np.where(step < warmup, peak * step / warmup, cosine)

    figure, axis = plt.subplots(figsize=(7.5, 3.6))
    axis.plot(step, rate, color=BLUE, linewidth=1.8)
    axis.axvspan(0, warmup, color=ORANGE, alpha=0.15, label=f"linear warmup, {warmup} steps")
    for boundary in range(steps_per_epoch, total, steps_per_epoch):
        axis.axvline(boundary, color=GRAY, linewidth=0.5, linestyle=":")
    half = warmup + (total - warmup) // 2
    axis.plot([half], [rate[half]], "o", color=RED)
    axis.annotate(f"halfway through the decay:\nhalf of the peak, {rate[half]:.1e}", (half, rate[half]),
                  textcoords="offset points", xytext=(12, 8), fontsize=9)
    axis.set(xlabel=f"training step (dotted lines: epoch boundaries, {steps_per_epoch} steps each)",
             ylabel="learning rate", title="Linear warmup followed by cosine decay to zero")
    axis.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    axis.grid(alpha=0.25)
    axis.legend(loc="upper right")
    save(figure, "lr_schedule.png")


def augmentation():
    image = synthetic_image()
    padded = np.pad(image, 4, mode="reflect")
    top, left = 7, 1
    crop = padded[top : top + 32, left : left + 32]
    flipped = crop[:, ::-1]

    figure, axes = plt.subplots(1, 4, figsize=(11.5, 3.3))
    axes[0].imshow(image, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("original, 32 x 32")
    axes[1].imshow(padded, cmap="gray", vmin=0, vmax=1)
    axes[1].add_patch(plt.Rectangle((3.5, 3.5), 32, 32, fill=False, edgecolor=GREEN, linewidth=1.2, linestyle="--"))
    axes[1].add_patch(plt.Rectangle((left - 0.5, top - 0.5), 32, 32, fill=False, edgecolor=ORANGE, linewidth=2))
    axes[1].set_title("reflect-padded, 40 x 40")
    axes[1].set_xlabel("dashed: original, solid: crop")
    axes[2].imshow(crop, cmap="gray", vmin=0, vmax=1)
    axes[2].set_title("random 32 x 32 crop")
    axes[2].set_xlabel(f"offset (top, left) = ({top}, {left})")
    axes[3].imshow(flipped, cmap="gray", vmin=0, vmax=1)
    axes[3].set_title("horizontal flip")
    axes[3].set_xlabel("applied with probability 0.5")
    for axis in axes:
        axis.set_xticks([])
        axis.set_yticks([])
    figure.suptitle("Pad, crop and flip on a synthetic image", y=1.04)
    save(figure, "augmentation.png")


if __name__ == "__main__":
    convolution()
    batchnorm_running_average()
    lr_schedule()
    augmentation()
    print("wrote", sorted(path.name for path in OUT.glob("*.png")))
