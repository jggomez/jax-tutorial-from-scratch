"""Regenerate the concept figures of THEORY.md for lab 09.

Run from the repository root:
    uv run python 09_char_lstm_text_generator/figures/make_figures.py

numpy and matplotlib only. The distributions are synthetic; none of the
figures is a training result of the course.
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

# Synthetic next-character logits used by the sampling figures.
CHARS = ["e", "a", "o", "r", "l", "i", "u", "h", "t", "s", "y", "'"]
LOGITS = np.array([3.2, 2.6, 2.3, 1.5, 1.1, 0.8, 0.3, 0.0, -0.4, -0.9, -1.5, -2.2])


def save(figure, name):
    figure.savefig(OUT / name, dpi=150, bbox_inches="tight")
    plt.close(figure)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def softmax(x):
    x = x - x.max()
    e = np.exp(x)
    return e / e.sum()


def gates():
    x = np.linspace(-6, 6, 400)
    figure, (left, right) = plt.subplots(1, 2, figsize=(10, 3.6))
    left.plot(x, sigmoid(x), color=BLUE, label="sigmoid: gates i, f, o in (0, 1)")
    left.plot(x, np.tanh(x), color=ORANGE, label="tanh: candidate g and output in (-1, 1)")
    left.axhline(0, color=GRAY, linewidth=0.6)
    left.set(xlabel="pre-activation", ylabel="value", title="The two squashing functions of an LSTM")
    left.legend(loc="upper left", fontsize=9)
    left.set_ylim(-1.1, 1.6)

    right.plot(x, sigmoid(x), color=GRAY, linestyle="--", label="sigmoid(a)")
    right.plot(x, sigmoid(x + 1.0), color=BLUE, label="sigmoid(a + 1): the hand-written cell")
    for offset, colour in ((0.0, GRAY), (1.0, BLUE)):
        right.plot([0], [sigmoid(offset)], "o", color=colour)
        right.annotate(f"{sigmoid(offset):.3f}", (0, sigmoid(offset)), textcoords="offset points",
                       xytext=(-38 if offset else 8, 4 if offset else -14), fontsize=9, color=colour)
    right.axvline(0, color=GRAY, linewidth=0.6, linestyle=":")
    right.set(xlabel="forget-gate pre-activation a (about 0 at initialization)", ylabel="forget gate f",
              title="The +1 offset: start by remembering")
    right.set_ylim(-0.03, 1.35)
    right.legend(loc="upper left", fontsize=9)
    save(figure, "gates.png")


def gradient_through_time():
    steps = np.arange(0, 129)
    figure, axis = plt.subplots(figsize=(7.5, 3.9))
    for value, colour, label in (
        (0.99, GREEN, "f = 0.99"),
        (0.9, BLUE, "f = 0.9"),
        (sigmoid(1.0), ORANGE, "f = 0.731 = sigmoid(1): offset cell at init"),
        (0.5, RED, "f = 0.5 = sigmoid(0): no offset at init"),
    ):
        axis.semilogy(steps, value ** steps, color=colour, label=label)
    axis.axhline(1e-7, color=GRAY, linestyle=":", linewidth=0.8)
    axis.annotate("about float32 resolution relative to 1", (128, 1e-7), textcoords="offset points",
                  xytext=(-4, 5), ha="right", fontsize=8, color=GRAY)
    axis.set_ylim(1e-12, 3)
    axis.set(xlabel="distance in time steps, k (128 = the notebook's full-size window)",
             ylabel="$f^k$: gradient reaching $c_{t-k}$ along the cell path",
             title="A constant forget gate f scales the gradient by $f^k$")
    axis.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=9)
    save(figure, "gradient_through_time.png")


def temperature():
    figure, (left, right) = plt.subplots(1, 2, figsize=(10.5, 3.7))
    width = 0.27
    for offset, (temp, colour) in enumerate(((0.3, BLUE), (0.8, GREEN), (1.5, ORANGE))):
        left.bar(np.arange(len(CHARS)) + (offset - 1) * width, softmax(LOGITS / temp), width, color=colour,
                 label=f"temperature {temp}")
    left.set_xticks(np.arange(len(CHARS)), CHARS)
    left.set(xlabel="next character (synthetic logits)", ylabel="probability",
             title="softmax(logits / temperature)")
    left.legend()

    temps = np.linspace(0.05, 4.0, 300)
    entropies = []
    for temp in temps:
        p = softmax(LOGITS / temp)
        entropies.append(-(p * np.log(np.clip(p, 1e-300, None))).sum())
    right.plot(temps, entropies, color=BLUE)
    right.axhline(np.log(len(CHARS)), color=GRAY, linestyle="--",
                  label=f"uniform over {len(CHARS)} characters: ln {len(CHARS)} = {np.log(len(CHARS)):.2f}")
    for temp, colour in ((0.3, BLUE), (0.8, GREEN), (1.5, ORANGE)):
        p = softmax(LOGITS / temp)
        right.plot([temp], [-(p * np.log(p)).sum()], "o", color=colour)
    right.set(xlabel="temperature", ylabel="entropy of the distribution (nats)",
              title="Temperature sets how spread the distribution is", ylim=(0, 2.8))
    right.legend(loc="lower right", fontsize=9)
    save(figure, "temperature.png")


def truncation():
    p = softmax(LOGITS)                      # already sorted from most to least likely
    top_k, top_p = 4, 0.9
    cumulative = np.cumsum(p)
    keep_k = np.arange(len(p)) < top_k
    keep_p = cumulative - p < top_p

    figure, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    index = np.arange(len(CHARS))
    axes[0].bar(index, p, color=BLUE)
    axes[0].set_title("full distribution")
    axes[0].set_ylabel("probability")
    for axis, keep, title in ((axes[1], keep_k, f"top-k, k = {top_k}"), (axes[2], keep_p, f"top-p, p = {top_p}")):
        renormalized = np.where(keep, p, 0.0) / p[keep].sum()
        axis.bar(index, p, color=GRAY, alpha=0.35, label="before")
        axis.bar(index, renormalized, color=BLUE, width=0.5, label="kept and renormalized")
        axis.set_title(f"{title}: {int(keep.sum())} characters kept")
    axes[1].legend(fontsize=9)
    twin = axes[2].twinx()
    twin.plot(index, cumulative, color=ORANGE, marker="o", markersize=3, linewidth=1)
    twin.axhline(top_p, color=ORANGE, linestyle=":", linewidth=0.8)
    twin.set_ylabel("cumulative probability", color=ORANGE)
    twin.set_ylim(0, 1.05)
    twin.grid(False)
    twin.spines["right"].set_visible(True)
    for axis in axes:
        axis.set_xticks(index, CHARS)
        axis.set_xlabel("next character, most likely first")
    save(figure, "truncation.png")


def perplexity():
    loss = np.linspace(0.8, 4.4, 300)
    figure, axis = plt.subplots(figsize=(7.5, 3.8))
    axis.plot(loss, np.exp(loss), color=BLUE)
    for value, label, colour, xytext in (
        (np.log(65), "ln 65 = 4.174: uniform over 65 characters\nperplexity 65, 6.02 bits", ORANGE, (-200, -12)),
        (1.7, "1.7 nats: the notebook's full-run threshold\nperplexity 5.47, 2.45 bits", RED, (-30, 40)),
        (np.log(5), "ln 5 = 1.609\nperplexity 5, 2.32 bits", GREEN, (-90, 62)),
    ):
        axis.plot([value], [np.exp(value)], "o", color=colour)
        axis.annotate(label, (value, np.exp(value)), textcoords="offset points", xytext=xytext, fontsize=9,
                      color=colour, arrowprops={"arrowstyle": "-", "color": colour, "linewidth": 0.6})
    axis.set(xlabel="cross-entropy loss (nats per character)", ylabel="perplexity = exp(loss)",
             title="Loss, perplexity and bits per character are one quantity")
    bits = axis.secondary_xaxis("top", functions=(lambda nats: nats / np.log(2), lambda b: b * np.log(2)))
    bits.set_xlabel("bits per character")
    axis.spines["top"].set_visible(True)
    save(figure, "perplexity.png")


if __name__ == "__main__":
    gates()
    gradient_through_time()
    temperature()
    truncation()
    perplexity()
    print("wrote", sorted(path.name for path in OUT.glob("*.png")))
