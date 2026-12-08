"""Draw the concept figures used in 01_jax_for_pytorch_users/THEORY.md.

Run from the repository root:

    uv run python 01_jax_for_pytorch_users/figures/make_figures.py

Only numpy and matplotlib are used. Every figure illustrates a concept; none
of them is a measurement taken from the notebook.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

OUT = Path(__file__).parent

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTED, GRID = "#191919", "#666666", "#e3e3e3"

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.7,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": INK,
        "legend.frameon": False,
        "lines.linewidth": 2.0,
    }
)


def save(figure, name):
    figure.savefig(OUT / name, dpi=150, bbox_inches="tight")
    plt.close(figure)


def float_spacing():
    """Gap between neighbouring representable numbers, float32 versus float64."""
    x = np.logspace(-3, 9, 1200)
    gap32 = np.spacing(x.astype(np.float32)).astype(np.float64)
    gap64 = np.spacing(x)

    figure, axis = plt.subplots(figsize=(7, 4))
    axis.loglog(x, gap32, color=BLUE, label="float32 (JAX default)")
    axis.loglog(x, gap64, color=ORANGE, label="float64 (NumPy default)")
    axis.axhline(1.0, color=MUTED, linestyle="--", linewidth=1)
    axis.axvline(2.0**24, color=MUTED, linestyle=":", linewidth=1)
    axis.annotate(
        "from $2^{24}$ on, float32\ncannot hold every integer",
        xy=(2.0**24, 2.0),
        xytext=(2e-1, 1.5e1),
        arrowprops={"arrowstyle": "->", "color": MUTED},
        color=INK,
        fontsize=9,
    )
    axis.text(1.3e-3, 1.6, "gap = 1", color=MUTED, fontsize=9)
    axis.set_xlabel("magnitude of the number x")
    axis.set_ylabel("gap to the next representable number")
    axis.set_title("Floating-point numbers get sparser as they get larger")
    axis.legend(loc="lower right")
    save(figure, "float_spacing.png")


def accumulated_rounding():
    """Error of adding 0.1 repeatedly: rounding accumulates."""
    count = 100_000
    n = np.arange(1, count + 1)
    exact = n / 10.0
    sum32 = np.cumsum(np.full(count, 0.1, dtype=np.float32), dtype=np.float32)
    sum64 = np.cumsum(np.full(count, 0.1, dtype=np.float64))
    error32 = np.abs(sum32.astype(np.float64) - exact)
    error64 = np.abs(sum64 - exact)
    shown = np.unique(np.round(np.logspace(0, 5, 400)).astype(int)) - 1
    floor = 1e-17

    figure, axis = plt.subplots(figsize=(7, 4))
    axis.loglog(n[shown], np.maximum(error32[shown], floor), color=BLUE, label="float32 running sum")
    axis.loglog(n[shown], np.maximum(error64[shown], floor), color=ORANGE, label="float64 running sum")
    axis.set_xlabel("number of additions of 0.1")
    axis.set_ylabel("|running sum - exact value|")
    axis.set_title("Rounding error accumulates over many operations")
    axis.legend(loc="upper left")
    save(figure, "accumulated_rounding.png")


def functional_updates():
    """The chain a -> b -> c -> d of .at[] updates, each producing a new array."""
    rows = [
        ("a = jnp.zeros(5)", [0, 0, 0, 0, 0], []),
        ("b = a.at[0].set(1.0)", [1, 0, 0, 0, 0], [0]),
        ("c = b.at[1:3].add(5.0)", [1, 5, 5, 0, 0], [1, 2]),
        ("d = c.at[-1].mul(3.0).at[-1].set(7.0)", [1, 5, 5, 0, 7], [4]),
    ]
    figure, axis = plt.subplots(figsize=(7.5, 3.6))
    axis.set_axis_off()
    left = 5.6
    for row_index, (label, values, changed) in enumerate(rows):
        y = -row_index * 1.25
        axis.text(left - 0.3, y + 0.45, label, ha="right", va="center", family="monospace", fontsize=9)
        for column, value in enumerate(values):
            is_changed = column in changed
            axis.add_patch(
                Rectangle(
                    (left + column, y),
                    0.94,
                    0.9,
                    facecolor=BLUE if is_changed else "#f1f1f1",
                    edgecolor="white",
                    linewidth=2,
                )
            )
            axis.text(
                left + column + 0.47,
                y + 0.45,
                f"{value:g}",
                ha="center",
                va="center",
                color="white" if is_changed else INK,
                fontsize=11,
            )
    for column in range(5):
        axis.text(left + column + 0.47, 1.15, f"[{column}]", ha="center", color=MUTED, fontsize=9)
    axis.add_patch(Rectangle((left, -5.0), 0.5, 0.4, facecolor=BLUE, edgecolor="white"))
    axis.text(left + 0.65, -4.8, "cell written by this update", va="center", fontsize=9, color=MUTED)
    axis.set_xlim(-0.2, left + 5.2)
    axis.set_ylim(-5.2, 1.9)
    axis.set_title("Each .at[...] update returns a new array; earlier arrays keep their values")
    save(figure, "functional_updates.png")


def out_of_bounds_modes():
    """What a read returns for each requested index, by indexing mode."""
    values = np.arange(5)
    requested = np.arange(10)
    clipped = values[np.clip(requested, 0, len(values) - 1)]
    filled = np.where(requested < len(values), values[np.clip(requested, 0, 4)], -1)

    figure, axis = plt.subplots(figsize=(7, 4))
    axis.axvspan(len(values) - 0.5, 9.6, color="#f4f4f4", zorder=0)
    axis.step(requested, clipped, where="mid", color=BLUE, marker="o", markersize=8,
              label="v[i]  (default: clamp to last index)")
    axis.plot(requested, filled, color=ORANGE, marker="s", markersize=6, linestyle="none",
              label='v.at[i].get(mode="fill", fill_value=-1)')
    axis.axvline(len(values) - 0.5, color=MUTED, linestyle="--", linewidth=1)
    axis.text(7.05, 1.6, "out of bounds:\nNumPy raises IndexError here", ha="center", color=MUTED, fontsize=9)
    axis.set_xticks(requested)
    axis.set_yticks(range(-1, 5))
    axis.set_ylim(-1.6, 5.6)
    axis.set_xlabel("requested index i")
    axis.set_ylabel("value returned")
    axis.set_title("Reading past the end of v = [0, 1, 2, 3, 4]")
    axis.legend(loc="upper left", fontsize=9)
    save(figure, "out_of_bounds_modes.png")


def async_dispatch_timeline():
    """Schematic timeline: where the clock stops with and without waiting."""
    figure, axes = plt.subplots(2, 1, figsize=(7.5, 4.2), sharex=True)
    work_end = 10.0
    cases = [
        ("Clock stopped when the call returns", 1.0, None),
        ("Clock stopped after block_until_ready()", 1.0, work_end),
    ]
    for axis, (title, dispatch_end, wait_end) in zip(axes, cases):
        axis.barh(1, dispatch_end, left=0, height=0.5, color=BLUE)
        if wait_end is not None:
            axis.barh(1, wait_end - dispatch_end, left=dispatch_end, height=0.5,
                      color="#cce3fd", edgecolor=BLUE, linewidth=1)
            axis.text((dispatch_end + wait_end) / 2, 1, "waiting for the result", ha="center", va="center",
                      fontsize=9)
        axis.barh(0, work_end - 0.6, left=0.6, height=0.5, color=ORANGE)
        axis.text(5.3, 0, "computing m @ m", ha="center", va="center", color="white", fontsize=9)
        stop = dispatch_end if wait_end is None else wait_end
        axis.axvline(stop, color=INK, linestyle="--", linewidth=1.2)
        axis.text(stop + 0.15, 1.55, "clock stops", fontsize=9, va="center")
        axis.set_yticks([0, 1])
        axis.set_yticklabels(["device", "Python"])
        axis.set_ylim(-0.5, 1.9)
        axis.set_xlim(0, 12.5)
        axis.set_title(title, loc="left")
        axis.grid(False)
        axis.set_xticks([])
    axes[0].text(0.5, 1, "call", ha="center", va="center", color="white", fontsize=8)
    axes[1].text(0.5, 1, "call", ha="center", va="center", color="white", fontsize=8)
    axes[1].set_xlabel("wall time (schematic, not measured)")
    figure.suptitle("Asynchronous dispatch: what a timer sees", fontweight="bold", fontsize=11, y=1.0)
    figure.tight_layout()
    save(figure, "async_dispatch_timeline.png")


if __name__ == "__main__":
    float_spacing()
    accumulated_rounding()
    functional_updates()
    out_of_bounds_modes()
    async_dispatch_timeline()
    print("wrote", sorted(path.name for path in OUT.glob("*.png")))
