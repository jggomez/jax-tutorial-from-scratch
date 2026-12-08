"""Draw the concept figures used in 03_jit_and_control_flow/THEORY.md.

Run from the repository root:

    uv run python 03_jit_and_control_flow/figures/make_figures.py

Only numpy and matplotlib are used. Every figure illustrates a concept. Where
a figure uses made-up costs or synthetic data, the figure itself says so; none
of them is a timing or a result measured in the notebook.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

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


def compile_amortization():
    """Cumulative time of eager calls versus compile-once-then-fast calls."""
    compile_cost, eager_cost, jit_cost = 200.0, 4.0, 0.5   # illustrative milliseconds
    calls = np.arange(0, 121)
    break_even = compile_cost / (eager_cost - jit_cost)

    figure, axis = plt.subplots(figsize=(7, 4.2))
    axis.plot(calls, eager_cost * calls, color=ORANGE, label="eager: $n\\,t_e$")
    axis.plot(calls, compile_cost + jit_cost * calls, color=BLUE, label="jit: $C + n\\,t_j$")
    axis.axvline(break_even, color=MUTED, linestyle="--", linewidth=1)
    axis.annotate(f"break-even $n^* = C/(t_e - t_j) \\approx {break_even:.0f}$ calls",
                  xy=(break_even, compile_cost + jit_cost * break_even), xytext=(62, 120),
                  arrowprops={"arrowstyle": "->", "color": MUTED}, fontsize=9)
    axis.annotate("compilation cost C,\npaid on the first call", xy=(0, compile_cost), xytext=(6, 330),
                  arrowprops={"arrowstyle": "->", "color": MUTED}, fontsize=9)
    axis.set_xlabel("number of calls n with the same input shapes")
    axis.set_ylabel("cumulative time (ms)")
    axis.set_title("Compilation pays off only when the function is called many times\n"
                   "(illustrative costs: C = 200 ms, $t_e$ = 4 ms, $t_j$ = 0.5 ms)")
    axis.legend(loc="upper left", bbox_to_anchor=(0.0, 0.62))
    save(figure, "compile_amortization.png")


def shape_buckets():
    """Distinct input shapes (compilations) seen over a stream of sequences."""
    rng = np.random.default_rng(0)
    lengths = np.clip(rng.gamma(shape=4.0, scale=30.0, size=400).astype(int) + 5, 5, 512)
    buckets = np.array([32, 64, 128, 256, 512])
    bucketed = buckets[np.searchsorted(buckets, lengths)]

    def distinct_so_far(values):
        seen, counts = set(), []
        for value in values:
            seen.add(int(value))
            counts.append(len(seen))
        return np.array(counts)

    step = np.arange(1, len(lengths) + 1)
    figure, (left, right) = plt.subplots(1, 2, figsize=(9.4, 3.9))
    left.hist(lengths, bins=40, color="#9dc8f7", edgecolor="white")
    for edge in buckets:
        left.axvline(edge, color=ORANGE, linestyle="--", linewidth=1)
    left.text(0.9, 0.93, "dashed: bucket lengths\n32, 64, 128, 256, 512", transform=left.transAxes,
              ha="right", va="top", fontsize=9, color=MUTED)
    left.set_xlabel("sequence length (synthetic data)")
    left.set_ylabel("number of sequences")
    left.set_title("400 synthetic sequence lengths")

    right.plot(step, distinct_so_far(lengths), color=BLUE, label="exact length: one compilation per new length")
    right.plot(step, distinct_so_far(bucketed), color=ORANGE, label="padded up to the next bucket")
    right.plot(step, np.ones_like(step), color=AQUA, label="padded to one fixed length (512)")
    right.set_yscale("log")
    right.set_xlabel("sequences processed")
    right.set_ylabel("distinct input shapes seen so far")
    right.set_title("Each distinct shape costs one compilation")
    right.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=8.5)
    figure.tight_layout()
    save(figure, "shape_buckets.png")


def where_evaluates_both():
    """jnp.where computes both branches everywhere and then selects."""
    alpha, scale = 1.67, 1.05
    x = np.linspace(-4.0, 3.0, 400)
    positive_branch = scale * x
    negative_branch = scale * (alpha * np.exp(x) - alpha)
    selected = np.where(x > 0, positive_branch, negative_branch)

    figure, axis = plt.subplots(figsize=(7, 4.2))
    axis.plot(x, positive_branch, color=ORANGE, linestyle="--", linewidth=1.5,
              label="branch a: scale * x  (computed for every x)")
    axis.plot(x, negative_branch, color=AQUA, linestyle="--", linewidth=1.5,
              label="branch b: scale * (alpha * exp(x) - alpha)  (computed for every x)")
    axis.plot(x, selected, color=BLUE, linewidth=3, label="jnp.where(x > 0, a, b): the selected values")
    axis.axvline(0.0, color=MUTED, linestyle=":", linewidth=1)
    axis.set_ylim(-4.5, 11.5)
    axis.set_xlabel("x")
    axis.set_ylabel("value")
    axis.set_title("selu written with jnp.where: both branches exist, one is kept")
    axis.legend(loc="upper left", fontsize=8.5)
    save(figure, "where_evaluates_both.png")


def unrolled_vs_scan():
    """Size of the traced program for a loop of T steps."""
    body_operations = 5                      # two matmuls, two additions, one tanh
    steps = np.array([1, 2, 5, 10, 20, 50, 100, 200, 500, 1000])
    figure, axis = plt.subplots(figsize=(7, 4.2))
    axis.loglog(steps, body_operations * steps, "o-", color=ORANGE,
                label="Python for loop under jit: body copied T times")
    axis.loglog(steps, np.full_like(steps, body_operations + 1), "o-", color=BLUE,
                label="lax.scan: one scan operation holding one copy of the body")
    axis.set_xlabel("number of loop iterations T")
    axis.set_ylabel("operations in the traced program")
    axis.set_title("An unrolled loop grows with T; a scan does not\n(counting a recurrent step of 5 operations)")
    axis.legend(loc="upper left", fontsize=9)
    save(figure, "unrolled_vs_scan.png")


def loop_convergence():
    """Fixed-length loop (power iteration) and data-dependent loop (Newton)."""
    matrix = np.array([[2.0, 1.0], [1.0, 3.0]])
    eigenvalues = np.linalg.eigvalsh(matrix)
    vector = np.ones(2)
    estimate_error = []
    for _ in range(18):
        vector = matrix @ vector
        vector = vector / np.linalg.norm(vector)
        estimate_error.append(abs(vector @ matrix @ vector - eigenvalues[-1]))
    iterations = np.arange(1, 19)
    ratio = eigenvalues[0] / eigenvalues[-1]

    figure, (left, right) = plt.subplots(1, 2, figsize=(9.6, 3.9))
    left.semilogy(iterations, estimate_error, "o-", color=BLUE, markersize=4, label="error of the eigenvalue estimate")
    left.semilogy(iterations, estimate_error[0] * ratio ** (2 * (iterations - 1)), color=MUTED, linestyle="--",
                  linewidth=1.2, label="slope $(\\lambda_2/\\lambda_1)^{2k}$")
    left.set_xlabel("iteration k (the count is fixed in advance)")
    left.set_ylabel("|estimate - largest eigenvalue|  (float64)")
    left.set_title("fori_loop: power iteration")
    left.legend(loc="lower left", fontsize=8.5)

    for target, color in [(2.0, BLUE), (100.0, ORANGE), (10_000.0, AQUA)]:
        guess, errors = target, []
        while abs(guess * guess - target) > 1e-6:
            errors.append(abs(guess - np.sqrt(target)))
            guess = 0.5 * (guess + target / guess)
        errors.append(max(abs(guess - np.sqrt(target)), 1e-16))
        right.semilogy(range(len(errors)), errors, "o-", color=color, markersize=4,
                       label=f"target {target:g}: stops after {len(errors) - 1} iterations")
    right.set_xlabel("iteration (the count depends on the data)")
    right.set_ylabel("|guess - sqrt(target)|  (float64)")
    right.set_title("while_loop: Newton's method for a square root")
    right.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=8.5)
    left.set_xticks(range(2, 19, 2))
    figure.tight_layout()
    save(figure, "loop_convergence.png")


if __name__ == "__main__":
    compile_amortization()
    shape_buckets()
    where_evaluates_both()
    unrolled_vs_scan()
    loop_convergence()
    print("wrote", sorted(path.name for path in OUT.glob("*.png")))
