"""Draw the concept figures used in 02_autodiff/THEORY.md.

Run from the repository root:

    uv run python 02_autodiff/figures/make_figures.py

Only numpy and matplotlib are used. Every figure illustrates a concept; none
of them is a training result of the course.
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


def f(x):
    return x**3 + 2.0 * x


def df(x):
    return 3.0 * x**2 + 2.0


def secant_to_tangent():
    """Secant slopes approach the derivative as the step shrinks."""
    x0 = 1.0
    x = np.linspace(-0.2, 2.4, 300)
    figure, axis = plt.subplots(figsize=(7, 4.2))
    axis.plot(x, f(x), color=INK, label="$f(x) = x^3 + 2x$")
    for h, color in [(1.0, ORANGE), (0.5, AQUA)]:
        slope = (f(x0 + h) - f(x0 - h)) / (2 * h)
        axis.plot(x, f(x0) + slope * (x - x0) + (f(x0 + h) + f(x0 - h)) / 2 - f(x0),
                  color=color, linewidth=1.5, linestyle="--",
                  label=f"central secant, h = {h:g}: slope {slope:g}")
        axis.plot([x0 - h, x0 + h], [f(x0 - h), f(x0 + h)], "o", color=color, markersize=6)
    axis.plot(x, f(x0) + df(x0) * (x - x0), color=BLUE,
              label=f"tangent at x = 1: slope {df(x0):g} (what jax.grad returns)")
    axis.plot([x0], [f(x0)], "o", color=BLUE, markersize=8)
    axis.set_ylim(-3, 16)
    axis.set_xlabel("x")
    axis.set_ylabel("value")
    axis.set_title("The derivative is the limit of secant slopes")
    axis.legend(loc="upper left", fontsize=9)
    save(figure, "secant_to_tangent.png")


def finite_difference_error():
    """Central-difference error against the step size, in float32 and float64."""
    x0 = 2.0
    exact = df(x0)
    steps = np.logspace(-7, 0, 57)
    figure, axis = plt.subplots(figsize=(7, 4.2))
    for dtype, color, label in [(np.float32, BLUE, "float32"), (np.float64, ORANGE, "float64")]:
        h = steps.astype(dtype)
        point = dtype(x0)
        estimate = (f(point + h) - f(point - h)) / (dtype(2.0) * h)
        error = np.abs(estimate.astype(np.float64) - exact)
        axis.loglog(steps, np.maximum(error, 1e-13), "o-", color=color, markersize=3.5, linewidth=1.3,
                    label=f"measured error, {label}")
        epsilon = np.finfo(dtype).eps / 2
        axis.loglog(steps, epsilon * abs(f(x0)) / steps, color=color, linestyle=":", linewidth=1.2,
                    label=f"rounding model $u\\,|f|/h$, {label}")
    axis.loglog(steps, steps**2, color=INK, linestyle="--", linewidth=1.2, label="truncation error $h^2$")
    axis.set_ylim(1e-13, 1e5)
    axis.set_xlabel("step size h")
    axis.set_ylabel("|central difference - exact derivative|")
    axis.set_title("Finite differences at x = 2: truncation versus rounding")
    axis.legend(loc="upper center", fontsize=8, ncol=2)
    save(figure, "finite_difference_error.png")


def jacobian_jvp_vjp():
    """The Jacobian of g at (1, 2); a JVP reads a column, a VJP reads a row."""
    x0, x1 = 1.0, 2.0
    jacobian = np.array([[x1, x0], [np.cos(x0), 0.0], [0.0, 2 * x1], [1.0, 1.0]])
    outputs = ["$x_0 x_1$", "$\\sin x_0$", "$x_1^2$", "$x_0 + x_1$"]
    panels = [
        ("jvp with v = (1, 0): one column", lambda r, c: c == 0, BLUE),
        ("vjp with u = (1, 0, 0, 0): one row", lambda r, c: r == 0, ORANGE),
    ]
    figure, axes = plt.subplots(1, 2, figsize=(8.6, 3.8))
    for axis, (title, selected, color) in zip(axes, panels):
        axis.set_axis_off()
        for r in range(4):
            axis.text(-0.15, 3 - r + 0.45, outputs[r], ha="right", va="center", fontsize=10)
            for c in range(2):
                chosen = selected(r, c)
                axis.add_patch(Rectangle((c * 1.3, 3 - r), 1.24, 0.9,
                                         facecolor=color if chosen else "#f1f1f1",
                                         edgecolor="white", linewidth=2))
                axis.text(c * 1.3 + 0.62, 3 - r + 0.45, f"{jacobian[r, c]:.4g}", ha="center", va="center",
                          color="white" if chosen else INK, fontsize=11)
        for c, name in enumerate(["$\\partial/\\partial x_0$", "$\\partial/\\partial x_1$"]):
            axis.text(c * 1.3 + 0.62, 4.2, name, ha="center", fontsize=10, color=MUTED)
        axis.set_xlim(-1.4, 2.8)
        axis.set_ylim(-0.2, 4.7)
        axis.set_title(title)
    figure.suptitle("Jacobian of g at the point (1, 2): 4 outputs, 2 inputs", fontweight="bold", fontsize=11)
    figure.tight_layout()
    save(figure, "jacobian_jvp_vjp.png")


def where_nan_gradient():
    """Why where(x > 0, sqrt(x), 0) gives a NaN gradient at 0."""
    positive = np.linspace(1e-4, 2.0, 400)
    negative = np.linspace(-1.0, 0.0, 50)
    figure, (left, right) = plt.subplots(1, 2, figsize=(9, 3.8))

    left.plot(positive, np.sqrt(positive), color=BLUE, label="selected branch: $\\sqrt{x}$")
    left.plot(negative, np.zeros_like(negative), color=ORANGE, label="selected branch: 0")
    left.plot([0], [0], "o", color=ORANGE, markersize=7)
    left.set_xlabel("x")
    left.set_ylabel("output")
    left.set_title("Forward pass: the value is fine")
    left.legend(loc="upper left", fontsize=9)

    right.plot(positive, 0.5 / np.sqrt(positive), color=BLUE, label="$d\\sqrt{x}/dx = 1/(2\\sqrt{x})$")
    right.plot(negative, np.zeros_like(negative), color=ORANGE, label="derivative of the constant 0")
    right.axvline(0.0, color=MUTED, linestyle="--", linewidth=1)
    right.annotate("at x = 0 the unselected branch\nhas derivative $\\infty$;\n"
                   "backprop computes $0 \\cdot \\infty$ = NaN",
                   xy=(0.0, 7.5), xytext=(0.45, 5.2), fontsize=9,
                   arrowprops={"arrowstyle": "->", "color": MUTED})
    right.set_ylim(-0.5, 10)
    right.set_xlabel("x")
    right.set_ylabel("derivative of each branch")
    right.set_title("Backward pass: both branches are differentiated")
    right.legend(loc="upper right", fontsize=9)
    figure.tight_layout()
    save(figure, "where_nan_gradient.png")


def bowl_gradient_descent():
    """Contours of the bowl function, its gradient field and a descent path."""
    hessian = np.array([[2.0, 1.0], [1.0, 2.0]])
    grid = np.linspace(-2.5, 2.5, 200)
    g0, g1 = np.meshgrid(grid, grid)
    values = g0**2 + g1**2 + g0 * g1

    figure, axis = plt.subplots(figsize=(6.2, 5.6))
    contours = axis.contour(g0, g1, values, levels=[0.25, 1, 2, 4, 7, 11], colors=MUTED, linewidths=0.9)
    axis.clabel(contours, fmt="%g", fontsize=8)

    arrows = np.linspace(-2.0, 2.0, 9)
    a0, a1 = np.meshgrid(arrows, arrows)
    axis.quiver(a0, a1, -(2 * a0 + a1), -(2 * a1 + a0), color="#9dc8f7", width=0.004, scale=60,
                label="$-\\nabla f$ (descent direction)")

    point = np.array([1.0, 2.0])
    path = [point]
    for _ in range(25):
        path.append(path[-1] - 0.1 * hessian @ path[-1])
    path = np.array(path)
    axis.plot(path[:, 0], path[:, 1], "o-", color=BLUE, markersize=3.5, linewidth=1.5,
              label="gradient descent from (1, 2), step 0.1")

    for value, vector, color in [(1.0, np.array([1.0, -1.0]) / np.sqrt(2), AQUA),
                                 (3.0, np.array([1.0, 1.0]) / np.sqrt(2), ORANGE)]:
        axis.plot([-vector[0] * 1.1, vector[0] * 1.1], [-vector[1] * 1.1, vector[1] * 1.1], color=color,
                  linewidth=2.5, label=f"Hessian eigenvector, curvature {value:g}")
    axis.set_aspect("equal")
    axis.grid(False)
    axis.set_xlabel("$x_0$")
    axis.set_ylabel("$x_1$")
    axis.set_title("bowl(x) = $x_0^2 + x_1^2 + x_0 x_1$")
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=8.5)
    save(figure, "bowl_gradient_descent.png")


if __name__ == "__main__":
    secant_to_tangent()
    finite_difference_error()
    jacobian_jvp_vjp()
    where_nan_gradient()
    bowl_gradient_descent()
    print("wrote", sorted(path.name for path in OUT.glob("*.png")))
