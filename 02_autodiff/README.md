# 02 · Automatic differentiation

You learn to use `jax.grad` and its relatives fluently: gradients with respect to chosen
arguments and to nested parameter structures, `value_and_grad` with auxiliary outputs,
`stop_gradient`, Jacobians, Hessians, and the `jvp` / `vjp` primitives underneath them.
You build a complete gradient descent loop for a small network from these pieces and
check a gradient against finite differences.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jggomez/jax-tutorial-from-scratch/blob/main/02_autodiff/02_autodiff.ipynb)

| | |
|---|---|
| **Part** | 1 · JAX core |
| **Runtime** | CPU |
| **Prerequisites** | Notebook 01. |
| **Verification status** | run (CPU) |

## Files
- [`02_autodiff.ipynb`](02_autodiff.ipynb): the lab notebook.
- [`THEORY.md`](THEORY.md): the theory behind the lab, with derivations, diagrams and references.
- [`figures/`](figures/): the figures used in `THEORY.md` and the script that draws them.

## What the notebook covers
- **`grad` transforms a function into a function**: first, second and third derivatives of a cubic, plotted.
- **Which argument?**: `argnums` for one or several arguments.
- **Gradients of nested structures**: differentiating with respect to a dict of parameters (a pytree).
- **`value_and_grad`** and **`has_aux`**: the loss, the gradient and extra outputs from one call.
- **A complete gradient descent loop**: a pure `sgd_step` with `jax.tree.map`, a loss curve and a predictions plot.
- **Stopping gradients**: `jax.lax.stop_gradient` on a TD target, with and without.
- **Jacobians and Hessians**: `jacfwd`, `jacrev`, `jax.hessian`.
- **The building blocks: `jvp` and `vjp`**, and Hessian-vector products without the Hessian.
- **Checking a gradient numerically**: `check_grads` and the finite-difference error against the step size.
- **Common pitfalls** (including NaN gradients from `jnp.where`), **Exercises** and **Solutions** (logistic regression, a diagonal Hessian, a gradient norm).

## How to run
- **Colab**: open the notebook with the badge above, keep the default CPU runtime and run
  the cells from the top.
- **Local**: from the repository root run `uv sync`, then `uv run jupyter lab`, and open
  `02_autodiff/02_autodiff.ipynb`.

## What has and has not been verified
The notebook was executed end to end at full size on an Apple Silicon CPU and its checks
passed, including the assertions that training lowers the loss and that the logistic
regression exercise reaches an accuracy above 0.9. It has not been run on Colab or on a
GPU. The figures in `THEORY.md` are concept illustrations drawn with NumPy and
matplotlib; they are not outputs of the notebook.

---
Previous: [01 · JAX for PyTorch and Keras users](../01_jax_for_pytorch_users/README.md) | Next: [03 · `jit` and control flow](../03_jit_and_control_flow/README.md)
