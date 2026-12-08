# 01 · JAX for PyTorch and Keras users

You build a working mental model of JAX: what a `jax.Array` is, why it defaults to
`float32`, why you cannot mutate it and what `.at[...]` does instead, where arrays live,
why calls return before the work is done, and what "pure function" means in practice. The
lab ends by composing `grad`, `jit` and `vmap` on one small loss function.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jggomez/jax-tutorial-from-scratch/blob/main/01_jax_for_pytorch_users/01_jax_for_pytorch_users.ipynb)

| | |
|---|---|
| **Part** | 1 · JAX core |
| **Runtime** | CPU |
| **Prerequisites** | NumPy, and experience training models in PyTorch or Keras. |
| **Verification status** | run (CPU) |

## Files
- [`01_jax_for_pytorch_users.ipynb`](01_jax_for_pytorch_users.ipynb): the lab notebook.
- [`THEORY.md`](THEORY.md): the theory behind the lab, with derivations, diagrams and references.
- [`figures/`](figures/): the figures used in `THEORY.md` and the script that draws them.

## What the notebook covers
- **Setup**: prints the JAX version and the available devices.
- **The one-paragraph model**: JAX as NumPy plus function transformations, and the purity rule.
- **`jax.numpy` is NumPy, mostly**: `jax.Array`, the `float32` default, and a plot of the `float64` versus `float32` difference.
- **Arrays are immutable**: `.at[...]` functional updates, and out-of-bounds reads that clamp and writes that are dropped.
- **Moving data between NumPy and JAX**: explicit and automatic conversion, and why lists are rejected.
- **Devices**: default placement, `x.device`, when `jax.device_put` is needed.
- **Execution is asynchronous**: timing a matrix product with and without `block_until_ready()`.
- **Pure functions**: state in, state out, and the PyTorch-versus-JAX table for a training step.
- **A first taste of the transformations**: `grad`, `jit` and `vmap` composed on one loss.
- **Common pitfalls**, **Exercises** and **Solutions** (row normalisation, one-hot, a pure running mean).

## How to run
- **Colab**: open the notebook with the badge above, keep the default CPU runtime (any
  runtime works) and run the cells from the top.
- **Local**: from the repository root run `uv sync`, then `uv run jupyter lab`, and open
  `01_jax_for_pytorch_users/01_jax_for_pytorch_users.ipynb`.

## What has and has not been verified
The notebook was executed end to end at full size on an Apple Silicon CPU and its checks
passed. It has not been run on Colab or on a GPU, so the statement that a GPU runtime
prints `cuda:0`, and any timing on an accelerator, are not verified here. The timings the
notebook prints depend on the machine. The figures in `THEORY.md` are concept
illustrations drawn with NumPy and matplotlib; they are not outputs of the notebook.

---
Next: [02 · Automatic differentiation](../02_autodiff/README.md)
