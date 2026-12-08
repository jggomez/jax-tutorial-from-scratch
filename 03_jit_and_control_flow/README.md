# 03 · `jit` and control flow

You learn what `jax.jit` actually does, so that its restrictions stop being surprising:
tracing, the compilation cache, side effects that run once, recompilation on new shapes,
and why a Python `if` on an array value fails. You then write branches and loops that
compile, with `jnp.where`, `jax.lax.cond`, `scan`, `fori_loop` and `while_loop`, and
finish with a compiled training step.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jggomez/jax-tutorial-from-scratch/blob/main/03_jit_and_control_flow/03_jit_and_control_flow.ipynb)

| | |
|---|---|
| **Part** | 1 · JAX core |
| **Runtime** | CPU |
| **Prerequisites** | Notebooks 01 and 02. |
| **Verification status** | run (CPU) |

## Files
- [`03_jit_and_control_flow.ipynb`](03_jit_and_control_flow.ipynb): the lab notebook.
- [`THEORY.md`](THEORY.md): the theory behind the lab, with derivations, diagrams and references.
- [`figures/`](figures/): the figures used in `THEORY.md` and the script that draws them.

## What the notebook covers
- **Why compile**: eager versus jitted `selu`, timed after a warm-up call.
- **How it works: tracing**: a `print` that fires only when a new shape or dtype is traced.
- **Consequence 1: side effects**: effects that run once, globals frozen at trace time, `jax.debug.print`.
- **Consequence 2: recompilation**: the cost of each new input shape, and `static_argnums`.
- **Consequence 3: values are unknown, so Python `if` fails**: `TracerBoolConversionError`, branching on shapes, `jnp.where`, `jax.lax.cond`, `jax.lax.switch`.
- **Loops**: unrolled Python loops, `jax.lax.scan` (cumulative sum and a recurrent cell), a compile-time comparison, `fori_loop` (power iteration) and `while_loop` (Newton's square root).
- **Where to put `jit`**: one compiled training step for linear regression.
- **Looking at what was traced**: `jax.make_jaxpr`.
- **Common pitfalls**, **Exercises** and **Solutions** (counting traces, norm clipping two ways, an EMA with `scan`, a whole training loop in one `scan`).

## How to run
- **Colab**: open the notebook with the badge above, keep the default CPU runtime and run
  the cells from the top. The notebook notes that the speed-ups are larger on a GPU.
- **Local**: from the repository root run `uv sync`, then `uv run jupyter lab`, and open
  `03_jit_and_control_flow/03_jit_and_control_flow.ipynb`.

## What has and has not been verified
The notebook was executed end to end at full size on an Apple Silicon CPU and its checks
passed, including the trace count of exercise 1 and the assertion that the scanned
training loop lowers the loss. It has not been run on Colab or on a GPU, so the remark
that speed-ups are larger on a GPU is not verified here. Every timing the notebook prints
(eager versus `jit`, compilation per shape, Python loop versus `scan`) depends on the
machine. The figures in `THEORY.md` are concept illustrations drawn with NumPy and
matplotlib, some with made-up costs or synthetic data as labelled; they are not outputs
of the notebook.

---
Previous: [02 · Automatic differentiation](../02_autodiff/README.md) | Next: [04 · `vmap` and random numbers](../04_vmap_and_prng/README.md)
