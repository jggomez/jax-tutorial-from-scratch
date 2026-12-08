# 04 · `vmap` and random numbers

You learn to write a function for a single example and let `jax.vmap` batch it, including over
parameters (an ensemble), over pairs (nested `vmap`) and over gradients (per-example gradients). You
then learn JAX's explicit random keys: why there is no global generator, how `split` and `fold_in`
derive keys, and how keys interact with `vmap`. You finish by building dropout and a parameter
initializer for a small MLP, both driven by keys.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jggomez/jax-tutorial-from-scratch/blob/main/04_vmap_and_prng/04_vmap_and_prng.ipynb)

| | |
|---|---|
| **Part** | 1 · JAX core |
| **Runtime** | CPU |
| **Prerequisites** | Notebooks 01 to 03 |
| **Verification status** | run (CPU) |

## Files
- [`04_vmap_and_prng.ipynb`](04_vmap_and_prng.ipynb): the lab notebook.
- [`THEORY.md`](THEORY.md): the theory behind the lab, with derivations, diagrams and references.
- [`figures/`](figures/): the figures used in `THEORY.md` and the script that draws them.

## What the notebook covers
- **Part 1 · `vmap`**: batching a per-example `predict`; `in_axes` and `out_axes`, with pytree
  arguments and an ensemble of five models; nesting two `vmap`s for a pairwise distance matrix;
  per-example gradients with `vmap(grad(...))`; a timing comparison of `vmap` + `jit` against a
  Python loop.
- **Part 2 · Random numbers**: keys instead of global state; the rule "never use a key twice" and
  what reuse looks like; `fold_in` for step-indexed keys; typed keys versus legacy `PRNGKey`; one key
  per example under `vmap`; dropout and He initialization for an MLP.
- **Common pitfalls**: key reuse, shared keys under `vmap`, splitting without rebinding, wrong
  `in_axes`, expecting `vmap` to save memory.
- **Exercises and solutions**: a cosine-similarity matrix, a batched 1-D convolution, a Monte Carlo
  estimate of pi with 100 independent keys, and a key-reuse bug to find.

## How to run
- **Colab**: open the notebook with the badge above, keep the default CPU runtime, and run the
  cells from the top.
- **Local**: from the repository root, `uv sync`, then `uv run jupyter lab` and open
  `04_vmap_and_prng/04_vmap_and_prng.ipynb`.

## What has and has not been verified
The notebook was executed end to end at full size on an Apple Silicon CPU and its checks passed
(the `assert` and `assert_allclose` statements on the distance matrix, the per-example gradients and
the exercise solutions). It has not been run on Colab or on a GPU. The wall times it prints for the
loop and for `vmap` + `jit` are measured on whatever machine runs it and will differ on yours. The
figures in `THEORY.md` are drawn with numpy to illustrate concepts; they are not outputs of the
notebook.

---
Previous: [03 · `jit` and control flow](../03_jit_and_control_flow/README.md) | Next: [05 · Pytrees and state](../05_pytrees_and_state/README.md)
