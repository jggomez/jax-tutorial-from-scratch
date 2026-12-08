# 06 · Optax and scaling up

You replace the hand-written update rules of lab 05 with Optax: an optimizer as a pair of pure
functions, and a full recipe (gradient clipping, AdamW, a warmup-cosine schedule, weight decay on
weights only) assembled with `optax.chain`. You build a complete mini-batch training loop for an MLP
on a synthetic classification task, then run the same training step on four simulated devices with
a mesh and shardings, and finish with the habits for measuring JAX performance.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jggomez/jax-tutorial-from-scratch/blob/main/06_optax_and_scaling/06_optax_and_scaling.ipynb)

| | |
|---|---|
| **Part** | 1 · JAX core |
| **Runtime** | CPU |
| **Prerequisites** | Notebooks 01 to 05 |
| **Verification status** | run (CPU) |

## Files
- [`06_optax_and_scaling.ipynb`](06_optax_and_scaling.ipynb): the lab notebook.
- [`THEORY.md`](THEORY.md): the theory behind the lab, with derivations, diagrams and references.
- [`figures/`](figures/): the figures used in `THEORY.md` and the script that draws them.

## What the notebook covers
- **Optax in one picture**: `init`, `update`, `apply_updates`, and a jitted step built by a factory.
- **A dataset and a mini-batch loop**: a synthetic 4-class dataset, a shuffling batch generator
  that drops the partial batch, and a first run with plain Adam.
- **Composing optimizers with `chain`**: clipping, AdamW and a warmup-cosine schedule; AdamW
  rebuilt from its parts; a decay mask; `multi_transform` to freeze a layer; `MultiSteps` for
  gradient accumulation.
- **Training with the full recipe**: the same model with the composed optimizer, test accuracy per
  epoch, and the loss curves of both runs.
- **Scaling to several devices**: a 4-device mesh, a sharded batch and replicated parameters, a
  check that the sharded gradient matches the single-device one, and a sharded training step.
- **Measuring performance**: compile time versus steady-state time, and the compilation cache size.
- **Common pitfalls**, then **exercises and solutions**: three optimizers under one schedule, a
  linear probe, a custom gradient transformation, an epoch as one `jax.lax.scan`.

## How to run
- **Colab**: open the notebook with the badge above, keep the default CPU runtime, and run the
  cells from the top. The first cell must run before any other JAX code, because it sets the number
  of simulated CPU devices.
- **Local**: from the repository root, `uv sync`, then `uv run jupyter lab` and open
  `06_optax_and_scaling/06_optax_and_scaling.ipynb`.

## What has and has not been verified
The notebook was executed end to end at full size on an Apple Silicon CPU and its checks passed,
including the test-accuracy threshold of 0.8 for the full recipe and the comparison of sharded and
single-device gradients. It has not been run on Colab or on a GPU. The sharding section uses four
logical devices carved out of one CPU, so it verifies that the sharded program is correct; it has
not been run on real multi-GPU or TPU hardware and says nothing about speed-up. The timings the
notebook prints depend on the machine. The figures in `THEORY.md` are drawn with numpy to
illustrate concepts; they are not outputs of the notebook.

---
Previous: [05 · Pytrees and state](../05_pytrees_and_state/README.md) | Next: [07 · Flax NNX basics: an MLP on MNIST](../07_nnx_basics_mlp_mnist/README.md)
