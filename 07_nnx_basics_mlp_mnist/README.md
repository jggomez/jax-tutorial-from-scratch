# 07 · Flax NNX basics: an MLP on MNIST

You learn the Flax NNX workflow end to end on the simplest possible problem: define a module,
train it, evaluate it, save it. You build a three-layer MLP with dropout, train it on MNIST
with AdamW inside an `nnx.jit` step, switch between train and eval views, save and restore
its state, and take the model apart into a graph definition and a state pytree. Every later
notebook, and Tunix itself, uses these same pieces.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jggomez/jax-tutorial-from-scratch/blob/main/07_nnx_basics_mlp_mnist/07_nnx_basics_mlp_mnist.ipynb)

| | |
|---|---|
| **Part** | 2 · Flax NNX |
| **Runtime** | CPU / T4 |
| **Prerequisites** | Part 1 (notebooks 01 to 06) |
| **Verification status** | run (CPU) |

## Files
- [`07_nnx_basics_mlp_mnist.ipynb`](07_nnx_basics_mlp_mnist.ipynb): the lab notebook.
- [`THEORY.md`](THEORY.md): the theory behind the lab, with derivations, diagrams and references.
- [`figures/`](figures/): the figures used in `THEORY.md` and the script that draws them.

## What the notebook covers
- **Setup**: upgrades Flax if the runtime has a version older than 0.12.5, prints versions and devices.
- **Why NNX**: what the object-oriented API adds over the pytrees of Part 1, with a PyTorch comparison table.
- **Defining a module**: an `MLP` with `nnx.Linear` and `nnx.Dropout`, `nnx.Rngs`, and a look at `nnx.Param` and `nnx.state`.
- **Data**: MNIST from the Hugging Face Hub as NumPy arrays, a small batch generator, a grid of samples.
- **Optimizer and metrics**: `nnx.Optimizer(model, optax.adamw(1e-3), wrt=nnx.Param)` and `nnx.MultiMetric`.
- **The training step**: `nnx.value_and_grad`, `optimizer.update(model, grads)` and `nnx.jit`.
- **Train and eval modes**: `nnx.view(model, deterministic=...)` and shared parameters.
- **The loop**: five epochs, with loss and accuracy curves for train and test.
- **Predicting**: a jitted `predict` and a grid of correct and wrong test digits.
- **Saving and restoring**: the state as a plain dict of arrays in an `.npz` file.
- **Under the hood: the functional bridge**: `nnx.split` and `nnx.merge` with plain `jax.jit`.
- **Common pitfalls**, **Exercises** and **Solutions** (schedule and clipping, `nnx.List` of blocks, confusion matrix, freezing a layer).

## How to run
- **Colab**: open the notebook with the badge, choose a CPU or T4 runtime, and run from the
  top. If the first cell upgrades Flax, restart the session and run it again.
- **Local**: from the repository root, `uv sync` and then `uv run jupyter lab`.

The notebook downloads MNIST from the Hugging Face Hub on first use. Setting `SMOKE=1`
shrinks the data and the number of epochs.

## What has and has not been verified
This notebook has been executed end to end at full size on an Apple Silicon CPU and its
checks passed, including the assertion that test accuracy exceeds 0.97 and the checks that
the restored model and the pure function reproduce the original predictions. It has not been
run on Colab or on a GPU yet, so the T4 runtime and the notebook's "under a minute" training
time are not verified there. The evaluation loop uses full batches of 256 only, so its test
metrics cover 9,984 of the 10,000 test images.

---
Previous: [06 · Optax and scaling up](../06_optax_and_scaling/README.md) | Next: [08 · A CNN training pipeline](../08_cnn_cifar10_pipeline/README.md)
