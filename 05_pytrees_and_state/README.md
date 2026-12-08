# 05 · Pytrees and state

You learn what a pytree is, the nested-container structure that every JAX library uses for
parameters and state, and how to work with it through `jax.tree`. You register your own classes as
pytrees, then bundle parameters, momentum buffers, a step counter and a random key into one explicit
state and train an MLP on a three-class spiral dataset in pure JAX, first with a Python loop and
then with the whole loop compiled by `jax.lax.scan`.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jggomez/jax-tutorial-from-scratch/blob/main/05_pytrees_and_state/05_pytrees_and_state.ipynb)

| | |
|---|---|
| **Part** | 1 · JAX core |
| **Runtime** | CPU |
| **Prerequisites** | Notebooks 01 to 04 |
| **Verification status** | run (CPU) |

## Files
- [`05_pytrees_and_state.ipynb`](05_pytrees_and_state.ipynb): the lab notebook.
- [`THEORY.md`](THEORY.md): the theory behind the lab, with derivations, diagrams and references.
- [`figures/`](figures/): the figures used in `THEORY.md` and the script that draws them.

## What the notebook covers
- **What is a pytree**: nested containers with array leaves; leaves and structure of an example tree.
- **The `jax.tree` toolbox**: `map` over one or several trees, `flatten` / `unflatten`,
  `ravel_pytree`, and `map_with_path` to treat weights and biases differently.
- **Your own classes as pytrees**: `NamedTuple`, and `register_dataclass` with data fields and
  static fields.
- **State without mutation**: a `TrainState` and a pure, jitted `train_step` with momentum and
  dropout; training an MLP on the spiral dataset, with plots of the data, the parameters per leaf,
  the metrics and the learned class regions.
- **Running the whole loop on the device**: the same training as one `jax.lax.scan`, compared with
  the Python loop.
- **Saving a pytree**: a minimal checkpoint round trip with `np.savez`.
- **Common pitfalls**, then **exercises and solutions**: global-norm clipping, parameter counts per
  key, L2 weight decay on weights only, an exponential moving average of the parameters.

## How to run
- **Colab**: open the notebook with the badge above, keep the default CPU runtime, and run the
  cells from the top.
- **Local**: from the repository root, `uv sync`, then `uv run jupyter lab` and open
  `05_pytrees_and_state/05_pytrees_and_state.ipynb`.

## What has and has not been verified
The notebook was executed end to end at full size on an Apple Silicon CPU and its checks passed,
including the assertion that the MLP exceeds 0.9 accuracy on the spiral data when evaluated without
dropout and the checkpoint round trip. It has not been run on Colab or on a GPU. The notebook prints
the largest difference between the loss curves of the Python loop and the `scan` loop; read that
number from your own run. The figures in `THEORY.md` are drawn with numpy to illustrate concepts;
they are not outputs of the notebook.

---
Previous: [04 · `vmap` and random numbers](../04_vmap_and_prng/README.md) | Next: [06 · Optax and scaling up](../06_optax_and_scaling/README.md)
