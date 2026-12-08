# 08 · A CNN training pipeline: CIFAR-10 with Grain and Orbax

You learn the pieces of a real training pipeline around a convolutional network. You build a
small ResNet with batch normalization, feed it with a Grain input pipeline that augments
CIFAR-10 images, train it with gradient clipping, AdamW and a warmup-cosine schedule, save
and restore checkpoints with Orbax, and inspect the model and its per-class accuracy.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jggomez/jax-tutorial-from-scratch/blob/main/08_cnn_cifar10_pipeline/08_cnn_cifar10_pipeline.ipynb)

| | |
|---|---|
| **Part** | 2 · Flax NNX |
| **Runtime** | T4 |
| **Prerequisites** | Notebook 07 |
| **Verification status** | run (CPU) |

## Files
- [`08_cnn_cifar10_pipeline.ipynb`](08_cnn_cifar10_pipeline.ipynb): the lab notebook.
- [`THEORY.md`](THEORY.md): the theory behind the lab, with derivations, diagrams and references.
- [`figures/`](figures/): the figures used in `THEORY.md` and the script that draws them.

## What the notebook covers
- **Setup**: upgrades Flax if needed, installs Grain, Orbax and `datasets` when missing, prints versions.
- **The model: a small ResNet**: channels-last layout, `nnx.BatchNorm` and `nnx.BatchStat`, `nnx.List`, counting variables by kind, `nnx.display`.
- **Data with Grain**: a random-access source, shuffle, `random_map` augmentation (reflect pad, random crop, flip), batching, and a before-and-after image grid.
- **Optimizer, schedule and metrics**: `clip_by_global_norm`, `adamw`, `warmup_cosine_decay_schedule`, and a plot of the schedule.
- **Train and eval steps**: train and eval views with `deterministic` and `use_running_average`, and the batch-statistics update as a side effect of the forward pass.
- **Checkpointing with Orbax**: `CheckpointManager`, what to save for an exact resume, restoring through a template.
- **The training loop**: eight epochs with a checkpoint per epoch, loss and accuracy curves, test accuracy per class.
- **Restoring into a fresh model**: rebuild, restore, reproduce the saved accuracy, resume one step.
- **Faster input: prefetching**: `mp_prefetch` and timing the data pipeline alone.
- **Common pitfalls**, **Exercises** and **Solution sketches** (label smoothing, weight-decay mask, EMA of the parameters).

## How to run
- **Colab**: open the notebook with the badge, choose a T4 GPU runtime, and run from the top.
  If the first cell upgrades Flax, restart the session and run it again.
- **Local**: from the repository root, `uv sync` and then `uv run jupyter lab`. The notebook
  also runs on a CPU, slowly.

The notebook downloads CIFAR-10 from the Hugging Face Hub on first use and writes checkpoints
to a new temporary directory. Setting `SMOKE=1` shrinks the data to 2,000 training images and
one epoch.

## What has and has not been verified
This notebook has been executed end to end at full size on an Apple Silicon CPU and its
checks passed, including the assertion that test accuracy exceeds 0.80 and the check that a
freshly built model reproduces the saved accuracy after restoring. It has not been run on
Colab or on a GPU yet: the "about 5 minutes on a T4" figure in the notebook and the
`mp_prefetch` exercise, which needs a GPU runtime to be meaningful, are not verified.

---
Previous: [07 · Flax NNX basics](../07_nnx_basics_mlp_mnist/README.md) | Next: [09 · A character-level LSTM text generator](../09_char_lstm_text_generator/README.md)
