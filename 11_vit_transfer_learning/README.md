# 11 · Transfer learning with a Vision Transformer

You write a Vision Transformer in Flax NNX, load into it the weights of a checkpoint pretrained on ImageNet-21k and published as a `safetensors` file, and check the conversion numerically against the PyTorch model. You then adapt the model to a small image classification task (bean leaf diseases, three classes) in three ways that differ only in the NNX filter that selects the trained parameters: a linear probe, full fine-tuning, and LoRA written by hand and merged back into the weights. You compare test accuracy against the number of trained parameters.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jggomez/jax-tutorial-from-scratch/blob/main/11_vit_transfer_learning/11_vit_transfer_learning.ipynb)

| | |
|---|---|
| **Part** | 2 · Flax NNX |
| **Runtime** | L4 |
| **Prerequisites** | Notebooks 07, 08 and 10 |
| **Verification status** | smoke run (CPU) |

## Files
- [`11_vit_transfer_learning.ipynb`](11_vit_transfer_learning.ipynb): the lab notebook.
- [`THEORY.md`](THEORY.md): the theory behind the lab, with derivations, diagrams and references.
- [`figures/`](figures/): the figures used in `THEORY.md` and the script that draws them.

## What the notebook covers
- **Where pretrained JAX vision models come from**: the options today, and the plan of writing the architecture and loading published weights.
- **The Vision Transformer**: patch embedding as a strided convolution, class token, position embeddings, and `Attention`, `Block` and `ViT` modules named after the checkpoint.
- **Loading the pretrained weights**: `config.json` and `model.safetensors` from the Hub, PyTorch against Flax array layouts, a numerical cross-check against PyTorch, and a plot of position-embedding similarity.
- **The new task: bean leaf diseases**: the `beans` dataset, resizing and normalisation with the checkpoint's statistics, sample images.
- **One training function, three strategies**: filters in `nnx.Optimizer(..., wrt=)` and `nnx.DiffState`, and a `fit` function shared by all strategies.
- **Strategy 1 · Linear probe**: train the head only, and assert that the backbone did not change.
- **Strategy 2 · Full fine-tuning**: train every parameter with a small learning rate.
- **Strategy 3 · LoRA**: `LoRAParam`, `LoRALinear` on the query and value projections, a check that adding it leaves the output unchanged, and merging it into the kernels.
- **Comparison**: trained parameters, test accuracy and time per strategy, as a table and two plots.
- **Common pitfalls, exercises and references**: cached features, LoRA ranks, layer-wise learning rates, `nnx.LoRALinear`.

## How to run
**Colab.** Open the notebook with the badge, choose an L4 GPU runtime and run from the top. The first cell upgrades Flax if needed (then restart the runtime) and installs `datasets`, `huggingface_hub`, `safetensors` and `pillow` if they are missing. The checkpoint and the dataset are downloaded from the Hugging Face Hub and need no access request.

**Local.** From the repository root run `uv sync --group vit` and then `uv run jupyter lab`. The `vit` group adds `pillow`, `torch` and `transformers`; the last two are used only by the cross-check cell, which is skipped when they are missing. On a CPU, set `SMOKE=1` before starting Jupyter: the notebook then loads a tiny ViT, uses 72 images and trains one epoch per strategy.

## What has and has not been verified
This notebook was executed end to end on an Apple Silicon CPU in its smoke configuration only: the `WinKawaks/vit-tiny-patch16-224` checkpoint, a handful of images and one epoch. The code paths and the mechanical checks ran (shape-checked loading, the frozen backbone left untouched, LoRA with zero `B` leaving the features unchanged, identical predictions after merging). The cross-check against PyTorch runs only when `torch` and `transformers` are installed and is skipped otherwise. The full-size run with `google/vit-base-patch16-224-in21k` has not been executed, and its accuracy thresholds (above 0.80 for the probe, above 0.90 for the other two) are asserted only outside smoke mode, so they are not verified. Nothing has been run on Colab or on a GPU, so the runtime stated in the notebook is an estimate.

---
Previous: [10 · A GPT-style transformer from scratch](../10_transformer_minigpt/README.md) | Next: [12 · Tunix tour and inference](../12_tunix_tour_and_inference/README.md)
