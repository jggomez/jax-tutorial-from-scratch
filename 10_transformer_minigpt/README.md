# 10 · A GPT-style transformer from scratch

You build a decoder-only transformer language model from `nnx.Linear`, `nnx.Embed` and `nnx.LayerNorm` only. You train a byte-pair-encoding tokenizer on Tiny Shakespeare, write causal multi-head self-attention by hand and test that it cannot see the future, assemble pre-norm blocks with tied input and output embeddings, and train with AdamW, a weight-decay mask, gradient clipping and a warmup-cosine schedule. Then you generate text twice, with a full forward pass per token and with a key-value cache, check that both give the same logits, and compare their speed.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jggomez/jax-tutorial-from-scratch/blob/main/10_transformer_minigpt/10_transformer_minigpt.ipynb)

| | |
|---|---|
| **Part** | 2 · Flax NNX |
| **Runtime** | L4 |
| **Prerequisites** | Notebooks 07 to 09 |
| **Verification status** | smoke run (CPU) |

## Files
- [`10_transformer_minigpt.ipynb`](10_transformer_minigpt.ipynb): the lab notebook.
- [`THEORY.md`](THEORY.md): the theory behind the lab, with derivations, diagrams and references.
- [`figures/`](figures/): the figures used in `THEORY.md` and the script that draws them.

## What the notebook covers
- **From recurrence to attention**: what changes with respect to the LSTM of lab 09, the GPT layout, and the `Config` of the smoke and full models.
- **Tokenization: byte-pair encoding**: a BPE vocabulary trained with the `tokenizers` library, the round-trip check, and batches of input and shifted target windows.
- **Causal self-attention, by hand**: queries, keys and values from one projection, the causal mask, several heads, and a test that earlier outputs ignore a change at the last position.
- **The transformer block and the model**: MLP, pre-norm `Block`, the `GPT` module with learned position embeddings and weight tying, and the parameter count.
- **Training**: AdamW with decay on matrices only, clipping, linear warmup and cosine decay (plotted), the training loop, and training against validation loss.
- **Generation, the slow way**: temperature and top-k sampling inside `jax.lax.scan` with a fixed-size buffer.
- **Generation with a KV cache**: per-layer caches of keys and values, a check that cached and full logits agree, generated text, and tokens per second for both methods.
- **Looking at attention**: the weights of the heads of one layer as heatmaps, with asserts that rows sum to 1 and nothing attends to the future.
- **Common pitfalls, exercises and references**: `nnx.MultiHeadAttention`, sinusoidal and rotary positions, `bfloat16`, a larger corpus, batched sampling with `vmap`.

## How to run
**Colab.** Open the notebook with the badge, choose an L4 GPU runtime and run from the top. The first cell upgrades Flax if the preinstalled version is older than 0.12.5 and then asks for a runtime restart; it also installs `tokenizers` if it is missing.

**Local.** From the repository root run `uv sync` and then `uv run jupyter lab`. The notebook downloads the Tiny Shakespeare text (about 1 MB), so it needs a network connection. On a CPU, set `SMOKE=1` in the environment before starting Jupyter: the model shrinks to 2 layers of width 64 with a context of 32 tokens and trains for 30 steps.

## What has and has not been verified
This notebook was executed end to end on an Apple Silicon CPU in its smoke configuration only: a tiny model and 30 training steps. The code paths and the numerical checks ran (the causality test, validation loss below its initial value, cached logits equal to full logits, the attention-weight asserts). The full-size training (6 layers, width 384, 4,000 steps) has not been run, so the loss curves, the overfitting behaviour described in the text, the quality of the generated text and the speed-up of the KV cache at full size are not verified. Nothing has been run on Colab or on a GPU, so the runtime stated in the notebook is an estimate.

---
Previous: [09 · A character-level LSTM text generator](../09_char_lstm_text_generator/README.md) | Next: [11 · Transfer learning with a Vision Transformer](../11_vit_transfer_learning/README.md)
