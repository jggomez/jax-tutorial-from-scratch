# 09 · A character-level LSTM text generator

You train a recurrent language model that writes Shakespeare-like text one character at a
time. Along the way you write an LSTM cell by hand and unroll it with `jax.lax.scan`, rebuild
the model with Flax's `nnx.LSTMCell` and `nnx.RNN`, train a two-layer version on Tiny
Shakespeare, and generate text inside a single compiled `scan` with temperature and top-k
sampling.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jggomez/jax-tutorial-from-scratch/blob/main/09_char_lstm_text_generator/09_char_lstm_text_generator.ipynb)

| | |
|---|---|
| **Part** | 2 · Flax NNX |
| **Runtime** | T4 |
| **Prerequisites** | Notebooks 03 (`scan`), 07 and 08 |
| **Verification status** | smoke run (CPU) |

## Files
- [`09_char_lstm_text_generator.ipynb`](09_char_lstm_text_generator.ipynb): the lab notebook.
- [`THEORY.md`](THEORY.md): the theory behind the lab, with derivations, diagrams and references.
- [`figures/`](figures/): the figures used in `THEORY.md` and the script that draws them.

## What the notebook covers
- **Setup**: upgrades Flax if needed, prints versions and devices.
- **The task**: next-character prediction, with targets equal to the inputs shifted by one.
- **Data: Tiny Shakespeare**: download, character vocabulary, `encode` and `decode`, a 90/10 split, random windows of `SEQ_LEN + 1` characters.
- **Part 1 · An LSTM by hand**: `MyLSTMCell`, unrolling with `jax.lax.scan`, a small model trained for a few hundred steps, and its loss curve against the uniform-guess baseline.
- **Part 2 · The Flax version**: `nnx.LSTMCell` and `nnx.RNN`, a stacked `CharLSTM` with dropout and a single-step `step` method.
- **Training**: gradient clipping, AdamW with warmup and cosine decay, validation loss, perplexity and bits per character.
- **Generating text**: a compiled sampling loop, temperature and top-k, the next-character distribution at three temperatures, and a check that the model uses its memory.
- **Common pitfalls**, **Exercises** and a **solution sketch** for nucleus (top-p) sampling.

## How to run
- **Colab**: open the notebook with the badge, choose a T4 GPU runtime, and run from the top.
  If the first cell upgrades Flax, restart the session and run it again.
- **Local**: from the repository root, `uv sync` and then `uv run jupyter lab`. On a CPU the
  full run takes considerably longer than on a GPU.

The notebook downloads the Tiny Shakespeare text from GitHub. Setting `SMOKE=1` shrinks the
sequence length, batch size, model width and number of steps.

## What has and has not been verified
This notebook has only been smoke-run on a CPU: it executed end to end with tiny data and few
steps, so the code paths and the numerical checks ran (the loss falls, the validation loss
improves, nucleus sampling keeps the right tokens). The full-size training is not verified:
neither the assertion that the validation loss ends below 1.7 (a perplexity below 5.5),
nor the "about 3 minutes on a T4" figure. Nothing has been run on Colab or on a GPU yet.

---
Previous: [08 · A CNN training pipeline](../08_cnn_cifar10_pipeline/README.md) | Next: [10 · A GPT-style transformer from scratch](../10_transformer_minigpt/README.md)
