# JAX tutorial from scratch

A hands-on course of sixteen labs for people who already train models in
PyTorch or Keras and want to learn JAX, Flax NNX and Tunix. It starts at
`jax.grad` on a scalar function and ends with post-training of a language
model.

```mermaid
flowchart LR
    subgraph P1["Part 1 · JAX core"]
        direction TB
        L01["01 arrays"] --> L02["02 autodiff"] --> L03["03 jit"] --> L04["04 vmap, PRNG"] --> L05["05 pytrees"] --> L06["06 Optax, sharding"]
    end
    subgraph P2["Part 2 · Flax NNX"]
        direction TB
        L07["07 MLP"] --> L08["08 CNN pipeline"] --> L09["09 LSTM"] --> L10["10 miniGPT"] --> L11["11 ViT transfer"]
    end
    subgraph P3["Part 3 · Tunix"]
        direction TB
        L12["12 inference"] --> L13["13 LoRA, QLoRA"] --> L14["14 GRPO"] --> L15["15 agentic RL"] --> L16["16 DPO, distillation"]
    end
    P1 --> P2 --> P3
```

- **Part 1 · JAX core (01-06):** arrays, autodiff, `jit`, `vmap`, random keys,
  pytrees, Optax, sharding.
- **Part 2 · Flax NNX (07-11):** an MLP, a CNN pipeline, a character-level LSTM
  text generator, a GPT-style transformer, and ViT transfer learning.
- **Part 3 · Tunix (12-16):** LLM inference, LoRA/QLoRA fine-tuning, GRPO with
  custom reward functions, agentic RL with your own environment, DPO and
  distillation.

## What is in each lab

Every lab is one numbered folder with the same three things:

| File | What it is |
|---|---|
| `README.md` | What the lab covers, its runtime, how to run it and what has been verified. |
| `<lab>.ipynb` | The notebook: short theory, code, plots, common pitfalls, exercises with solutions. |
| `THEORY.md` | The theory behind the lab in detail: derivations, diagrams, figures and references. |
| `figures/` | The figures of `THEORY.md` and `make_figures.py`, the script that draws them. |

Read `THEORY.md` before the notebook if the topic is new to you, or beside it
when a cell uses a formula you want to see derived.

## Course map

| # | Lab | Open | Runtime | Status |
|---|---|---|---|---|
| 01 | [JAX for PyTorch and Keras users](01_jax_for_pytorch_users/README.md) | [notebook](01_jax_for_pytorch_users/01_jax_for_pytorch_users.ipynb) · [theory](01_jax_for_pytorch_users/THEORY.md) · [Colab](https://colab.research.google.com/github/jggomez/jax-tutorial-from-scratch/blob/main/01_jax_for_pytorch_users/01_jax_for_pytorch_users.ipynb) | CPU | run (CPU) |
| 02 | [Automatic differentiation](02_autodiff/README.md) | [notebook](02_autodiff/02_autodiff.ipynb) · [theory](02_autodiff/THEORY.md) · [Colab](https://colab.research.google.com/github/jggomez/jax-tutorial-from-scratch/blob/main/02_autodiff/02_autodiff.ipynb) | CPU | run (CPU) |
| 03 | [`jit` and control flow](03_jit_and_control_flow/README.md) | [notebook](03_jit_and_control_flow/03_jit_and_control_flow.ipynb) · [theory](03_jit_and_control_flow/THEORY.md) · [Colab](https://colab.research.google.com/github/jggomez/jax-tutorial-from-scratch/blob/main/03_jit_and_control_flow/03_jit_and_control_flow.ipynb) | CPU | run (CPU) |
| 04 | [`vmap` and random numbers](04_vmap_and_prng/README.md) | [notebook](04_vmap_and_prng/04_vmap_and_prng.ipynb) · [theory](04_vmap_and_prng/THEORY.md) · [Colab](https://colab.research.google.com/github/jggomez/jax-tutorial-from-scratch/blob/main/04_vmap_and_prng/04_vmap_and_prng.ipynb) | CPU | run (CPU) |
| 05 | [Pytrees and state](05_pytrees_and_state/README.md) | [notebook](05_pytrees_and_state/05_pytrees_and_state.ipynb) · [theory](05_pytrees_and_state/THEORY.md) · [Colab](https://colab.research.google.com/github/jggomez/jax-tutorial-from-scratch/blob/main/05_pytrees_and_state/05_pytrees_and_state.ipynb) | CPU | run (CPU) |
| 06 | [Optax and scaling up](06_optax_and_scaling/README.md) | [notebook](06_optax_and_scaling/06_optax_and_scaling.ipynb) · [theory](06_optax_and_scaling/THEORY.md) · [Colab](https://colab.research.google.com/github/jggomez/jax-tutorial-from-scratch/blob/main/06_optax_and_scaling/06_optax_and_scaling.ipynb) | CPU | run (CPU) |
| 07 | [Flax NNX basics: an MLP on MNIST](07_nnx_basics_mlp_mnist/README.md) | [notebook](07_nnx_basics_mlp_mnist/07_nnx_basics_mlp_mnist.ipynb) · [theory](07_nnx_basics_mlp_mnist/THEORY.md) · [Colab](https://colab.research.google.com/github/jggomez/jax-tutorial-from-scratch/blob/main/07_nnx_basics_mlp_mnist/07_nnx_basics_mlp_mnist.ipynb) | CPU / T4 | run (CPU) |
| 08 | [A CNN training pipeline: CIFAR-10 with Grain and Orbax](08_cnn_cifar10_pipeline/README.md) | [notebook](08_cnn_cifar10_pipeline/08_cnn_cifar10_pipeline.ipynb) · [theory](08_cnn_cifar10_pipeline/THEORY.md) · [Colab](https://colab.research.google.com/github/jggomez/jax-tutorial-from-scratch/blob/main/08_cnn_cifar10_pipeline/08_cnn_cifar10_pipeline.ipynb) | T4 | run (CPU) |
| 09 | [A character-level LSTM text generator](09_char_lstm_text_generator/README.md) | [notebook](09_char_lstm_text_generator/09_char_lstm_text_generator.ipynb) · [theory](09_char_lstm_text_generator/THEORY.md) · [Colab](https://colab.research.google.com/github/jggomez/jax-tutorial-from-scratch/blob/main/09_char_lstm_text_generator/09_char_lstm_text_generator.ipynb) | T4 | smoke run (CPU) |
| 10 | [A GPT-style transformer from scratch](10_transformer_minigpt/README.md) | [notebook](10_transformer_minigpt/10_transformer_minigpt.ipynb) · [theory](10_transformer_minigpt/THEORY.md) · [Colab](https://colab.research.google.com/github/jggomez/jax-tutorial-from-scratch/blob/main/10_transformer_minigpt/10_transformer_minigpt.ipynb) | L4 | smoke run (CPU) |
| 11 | [Transfer learning with a Vision Transformer](11_vit_transfer_learning/README.md) | [notebook](11_vit_transfer_learning/11_vit_transfer_learning.ipynb) · [theory](11_vit_transfer_learning/THEORY.md) · [Colab](https://colab.research.google.com/github/jggomez/jax-tutorial-from-scratch/blob/main/11_vit_transfer_learning/11_vit_transfer_learning.ipynb) | L4 | smoke run (CPU) |
| 12 | [Tunix tour and inference](12_tunix_tour_and_inference/README.md) | [notebook](12_tunix_tour_and_inference/12_tunix_tour_and_inference.ipynb) · [theory](12_tunix_tour_and_inference/THEORY.md) · [Colab](https://colab.research.google.com/github/jggomez/jax-tutorial-from-scratch/blob/main/12_tunix_tour_and_inference/12_tunix_tour_and_inference.ipynb) | L4 | run (CPU) |
| 13 | [LoRA and QLoRA fine-tuning](13_lora_qlora_finetuning/README.md) | [notebook](13_lora_qlora_finetuning/13_lora_qlora_finetuning.ipynb) · [theory](13_lora_qlora_finetuning/THEORY.md) · [Colab](https://colab.research.google.com/github/jggomez/jax-tutorial-from-scratch/blob/main/13_lora_qlora_finetuning/13_lora_qlora_finetuning.ipynb) | L4 | smoke run (CPU, tiny model) |
| 14 | [GRPO and reward functions](14_grpo_reward_functions/README.md) | [notebook](14_grpo_reward_functions/14_grpo_reward_functions.ipynb) · [theory](14_grpo_reward_functions/THEORY.md) · [Colab](https://colab.research.google.com/github/jggomez/jax-tutorial-from-scratch/blob/main/14_grpo_reward_functions/14_grpo_reward_functions.ipynb) | L4 / A100 | smoke run (CPU, tiny model) |
| 15 | [Agentic RL with a custom environment](15_agentic_rl_custom_environment/README.md) | [notebook](15_agentic_rl_custom_environment/15_agentic_rl_custom_environment.ipynb) · [theory](15_agentic_rl_custom_environment/THEORY.md) · [Colab](https://colab.research.google.com/github/jggomez/jax-tutorial-from-scratch/blob/main/15_agentic_rl_custom_environment/15_agentic_rl_custom_environment.ipynb) | L4 / A100 | smoke run (CPU, tiny model) |
| 16 | [DPO and distillation (optional)](16_dpo_and_distillation/README.md) | [notebook](16_dpo_and_distillation/16_dpo_and_distillation.ipynb) · [theory](16_dpo_and_distillation/THEORY.md) · [Colab](https://colab.research.google.com/github/jggomez/jax-tutorial-from-scratch/blob/main/16_dpo_and_distillation/16_dpo_and_distillation.ipynb) | L4 | smoke run (CPU, tiny model) |

Status legend:

- **run (CPU)**: executed end to end at full size; its accuracy checks passed.
- **smoke run (CPU)**: executed end to end with tiny data and few steps. The
  code paths and numerical checks ran (for example KV-cache equivalence in 10
  and PyTorch-to-NNX weight agreement in 11), but the full-size training and
  the accuracy thresholds it asserts have **not** been verified yet.
- **smoke run (CPU, tiny model)**: Part 3 only. Executed end to end with
  `SMOKE=1` and `google-tunix==0.1.8`, with a two-layer Qwen2 of **random
  weights** in place of the pretrained model (and the real tokenizer). Every
  Tunix call in the notebook ran and the mechanical checks passed. Nothing
  about the pretrained model is verified: its answers, the learning curves,
  the hyperparameters and the accuracy thresholds are untested estimates.

Runs of 01-11 used JAX 0.12.1, Flax 0.12.12 and Optax 0.2.9; runs of 12-16
used google-tunix 0.1.8 with JAX 0.11.0, Flax 0.12.8 and Qwix 0.1.10. All on
an Apple Silicon CPU. Notebook 12 was run at full size with the real
Qwen2.5-0.5B-Instruct model (its checks passed; its timing figures are CPU
numbers). The install cell of the Tunix notebooks, which only acts on Colab,
has not been executed. Nothing has been run on Colab or on a GPU yet.
For notebook 15, the environment, the agent, the tool classes and one training
step were also tried with the real model on the CPU in separate scripts, not by
running the notebook. A reduced real-model run of notebook 16 was stopped: it
needed about 13 GB of memory on an 8 GB machine. The notebook no longer keeps
the two distillation trainers and the probe student alive; the memory use
after that change has not been measured with the real model. Notebooks 01-05
were run in smoke mode only; they are small enough that smoke and full differ
just in loop lengths.

## How to run

The notebooks are written for **Google Colab** (Kaggle works too). Use the
Colab link of a lab, pick the runtime listed above, and run the cells from the
top. Each notebook prints its library versions in the first cells and installs
anything Colab is missing.

To run the CPU labs locally:

```bash
uv sync
uv run jupyter lab
```

The Tunix labs (12-16) need their own environment, because Tunix 0.1.8
requires an older JAX than the rest of the course uses:

```bash
sh tools/setup_tunix_env.sh                                  # creates .venv-tunix
.venv-tunix/bin/python tools/build_notebooks.py --run 12     # smoke-run lab 12
```

## Repository layout

```
01_jax_for_pytorch_users/ ... 16_dpo_and_distillation/   one folder per lab
src/                    the notebooks' sources, one jupytext .py per lab
tools/                  build_notebooks.py, show_outputs.py, setup_tunix_env.sh
docs/, context/         the course plan and working notes
```

## Editing the notebooks

The notebooks are generated from plain Python sources in `src/` (jupytext
percent format), which are easier to review and diff. Edit the source, then
rebuild; do not edit an `.ipynb` by hand.

```bash
uv run python tools/build_notebooks.py            # rebuild every notebook
uv run python tools/build_notebooks.py --run 07   # rebuild and execute lab 07 in smoke mode
uv run python tools/show_outputs.py 07            # print the outputs of that run
uv run python 07_nnx_basics_mlp_mnist/figures/make_figures.py   # redraw a lab's theory figures
```

Smoke mode (`SMOKE=1`) shrinks datasets and step counts so a notebook finishes
in seconds on a CPU. It checks that the code runs, not that the model reaches
its full accuracy.

## Versions

- Parts 1 and 2 use the runtime's JAX and need Flax 0.12.5 or newer.
- Part 3 pins `google-tunix==0.1.8`, which requires Python 3.12+ and
  `jax<0.11.1`. Those notebooks install their own pinned versions.
