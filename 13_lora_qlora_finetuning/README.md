# 13 · LoRA and QLoRA fine-tuning

You teach a small chat model (Qwen2.5-0.5B-Instruct) a task it cannot do out of the box: turning a coffee order written in plain English into JSON with one exact schema. You add LoRA adapters with Qwix, train them with Tunix's `PeftTrainer` and a loss that counts only the answer tokens, measure the result with an exact-match metric, repeat the training on 4-bit NF4 base weights (QLoRA), and save and reload the adapter.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jggomez/jax-tutorial-from-scratch/blob/main/13_lora_qlora_finetuning/13_lora_qlora_finetuning.ipynb)

| | |
|---|---|
| **Part** | 3 · Tunix |
| **Runtime** | L4 |
| **Prerequisites** | Notebook 11 (LoRA written by hand) and notebook 12 (model loading, tokenizer, sampler) |
| **Verification status** | smoke run (CPU, tiny model) |

## Files
- [`13_lora_qlora_finetuning.ipynb`](13_lora_qlora_finetuning.ipynb): the lab notebook.
- [`THEORY.md`](THEORY.md): the theory behind the lab, with derivations, diagrams and references.
- [`figures/`](figures/): the figures used in `THEORY.md` and the script that draws them.

## What the notebook covers
- **Install**: the same pinned install cell as notebook 12.
- **The pieces**: supervised fine-tuning, LoRA and QLoRA, and the PyTorch `peft` equivalents of each Qwix and Tunix call.
- **Model and tokenizer**: the loading code of notebook 12.
- **The task: coffee orders to JSON**: a generated dataset with disjoint train and eval sets, the training text with its end-of-turn token, and a plot of sequence lengths to choose `MAX_LENGTH`.
- **The metric, and the model before training**: valid JSON and exact match, measured by generation.
- **Adding LoRA with Qwix**: `LoraProvider`, `apply_lora_to_model`, the `LoRAParam` variables, a check that the adapted model starts identical to the base model, and the trainable-parameter count by rank and by adapted modules.
- **Batches and the loss**: `with_gen_model_input_fn`, `with_loss_fn`, and the completion-masked loss.
- **Training with `PeftTrainer`**: optimizer and schedule, loss curves from the metrics logger, and asserts that the frozen weight did not change.
- **The model after training**: the metric again, before against after.
- **QLoRA: 4-bit frozen weights**: `weight_qtype="nf4"`, the Tunix 0.1.8 limitation on Qwen2's attention projections, the two-rule setup, the measured memory ratio and logit change, and a short training run.
- **Saving and loading the adapter**: the `LoRAParam` arrays in a `safetensors` file.
- **Common pitfalls, exercises and solutions**: the share of answer tokens in a batch, and merging the adapters into the base weights.

## How to run
**Colab.** Open the notebook with the badge, choose an L4 GPU runtime and run from the top. The lab pins `google-tunix` 0.1.8. The first cell installs it together with a compatible JAX and then asks you to **restart the runtime** (Runtime > Restart session); after the restart, run the notebook again from the top.

**Local.** The Tunix labs do not use the main `uv` environment. From the repository root run `sh tools/setup_tunix_env.sh`, which creates `.venv-tunix`, and start Jupyter from that environment. Setting `SMOKE=1` switches to a two-layer model with random weights, a small dataset and a few steps.

## What has and has not been verified
This notebook was executed end to end only in smoke mode (`SMOKE=1`) on a CPU, with a two-layer Qwen2 with random weights in place of the pretrained model. Every Qwix and Tunix call ran and the mechanical checks passed: the adapted model starts equal to the base model, the eval loss goes down, the frozen weight is unchanged, and the adapter round-trips through the file. Nothing about the pretrained model is verified: not the learning curves, the hyperparameters, the runtime, or the full-size assertion that exact match exceeds 0.9 after training. Nothing has been run on Colab or on a GPU.

---
Previous: [12 · Tunix tour and inference](../12_tunix_tour_and_inference/README.md) | Next: [14 · GRPO and reward functions](../14_grpo_reward_functions/README.md)
