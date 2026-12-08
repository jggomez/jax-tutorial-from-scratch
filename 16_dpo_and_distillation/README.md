# 16 · DPO and distillation (optional)

Two more ways to train a language model when you have neither a target answer for every prompt nor a reward function. In the first half you learn from preference pairs (a better and a worse answer) with DPO and its reference-free variant ORPO; in the second you distil a large teacher into a smaller student by matching next-token distributions. You compute both losses by hand, check them against Tunix, run `DPOTrainer` and `DistillationTrainer`, and measure what changed in the generated text.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jggomez/jax-tutorial-from-scratch/blob/main/16_dpo_and_distillation/16_dpo_and_distillation.ipynb)

| | |
|---|---|
| **Part** | 3 · Tunix |
| **Runtime** | L4 |
| **Prerequisites** | Notebook 13 (LoRA, `PeftTrainer`). Notebook 14 helps for the comparison with GRPO. |
| **Verification status** | smoke run (CPU, tiny model) |

## Files
- [`16_dpo_and_distillation.ipynb`](16_dpo_and_distillation.ipynb): the lab notebook.
- [`THEORY.md`](THEORY.md): the theory behind the lab, with derivations, diagrams and references.
- [`figures/`](figures/): the figures used in `THEORY.md` and the script that draws them.

## What the notebook covers
- **Four ways to fine-tune:** supervised, GRPO, DPO / ORPO and distillation compared by data, signal and memory.
- **The model, in float32:** why a `bfloat16` weight loses a learning-rate-sized update, and loading Qwen2.5-0.5B-Instruct with `load_dtype="float32"`.
- **The task: answer, do not chat:** synthetic preference pairs that differ only in style, with the chat template and the end-of-turn token applied by hand.
- **The DPO loss by hand:** $\delta$, $-\log\sigma(\beta\delta)$, the start value $\ln 2$, the role of $\beta$.
- **Data for the trainer:** the batch format, padding sides, measured length limits and silent truncation.
- **The response log-probability:** a direct forward pass, and why lengths make raw values incomparable.
- **Before training:** four style measurements on generated text.
- **DPO with Tunix:** LoRA model plus frozen reference, the logged metrics, and a check of the trainer against the by-hand formula.
- **ORPO: no reference model:** the same trainer with `algorithm="orpo"` and `ref_model=None`.
- **What changed in the text:** reply length, bare-number share, right results and spill-over to other questions.
- **Distillation:** soft targets and temperature on a real next-token distribution.
- **The loss by hand:** the mixed loss checked against `LogitStrategy.compute_loss`.
- **A student made from the teacher:** fewer layers, weights copied from evenly spaced teacher layers.
- **The corpus: what the teacher says:** training sequences written by the teacher.
- **Forward functions, and the padding problem:** zeroed logits and labels, because the strategy has no mask.
- **Training two students:** `alpha = 0.0` against `alpha = 0.5`, curves and results.
- **Common pitfalls, exercises, solutions:** including label smoothing and top-k distillation.

## How to run
**Colab:** open the notebook with the badge, pick an L4 GPU runtime and run from the top. The lab pins `google-tunix` 0.1.8; the first cell installs it and asks for a runtime restart, after which you run that cell again and continue.

**Local:** the Tunix labs need their own environment. From the repository root run `sh tools/setup_tunix_env.sh` (it creates `.venv-tunix`) and start Jupyter from that environment. Setting `SMOKE=1` swaps in a two-layer random model and a few steps.

## What has and has not been verified
The notebook was executed end to end on an Apple Silicon CPU with `SMOKE=1` and a two-layer Qwen2 with random weights in place of the pretrained model: every Tunix call ran and the mechanical checks passed (the first DPO loss equals $\ln 2$, the by-hand losses match the trainers, the teacher is unchanged). Nothing about the pretrained model, the learning curves, the hyperparameters or the effect on generated text is verified, and the full-size run has not been timed. Nothing in the course has been run on Colab or on a GPU yet. In smoke mode the replies are noise, as the notebook itself says: it checks the wiring, not the learning.

---
Previous: [15 · Agentic RL with a custom environment](../15_agentic_rl_custom_environment/README.md)
