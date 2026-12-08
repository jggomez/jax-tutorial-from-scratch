# 14 · GRPO and reward functions

You train a language model with reinforcement learning instead of target answers. You write reward functions in plain Python and test them without a model, compute GRPO's group advantages by hand and check them against Tunix, and run Tunix's `GRPOLearner` with a LoRA actor on an arithmetic task whose reply must be exactly `<answer>N</answer>`.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jggomez/jax-tutorial-from-scratch/blob/main/14_grpo_reward_functions/14_grpo_reward_functions.ipynb)

| | |
|---|---|
| **Part** | 3 · Tunix |
| **Runtime** | L4 / A100 |
| **Prerequisites** | Notebooks 12 (sampling and the seed trap) and 13 (LoRA). |
| **Verification status** | smoke run (CPU, tiny model) |

## Files
- [`14_grpo_reward_functions.ipynb`](14_grpo_reward_functions.ipynb): the lab notebook.
- [`THEORY.md`](THEORY.md): the theory behind the lab, with derivations, diagrams and references.
- [`figures/`](figures/): the figures used in `THEORY.md` and the script that draws them.

## What the notebook covers
- **From targets to rewards**: the rollout, reward, advantage, update loop; GRPO against PPO; the Tunix classes involved.
- **The task**: synthetic arithmetic problems with a strict output format and no dataset of correct replies.
- **Reward functions**: the Tunix signature, `format_reward` and `correctness_reward`, unit tests on hand-written cases, and a wrapper for rewards that cannot score a sample (issue #3290).
- **Group advantages by hand**: the standardised advantage in NumPy, checked against `tunix.rl.advantages`, and PPO's clipped objective.
- **Fixing the seed before training**: the patch for the sampler's key-0 default (issue #2398).
- **Models**: a frozen reference and an actor made of the reference plus LoRA adapters (Qwix).
- **The dataset**: batches as dictionaries of NumPy arrays, with extra columns for the reward functions.
- **Before training**: a greedy baseline on held-out problems.
- **Wiring the engine**: `RolloutConfig`, `RLTrainingConfig`, `ClusterConfig`, `GRPOConfig`, `RLEngine`, `GRPOLearner`.
- **What happened**: reward, completion-length, KL and clipping curves; sampled completions; the NaN check.
- **After training**: greedy evaluation before and after GRPO.
- **Common pitfalls, exercises and solutions**.

## How to run
Colab: open the notebook with the badge, choose an L4 or A100 GPU runtime, and run from the top. The lab pins `google-tunix` 0.1.8: the first cell installs it and asks you to restart the runtime (Runtime > Restart session); after the restart, run the cells again from the top.

Local: from the repository root run `sh tools/setup_tunix_env.sh`, which creates `.venv-tunix` with Tunix built for your machine, and run the notebook with that environment. Setting `SMOKE=1` switches to a two-layer random model and four training steps.

## What has and has not been verified
The notebook was executed end to end on a CPU with `SMOKE=1`, which replaces the pretrained model by a two-layer Qwen2 with random weights: every Tunix call ran and the mechanical checks passed (the reward tests, the advantages against Tunix's own function, the NaN-counts-as-zero check). Nothing about the pretrained model, the learning curves, the hyperparameters or the before/after accuracy is verified, and the notebook has not been run on Colab or on a GPU. The runtime given in the notebook is an estimate.

---
Previous: [13 · LoRA and QLoRA fine-tuning](../13_lora_qlora_finetuning/README.md) | Next: [15 · Agentic RL with a custom environment](../15_agentic_rl_custom_environment/README.md)
