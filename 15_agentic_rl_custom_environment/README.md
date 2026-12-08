# 15 · Agentic RL with a custom environment

You train a language model on a task that takes several turns. You write an environment and an agent for a number guessing game, test them without a model by running Tunix's own episode loop with scripted players, train with `AgenticGRPOLearner`, and then give an agent a tool of your own with `BaseTool`, `ToolAgent` and `ToolEnvironment`.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jggomez/jax-tutorial-from-scratch/blob/main/15_agentic_rl_custom_environment/15_agentic_rl_custom_environment.ipynb)

| | |
|---|---|
| **Part** | 3 · Tunix |
| **Runtime** | L4 / A100 |
| **Prerequisites** | Notebook 14 (GRPO, reward functions, group advantages, the seed patch). |
| **Verification status** | smoke run (CPU, tiny model) |

## Files
- [`15_agentic_rl_custom_environment.ipynb`](15_agentic_rl_custom_environment.ipynb): the lab notebook.
- [`THEORY.md`](THEORY.md): the theory behind the lab, with derivations, diagrams and references.
- [`figures/`](figures/): the figures used in `THEORY.md` and the script that draws them.

## What the notebook covers
- **From one answer to an episode**: single-turn against agentic RL, the Gymnasium correspondence, and the split between agent and environment.
- **The game**: `GuessEnv` (a `BaseTaskEnv`) with its reward table, and `GuessAgent`, which parses `<guess>N</guess>`.
- **Test without a model**: `TrajectoryCollectEngine` with scripted policies (binary search, counting, random, chatty) and assertions on their returns.
- **How an episode becomes training data**: one token sequence per episode, loss on the sampled tokens only, and the episode token budget `max_response_length`.
- **The seed patch**: why the key-0 default (issue #2398) makes all episodes of a group identical.
- **Models**: frozen reference plus LoRA actor, and a model wrapped as a greedy player.
- **The dataset**: tasks as dictionaries of NumPy arrays; the secret reaches the environment, not the model.
- **Wiring the learner**: `AgenticGRPOConfig`, `AgenticGRPOLearner`, and what `reward_fns` receive in a multi-turn episode.
- **What happened**: return, win rate, turn outcomes and KL, rebuilt from the environment's own episode log.
- **After training**: greedy play over the secrets against the scripted players.
- **Giving the agent a tool**: a price-lookup tool, the tool-call format, the `finish` crash (issue #2050) and its fix, and a short training run with the tool classes.
- **Common pitfalls, exercises and solutions**.

## How to run
Colab: open the notebook with the badge, choose an L4 or A100 GPU runtime, and run from the top. The lab pins `google-tunix` 0.1.8: the first cell installs it and asks you to restart the runtime (Runtime > Restart session); after the restart, run the cells again from the top.

Local: from the repository root run `sh tools/setup_tunix_env.sh`, which creates `.venv-tunix` with Tunix built for your machine, and run the notebook with that environment. Setting `SMOKE=1` switches to a two-layer random model, three training steps and turns capped at 6 tokens.

## What has and has not been verified
The notebook was executed end to end on a CPU with `SMOKE=1`, which replaces the pretrained model by a two-layer Qwen2 with random weights: every Tunix call ran and the mechanical checks passed (the scripted-player assertions, the episode bookkeeping, the `finish` crash and its fix). Nothing about the pretrained model, the learning curves, the hyperparameters or any improvement from training is verified, and the notebook has not been run on Colab or on a GPU; the notebook itself says the full-size run has not been timed. The two remarks about the pretrained model's behaviour come from small CPU checks described in the notebook, not from a full run.

---
Previous: [14 · GRPO and reward functions](../14_grpo_reward_functions/README.md) | Next: [16 · DPO and distillation (optional)](../16_dpo_and_distillation/README.md)
