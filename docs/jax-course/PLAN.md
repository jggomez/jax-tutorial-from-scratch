# PLAN: JAX course (basics to advanced, Flax NNX, Tunix)

## Scope
A notebook course in English for someone who already uses PyTorch or Keras.
Target runtime: Colab Pro (Kaggle TPU v5e-8 as fallback). The community tool
(RewardLab) is out of scope; it gets its own repo and plan after the course.

## Layout
- `pyproject.toml`: uv, Python 3.12, local CPU environment for smoke tests.
- `README.md`: course map, runtime per notebook, verification status.
- One folder per lab, `01_...` to `16_...`: notebook, `README.md`, `THEORY.md`, `figures/`.
  01-06 JAX core, 07-11 Flax NNX, 12-16 Tunix.
- `tools/build_notebooks.py`: converts `src/<NN_name>.py` (jupytext percent) to `<NN_name>/<NN_name>.ipynb`.

Every notebook: Goal, Prerequisites, Runtime, install + versions cell, short
"coming from PyTorch/Keras" theory, code, exercises, common pitfalls. A
`SMOKE` flag shrinks data and steps so it runs quickly on CPU.

## Tracks (all done by the main agent, in order)
| Milestone | Notebooks | Content |
|---|---|---|
| M0 | - | repo scaffold, README, notebook template |
| M1 | 01-06 | arrays, autodiff, jit + control flow, vmap + PRNG, pytrees, Optax + sharding |
| M2 | 07-09 | NNX MLP on MNIST, CNN pipeline (Grain, Orbax), char-level LSTM generator |
| M3 | 10-11 | miniGPT from scratch, ViT transfer learning (PyTorch weights to NNX) |
| M4 | 12-16 | Tunix: inference, LoRA/QLoRA, GRPO rewards, agentic RL env, DPO/distillation |

## Constraints
- Flax NNX current API only (`nnx.Optimizer(model, tx, wrt=nnx.Param)`,
  `optimizer.update(model, grads)`, `nnx.view`, `nnx.List`).
- Modern JAX API only (`jax.random.key`, `jax.tree.map`, `jax.set_mesh`).
- Tunix notebooks pin `google-tunix==0.1.8` and its JAX range (`jax<0.11.1`);
  other notebooks use the runtime's versions and print them in the first cell.
- Tunix workarounds documented in place: issues #2398, #2050, #686/#884.

## Verification
- Notebooks 01-09: executed locally on CPU with `SMOKE=True` through
  `uv run jupyter nbconvert --execute`; exit code 0 required.
- Notebooks 10-16 need a GPU and cannot be executed locally. They are marked
  "not yet run on GPU" in the README until run on Colab Pro by the owner.
- No notebook is reported as working unless it was actually executed.

## Progress (2026-12-07)
- Done: M0, M1 (01-06), M2 and M3 written (07-11). All eleven pass
  `tools/build_notebooks.py --run` (smoke, CPU). Full-size runs done: 06, 07.
- Pending verification: full-size 08 (CPU run was in progress), 09; 10 and 11
  on a Colab GPU. Their non-smoke accuracy asserts are unverified guesses.
- Next: M4 (Tunix, 12-16). Pin `google-tunix==0.1.8`, `jax<0.11.1`.
- Requested by the owner: every notebook (existing and new) gets plots
  (loss curves, comparisons, visualisations) and a References section.

## Progress (2026-12-07, second session)
- Done: plots and a References section in notebooks 01-11; all eleven pass the smoke
  run again. Full-size 08 verified on CPU (test accuracy 0.869).
- Next: M4 (Tunix 12-16), written from `context/memory/tunix-api.md`.

## Progress (2026-12-07, third session)
- Tunix 0.1.8 builds on the Mac (`tools/setup_tunix_env.sh`, env `.venv-tunix`), so the
  "cannot be executed locally" line above no longer holds for smoke runs of 12-16.
- Done: 12, 13, 14 written; smoke pass with a two-layer random Qwen2. 12 also passes at
  full size on CPU with the real model. 13-14 full-size behaviour is untested.
- Next: 15 (agentic RL), 16 (DPO + distillation).

## Progress (2026-12-07, fourth session)
- Done: 15 (agentic RL: guessing-game env + agent, tool agent) and 16 (DPO/ORPO, logit
  distillation) written; both pass the smoke run. All sixteen notebooks now exist.
- Memory fix in 16 applied 2026-12-08 (smoke passes; real-model memory not measured).
- Pending: Colab runs of 09-16.
