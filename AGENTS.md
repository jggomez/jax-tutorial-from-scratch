# AGENTS.md

## 1. Project Overview & Tech Stack
A notebook course in English: JAX core, Flax NNX and Tunix, for people who already
use PyTorch or Keras. Python 3.12, uv, JAX, Flax NNX, Optax, Orbax, Grain.
Notebooks target Google Colab Pro; the local machine (CPU only) is for smoke tests.

## 2. Executable Commands
- Install: `uv sync` (add `--group vit` for the notebook 11 PyTorch cross-check)
- Dev: `uv run jupyter lab`
- Build notebooks: `uv run python tools/build_notebooks.py`
- Test (smoke-execute): `uv run python tools/build_notebooks.py --run [prefix ...]`
- Inspect outputs: `uv run python tools/show_outputs.py <prefix>`
- Tunix notebooks (12-16): `sh tools/setup_tunix_env.sh`, then
  `.venv-tunix/bin/python tools/build_notebooks.py --run 12`

## 3. Architecture & Coding Conventions
- One folder per lab, `<NN_name>/`: `<NN_name>.ipynb` (generated), `README.md`, `THEORY.md`,
  `figures/make_figures.py` and its PNGs (numpy + matplotlib only).
- Edit `src/<NN_name>.py` (jupytext percent format); never edit an `.ipynb`.
- Each notebook honours `SMOKE=1` to shrink data and steps.
- No `%pip` magics in sources; use the `subprocess` install pattern already there.
- Prose must match executed output. A notebook is "run" only if it was executed;
  record the real status in the README table.
- Plan and progress: `docs/jax-course/PLAN.md`.

## 4. Design & Persistent Memory
- No UI, so no `DESIGN.md`.
- Memory: `context/memory/MEMORY.md` (handoff state), `architecture.md`,
  `conventions.md` (verified API facts and traps), `log/`.
