# Architecture: jax-tutorial

- Sources are flat: `src/<NN_name>.py`, 01-06 JAX core, 07-11 Flax NNX, 12-16 Tunix (all written).
- One folder per lab at the root, `<NN_name>/`: the generated `<NN_name>.ipynb`, `README.md`,
  `THEORY.md` (detailed theory, Mermaid + LaTeX) and `figures/` (`make_figures.py` + PNGs).
- GitHub: `jggomez/jax-tutorial-from-scratch` (public since 2026-12-08), branch `main`.
- `tools/build_notebooks.py`: converts sources to `<NN_name>/<NN_name>.ipynb`; `--run <prefix>`
  executes them with `SMOKE=1` into `.smoke/`. `tools/show_outputs.py <prefix>` prints outputs.
- Every notebook reads `SMOKE = os.environ.get("SMOKE") == "1"` to shrink data and steps.
- Install cells use `subprocess` + `importlib.metadata` checks, not `%pip` magics
  (jupytext would turn commented magics into real ones and run them locally).
- Local env: uv, Python 3.12, JAX 0.12.1, Flax 0.12.12, CPU only (M1, 8 GB).
  Dependency group `vit` adds torch + transformers for the notebook 11 cross-check.
- Target runtime: Colab Pro (L4/A100); Kaggle TPU v5e-8 as fallback for Tunix RL.
- Part 3 has its own env, `.venv-tunix` (google-tunix 0.1.8, jax 0.11.0, flax 0.12.8), made by
  `tools/setup_tunix_env.sh`. Run its notebooks with `.venv-tunix/bin/python tools/build_notebooks.py --run 12`.
  Full-size run: `env -u SMOKE .venv-tunix/bin/python -m jupyter nbconvert --to notebook --execute
  --ExecutePreprocessor.timeout=7200 --output-dir .full <name>/<name>.ipynb`.
