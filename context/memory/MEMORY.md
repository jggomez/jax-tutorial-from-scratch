# MEMORY: jax-tutorial

## Active Handoff State
- **Last host:** Claude Code, 2026-12-08 (fifth session). Git repo initialised 2026-12-08; GitHub repo
  `jggomez/jax-tutorial-from-scratch` (private) requested by the owner. A hook forbids
  commits on `main`: work on `feature/*` branches and open a pull request.
- **Task:** JAX course (plan: `docs/jax-course/PLAN.md`; status table: `README.md`).
- **Repo:** pull request 1 (`feature/course-labs` to `main`) holds the whole course: one
  folder per lab with notebook, `README.md`, `THEORY.md` and `figures/`. The owner merges.
  Theory docs were written by subagents from the sources; 160 reference URLs link-checked;
  Mermaid/LaTeX rendering on GitHub not checked in a browser.
- **Done:** all sixteen notebooks are written. 15 and 16 were added this session in
  `src/`, built to their lab folders, and both **pass the smoke run**
  (`.venv-tunix/bin/python tools/build_notebooks.py --run 15 16`; 69 s and 52 s).
  - 15: guessing-game `BaseTaskEnv` + `ConversationAgentBase`, scripted players through
    Tunix's `TrajectoryCollectEngine`, token-budget figure, `AgenticGRPOLearner`, then
    `BaseTool`/`ToolAgent`/`ToolEnvironment` with the #2050 fix and a short tool training.
    Its pieces (env, agent, tool call, one training step) were also run with the real
    Qwen2.5-0.5B on CPU in scratch scripts; the notebook itself only in smoke mode.
  - 16: DPO by hand + `DPOTrainer`, ORPO, then `LogitStrategy`/`DistillationTrainer` with a
    layer-dropped student; loads the model in float32. Real model checked only for the
    float32 load and the default answer style ("17 + 25 equals 42.").
  - Full-size hyperparameters, runtimes and learning results of 13-16 are untested.
- **Next steps, in order:**
  1. **Memory fix in 16: applied 2026-12-08, smoke passes (63 s), not measured on the real
     model.** `train_student` now returns `(student, losses)` with `losses` a dict of
     arrays (`train`, `eval`, `kl_message`); the trainer dies with the call, `gc.collect()`
     after each run, `del student_probe` after its statistics. Before the fix a reduced
     real-model run reached 13 GB on the Mac (estimate at full size: about 15 GB on GPU).
     The first Colab run of 16 should watch GPU memory to confirm the saving.
  2. Reduced real-model runs: `scratchpad/make_reduced.py` was a throwaway; recreate it if
     needed (patch the size constants, run nbconvert without `SMOKE`). **Do not run float32
     full fine-tuning of the real model on the Mac** (8 GB; the owner may be recording the
     screen): check memory first, or leave it for Colab.
  3. **LoRA training of 13 does not fit the Mac either (tried 2026-12-08).** A reduced script
     run (batch 4, 40 steps, default bfloat16 load) passed the first ten code cells with the
     real model (load, dataset, prompt, baseline evaluation 0.0 exact match, LoRA applied,
     8,798,208 trainable parameters), then the first training step pushed swap from 7 to
     13 GB with the process at 17% CPU; it was killed after 13 minutes with no step logged.
     An RSS limit does **not** guard this on macOS (RSS stayed near 340 MB while memory went
     to the compressor and swap): watch `sysctl vm.swapusage` instead. Leave real-model
     training of 13-16 for Colab.
  5. **Open review findings in the sources (not fixed, owner to decide):** 08 restores
     `latest_step()` while Orbax keeps the two *best* checkpoints (assert may fail if the
     last epoch is not among them); 15 lines 834-837 assume every episode logs an env step
     (false at full size if a first turn exhausts the token budget); 03 `newton_sqrt` uses
     an absolute 1e-6 tolerance in float32 and would not stop for large targets; 07
     evaluates 9,984 of 10,000 test images; 05 exercise 3 solution never calls its helper;
     06 line 362 mentions a Kaggle TPU "used later" that no lab uses; GPU runtimes quoted
     in 10, 11, 14 are estimates.
  4. Owner runs 09-16 on Colab Pro and reports errors (install cell never executed).
- **How 12-16 are built:** same install cell; `mesh` with Auto axes; `load_model()` +
  `randomize_for_smoke()`; `SMOKE` shrinks steps; asserts on mechanical facts in both modes;
  sections Goal, Prerequisites, Runtime, Install, theory with a comparison table, code,
  plots, Common pitfalls, Exercises, Solutions, References, Next link.
- **Out of scope here:** the RewardLab app (separate repo and plan after the course).

## Key Architecture & Conventions Summary
- Sources are `src/<NN_name>.py` (jupytext percent); each builds to its lab folder
  `<NN_name>/<NN_name>.ipynb`, beside `README.md`, `THEORY.md` and `figures/`.
  Never edit the `.ipynb` directly.
  See [architecture.md](./architecture.md).
- Two local environments: `.venv` (parts 1-2) and `.venv-tunix` (part 3).
- Course text and code in English; chat with the owner in Spanish.
- Verified API facts and traps: [conventions.md](./conventions.md).
- Tunix 0.1.8 API, with what was run and what was only read: [tunix-api.md](./tunix-api.md).

## Recent Daily Logs Index
- [2026-12-08.md](./log/2026-12-08.md)
- [2026-12-07.md](./log/2026-12-07.md)
