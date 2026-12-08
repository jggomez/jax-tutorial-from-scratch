# Conventions and verified facts: jax-tutorial

## Notebook format
Goal, Prerequisites, Runtime, setup/versions cell, short theory with a PyTorch/Keras
comparison table, code, Common pitfalls, Exercises, Solutions, link to next notebook.
Owner also wants plots and a References section in each one.
Every claim in the prose must match executed output; include asserts on results.

## Flax NNX 0.12.12 (verified by running)
- `nnx.Optimizer(model, tx, wrt=nnx.Param)`; `optimizer.update(model, grads)`.
- Modes via `nnx.view(model, deterministic=..., use_running_average=...)`.
- A new module has dropout active: calling it without `rngs` raises ValueError.
- Lists of layers must be `nnx.List`; a plain list raises ValueError.
- Freezing: pass the same filter to `nnx.Optimizer(..., wrt=f)` and
  `nnx.value_and_grad(fn, argnums=nnx.DiffState(0, f))`. Filters: a Variable
  subclass, `nnx.PathContains("head")`, `nnx.Any(...)`.
- `optax.multi_transform` with NNX needs a label *function*, not a dict
  (the optimizer's tree is an `nnx.State`).
- `nnx.RNN` cannot be called inside a `jax.lax.scan` body ("different trace
  level"); call `rnn.cell(carry, x)` directly for single-step generation.
- `nnx.jit(static_argnums=...)` works; keyword args to jitted fns can fail
  ("could not be resolved to positions"): pass positionally.
- `nnx.Embed` returns NaN for out-of-range indices.
- `variable[...] = array` assigns; `nnx.to_pure_dict` / `nnx.replace_by_pure_dict`.
- Orbax: `ocp.CheckpointManager` + `StandardSave/StandardRestore` on `nnx.state(...)`.
- Grain: `MapDataset.source(src).shuffle(seed).random_map(fn, seed).batch(n, drop_remainder=True)`.

## JAX 0.12.1
- `jax.random.key`, `jax.tree.map`, `jax.set_mesh`, `jax.config.update("jax_num_cpu_devices", 4)`.
- Scan length must be static: `partial(jax.jit, static_argnames=...)`.
- Use `functools.partial(jax.jit, ...)` rather than `jax.jit(static_argnums=...)` as a
  decorator factory, for older Colab JAX versions.

## Data and checkpoints
- `datasets` v4: use `dataset.with_format("numpy")[:]`, not `dataset["col"].astype`.
- HF ViT weights: read `model.safetensors` with `safetensors.numpy.load_file`
  (stable v4 key names; strip a `vit.` prefix). transformers v5 renamed state-dict keys.

## Tunix 0.1.8 (runs locally since the third session)
Details and run/read status per item: [tunix-api.md](./tunix-api.md). The traps that cost
time: mesh needs `AxisType.Auto`; `return_logits=True` breaks on Qwen2; NF4 only on MLP
modules; Qwix adapters apply only through the model's top-level call; a fresh `Qwen2`
has zero MLP kernels. Known issues to document: #2398, #2050, #686/#884, #3290.
