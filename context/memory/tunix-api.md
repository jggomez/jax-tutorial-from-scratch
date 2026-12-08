# Tunix 0.1.8 API notes

First written from the sdist source without running anything (2026-12-07). Since the
third session Tunix **is installed and runs locally** (`.venv-tunix`), so items are now
marked: **[run]** = executed here on CPU, **[read]** = read in source only.

## Install and local testing [run]
- Wheel exists only for cp312 manylinux x86_64 (Colab is fine). Requires
  `jax>=0.6.0,!=0.7.2,<0.11.1`, `flax>=0.12.5`, `qwix>=0.1.6`, `safetensors<0.8`.
  Extras: `[gpu]` = `jax[cuda12]` + tokamax + triton + jax-triton; `[cuda13]`.
- Mac build fix: the `'cstddef' file not found` error goes away with
  `SDKROOT=$(xcrun --show-sdk-path) CXXFLAGS="-isystem $SDKROOT/usr/include/c++/v1"`.
  `tools/setup_tunix_env.sh` creates `.venv-tunix` that way (resolved: jax 0.11.0,
  flax 0.12.8, qwix 0.1.10). There are three C++ extensions, and
  `tunix.dist_rl.worker._compression_ext` is imported at module level, so the
  "sdist on PYTHONPATH without building" idea does not work.
- `pip download --no-binary` tries to build; fetch the sdist URL from the PyPI JSON API.
- Smoke runs: `.venv-tunix/bin/python tools/build_notebooks.py --run 12`.
- Smoke model: `qwen2.ModelConfig(num_layers=2, embed_dim=64, hidden_dim=128,
  num_heads=2, head_dim=32, num_kv_heads=1, vocab_size=151936, rope_theta=1_000_000,
  norm_eps=1e-6, use_tied_embedding=True)` + real HF tokenizer. A fresh `Qwen2` has a
  unit-variance embedding (it then repeats its last input token) and **zero MLP
  kernels**; every notebook calls `randomize_for_smoke(model)` to fix both.
- The real Qwen2.5-0.5B loads and generates on the Mac CPU (8 GB): load 8-200 s,
  params bfloat16, about 1 s per decoding step at batch 1, peak RSS 3 GB.

## Corrections found by running (these replace what the sections below say)
- **Mesh must have Auto axes**: `jax.make_mesh((1, 1), ("fsdp", "tp"),
  axis_types=(jax.sharding.AxisType.Auto,) * 2)`. JAX 0.11 defaults to Explicit, and the
  pretrained model then fails on its first forward with `ShardingTypeError` in the
  embedding gather. (The random smoke model does not show this.) Use
  `with jax.set_mesh(mesh):`; `with mesh:` is deprecated.
- `Sampler(return_logits=True)` raises `AttributeError: 'Qwen2' object has no attribute
  'num_embed'`. Use `return_logprobs=True` or a direct forward pass.
- **QLoRA**: `weight_qtype="nf4"` on Qwen2 attention projections fails at the first
  forward (`Einsum` does `jnp.astype` on the quantized weight: `TypeError ... WithAux`).
  Works on the MLP (`nnx.Linear`): use two `qwix.LoraRule`s, NF4 for
  `.*gate_proj|.*up_proj|.*down_proj`, plain LoRA for attention. uint4 codes take one
  byte each in memory (3.6x smaller than float32 measured, not 8x).
- Qwix intercepts only the model's top-level `__call__`: calling a submodule of a LoRA
  model directly gives the output **without** the adapter.
- `qwix.apply_lora_to_model` returns a new model; the base model is untouched.
  LoRA variables are named `<weight>_lora_a` / `<weight>_lora_b` next to the weight
  (`w` for Einsum, `kernel` for Linear); delta = `alpha/rank * tensordot(a, b, axes=1)`.
- PeftTrainer: batches can be dicts; `with_loss_fn(fn)` may return a plain scalar.
  Metrics: `trainer.metrics_logger.get_metric_history("", "loss", "train"|"eval")`; the
  first eval runs before any training step.
- GRPO: all metrics live in `engine.actor_trainer.metrics_logger` under prefixes
  `rewards` (`<fn.__name__>`, `score/mean`, `sum`, ...), `completions` (`mean_length`),
  `actor` (`loss`, `kl`, `pg_clipfrac`, `entropy`, ...). The external logger callback
  gets raw per-sample arrays (`buffer.metrics[name] = (values, op)`), including
  `completions` and `prompts` text. The actor object passed in is trained in place
  (`engine.actor_trainer.model is actor`). Reward fns also receive `mode` and
  `trajectory_ids` kwargs.
- Issue #3290 confirmed: a NaN reward is added as 0 in the per-sample sum; the logged
  per-function mean skips NaN and `rewards/nonfinite_frac` stays 0, so nothing shows it.
- Issue #2398 also touches single-turn GRPO: rows of one batch differ, but every step
  reuses key 0. All notebooks patch `Sampler.__call__` to draw a fresh seed.

## Top-level exports (`import tunix`)
`CacheConfig, ClusterConfig, RLTrainingConfig, RolloutConfig, TrainingConfig, Role,
Sampler, Tokenizer, TokenizerAdapter, PeftTrainer, MetricsLogger, MetricsLoggerOptions,
CheckpointManager, RLEngine (RLCluster is an alias), GRPOConfig, GRPOLearner, RewardFn,
PPOConfig, PPOLearner, AgenticGRPOConfig, AgenticGRPOLearner, DPOTrainer,
DPOTrainingConfig, ORPOTrainer, DistillationTrainer, DistillationTrainingConfig`.

## Models
- `from tunix.models.automodel import AutoModel, ModelSource`
  `model, path = AutoModel.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", mesh)`
  (default source Hugging Face, safetensors; downloads to `$TMP/models/<id>` unless
  `model_download_path=`). kwargs: `load_dtype="bfloat16"`, config overrides.
  Gemma 3 is GCS-only; Gemma 1/2 via Kaggle needs conversion. Qwen is ungated: use it.
- Name to config: `qwen2.5-0.5b-instruct` -> `tunix.models.qwen2.model.ModelConfig
  .qwen2p5_0p5b_instruct()` (24 layers, embed 896, 14 heads, head_dim 64, 2 kv heads).
  Also `qwen3_0p6b`, `gemma3_270m_it`, `gemma3_1b_it`, llama3.x.
- Default sharding uses mesh axes `('fsdp', 'tp')`: single GPU mesh is
  `jax.make_mesh((1, 1), ('fsdp', 'tp'))`. Run model code under `with mesh:`.
- Forward: `logits, cache = model(input_tokens, positions, cache, attention_mask)`
  with `attention_mask` [B, L, L]. `model.get_model_input()` gives dummy inputs.
- Qwen2 layer names for LoRA regex: `q_proj, k_proj, v_proj, o_proj` (Einsum),
  `gate_proj, up_proj, down_proj` (nnx.Linear).

## Tokenizer and sampling
- `Tokenizer(tokenizer_type="huggingface", tokenizer_path=<hf id or dir>, add_bos=False,
  add_eos=False)` or pass a `transformers` tokenizer; both get wrapped in
  `TokenizerAdapter` (`encode, decode, bos_id, eos_id, pad_id, apply_chat_template`).
- `Sampler(transformer=model, tokenizer=tok, cache_config=CacheConfig(cache_size=,
  num_layers=, num_kv_heads=, head_dim=))`.
  `out = sampler(input_strings=[...], max_generation_steps=, max_prompt_length=,
  temperature=0.0, top_p=None, top_k=None, seed=None, echo=False, return_logits=False,
  return_logprobs=False, eos_tokens=None)` -> `SamplerOutput(text, logits, tokens,
  padded_prompt_tokens, logprobs, ...)`. No top_p and no beam -> greedy.
  `prompt + max_generation_steps` must fit in `cache_size`.
- Trap (issue #2398): `seed=None` becomes `PRNGKey(0)` on every call, so repeated calls
  with the same prompt return the same sample. Pass a new seed per call.

## LoRA / QLoRA (Qwix)
```python
provider = qwix.LoraProvider(module_path=".*q_proj|.*v_proj|...", rank=16, alpha=32.0)
# QLoRA: add weight_qtype="nf4", tile_size=256
lora_model = qwix.apply_lora_to_model(base, provider, rngs=nnx.Rngs(0), **base.get_model_input())
```
Tunix's own helper then calls `tunix.rl.reshard.reshard_model_to_mesh(lora_model, mesh)`.
`tunix.sft.utils.is_lora_enabled(model)`; LoRA weights are `nnx.LoRAParam`.

## PeftTrainer (SFT)
- `PeftTrainer(model, optax_tx, TrainingConfig(eval_every_n_steps=, max_steps=,
  checkpoint_root_directory=None, metrics_logging_options=None,
  gradient_accumulation_steps=None, data_sharding_axis=("fsdp",)))`.
  Trains only `LoRAParam` when LoRA is present, else all `Param`.
- Batches: any pytree; default flow is `peft_trainer.TrainingInput(input_tokens,
  input_mask)` + `trainer.with_gen_model_input_fn(fn)` where `fn` returns the kwargs of
  the loss: `input_tokens, input_mask, positions, attention_mask`
  (`tunix.sft.utils.build_positions_from_mask`, `make_causal_attn_mask`).
  Default loss = next-token NLL over all non-pad tokens (prompt included).
  `with_loss_fn(fn, has_aux=False)` replaces it; `fn(model, **inputs)`.
- `trainer.train(train_ds, eval_ds=None)`; iterables of batches. With a checkpoint
  directory it resumes and skips already-trained batches.
- History for plots: `trainer.metrics_logger.get_metric_history("", "loss", "train")`
  (prefix is `TrainingConfig.metrics_prefix`, default ""); also `"perplexity"`,
  `"grad_norm"`; mode `"eval"` for eval loss. `MetricsLoggerOptions(log_dir=...)` adds
  TensorBoard (and tries wandb).
- Hooks: `tunix.sft.hooks.TrainingHooks` (all six methods abstract),
  `trainer.with_training_hooks(...)`.

## GRPO (single turn)
```python
cluster_config = ClusterConfig(
    role_to_mesh={Role.ACTOR: mesh, Role.REFERENCE: mesh, Role.ROLLOUT: mesh},
    rollout_engine="vanilla", offload_to_cpu=False,
    training_config=RLTrainingConfig(actor_optimizer=tx, eval_every_n_steps=, max_steps=,
        mini_batch_size=None, train_micro_batch_size=None, rollout_micro_batch_size=None),
    rollout_config=RolloutConfig(max_tokens_to_generate=, max_prompt_length=,
        kv_cache_size=, temperature=0.9, top_p=1.0, top_k=None, seed=None,
        return_logprobs=False))
engine = RLEngine(actor=lora_model, reference=base_model, tokenizer=tok, cluster_config=cluster_config)
learner = GRPOLearner(rl_engine=engine, algo_config=GRPOConfig(num_generations=4,
    num_iterations=1, beta=0.04, epsilon=0.2), reward_fns=[fn1, fn2])
learner.train(train_ds)   # closes the engine when done
```
- `RLTrainingConfig.gradient_accumulation_steps` must stay None; `max_steps` must be set.
- CLI convention: `kv_cache_size = max_prompt_length + max_tokens_to_generate + 256`;
  the actor is LoRA applied on the reference model so they share the backbone.
- Dataset: iterable of dicts with `"prompts"` plus any extra columns; values must be
  NumPy arrays (the learner does `np.repeat` on each leaf with `jax.tree.map`, so Python
  lists of strings break). Extra columns reach reward functions as keyword arguments.
- Reward function: `fn(prompts, completions, **kwargs) -> list[float]`, one per
  completion. Only kwargs named in the signature are passed unless it has `**kwargs`.
  Rewards of several functions are summed. Logged as `rewards/<fn.__name__>` plus
  `rewards/{sum,mean,std,min,max}`; names `sum, mean, std, min, max, nonfinite_frac`
  are reserved. A NaN from a reward function counts as 0 (issue #3290).
- Metrics for plots: `engine.with_external_metrics_logger(callback)`; the callback gets a
  `MetricsBuffer` with `.metrics` (name -> (values, agg_fn)), `.mode`, `.global_steps`.
  Trainer metrics: `kl`, `pg_clipfrac`, loss.

## Agentic RL
- `from tunix.rl.agentic.environments.base_environment import BaseTaskEnv, EnvStepResult`
  Subclass and implement `_initial_observation()` and `_step_impl(action) ->
  EnvStepResult(observation, reward, done, info)`. The base class counts steps and
  truncates at `max_steps` (`info["truncated"]=True`). The learner builds it as
  `env_class(single_example, group_id=, pair_index=, **env_kwargs)`; the first positional
  argument is `task`. Optional `final_reward_fn` (zero-arg) is added at episode end.
- `TaskEnvironment` (single turn; `reward_fn(task=, action=)`), `ToolEnvironment(task,
  tool_map=, reward_fn=, max_steps=10)`.
- Agents: `tunix.rl.agentic.agents.base_agent.ConversationAgentBase(system_prompt)`;
  implement `update_from_model(response) -> agent_types.Action(action=...)` and append an
  `agent_types.Step(chat_completions=, action=, model_response=)` to `self.trajectory.steps`
  (copy `model_agent.ModelAgent`, which is the single-turn default). Default
  `_observation_to_messages` turns a dict with `"prompts"` or `"question"`, or a plain
  string, into a user message. `tool_agent.ToolAgent(system_prompt,
  tool_parser_name="qwen", tool_map={name: ToolClass})` parses tool calls; no tool call
  means a synthetic `finish` call.
- Tools: subclass `tunix.rl.agentic.tools.base_tool.BaseTool(name, description)`,
  implement `get_json_schema()` and `apply(**kwargs) -> ToolOutput(name=, output=|error=)`.
  Instances are immutable after `__init__`. Example: `calculator_tool.py`.
- Learner: `AgenticGRPOLearner(rl_engine=, algo_config=AgenticGRPOConfig(num_generations=,
  system_prompt=, max_response_length=, max_concurrency=, episode_timeout=, beta=, epsilon=),
  reward_fns=None, chat_parser=parser.QwenChatTemplateParser(tokenizer, enable_thinking=...),
  agent_class=, agent_kwargs=, env_class=, env_kwargs=)`; default `reward_mode="env"`
  (environment rewards, plus `reward_fns` if given).
  Required: `RolloutConfig.return_logprobs=True` and
  `RolloutConfig.max_tokens_to_generate == algo_config.max_response_length`.
- **Read and run for notebook 15 [run]** (smoke model; the items marked *real* also with
  the pretrained model on CPU):
  - `TrajectoryCollectEngine(agent, env, model_call=fn)` runs without a tokenizer: `fn(messages,
    env, **kw)` returns `base_rollout.RolloutOutput(text=[...], logits=None, tokens=[...],
    left_padded_prompt_tokens=..., logprobs=None)`. `await engine.collect(mode="Trajectory")`
    gives the trajectory: per-step `reward`, `mc_return` (gamma 1.0), `trajectory.reward` =
    undiscounted sum, `status` (`SUCCEEDED`, `MAX_STEPS_REACHED`, `MAX_CONTEXT_LIMIT_REACHED`,
    `FAILED`...). Used in 15 to test envs with scripted policies. In a notebook run it in a
    helper thread with `asyncio.run`.
  - `final_reward_fn` is added to the last step, also when the episode was truncated.
  - The learner's GRPO reward is `trajectory_reward` (sum of step rewards). `reward_fns` are
    added on top and get as `completions` only the **first** assistant message; with them the
    logger has `rewards/env` + `rewards/<fn>`; without them only `rewards/mean|sum|...`.
  - `max_response_length` is the token budget of the whole episode after the prompt: sampled
    tokens **and** environment messages (about 21-27 tokens each with Qwen's template). Each
    turn may generate what is left of it. When it runs out the episode ends without the env
    step, so the last action is not scored (*real*: gave a rambling episode a better return).
  - An action payload of `None` is replaced by `[]` before `env.step`. Use a dict.
  - Task fields reach the env (and `ToolEnvironment.reward_fn`) as 1-element NumPy arrays.
  - Batch rules (`_train_impl`): `full_batch_size` = rows of the first batch; all later batches
    must have the same size; `mini_batch_size`, `train_micro_batch_size` default to it and must
    divide it; rollout micro batch is forced to 1 (one model call per turn, batch 1).
    `group_id // full_batch_size` is the training step; `pair_index` is the episode in a group.
  - Metrics: `generation/completions/mean_length` = sampled (trained) tokens per episode,
    `.../mean_raw_length` = all tokens after the prompt; `actor/kl`, `actor/loss`.
  - `QwenChatTemplateParser(tunix_tokenizer, enable_thinking=True)` works with the Tunix
    `Tokenizer`; `parse(messages, add_generation_prompt=, is_first_msg=)` equals
    `apply_chat_template` for a system+user prompt. Consecutive `tool` messages render as one
    user turn with several `<tool_response>` blocks.
  - `ToolAgent`: system message = `system_prompt + tools_prompt` with no separator; reads the
    first user message from `"question"` (the learner needs `"prompts"`: give both columns); a
    reply without a tool call becomes a synthetic `finish` (dict arguments, no crash).
    `ToolManager` builds tools as `cls(name=<dict key>, description=cls.__doc__)`; several
    calls in one turn run in parallel threads (order of the tool messages not fixed).
  - The random smoke model never emits the end token, so its first turn eats the budget. 15
    caps each turn at 6 tokens in smoke mode inside the `Sampler.__call__` patch.
  - *real*, CPU: with the prompt of notebook 15 the pretrained model uses `<guess>` tags and
    follows hints but moves one number at a time from 15; with the tool prompt it writes a
    correct `<tool_call>` and then answers with the unit price, not the total. One agentic
    training step (1 task x 2 episodes) ran end to end.
  - absl warnings (one per clipped episode) are silenced with
    `absl.logging.set_verbosity(absl.logging.ERROR)`.
- Issue #2398: with the vanilla rollout every episode is sampled with `PRNGKey(0)`, all
  generations in a group are identical and GRPO never learns. Workaround from the issue:
  wrap `tunix.generate.sampler.Sampler.__call__` to pass an incrementing `seed` when
  `seed is None`.
- Issue #2050: `ToolEnvironment._extract_llm_answer` crashes on an explicit `finish` tool
  call (arguments arrive as a JSON string). Workaround: subclass and `json.loads` strings.
- Issues #686/#884 are asyncio errors when loading Gemma through Orbax in a notebook
  (workaround reported there: `await asyncio.sleep(0)` after loading). Not relevant to
  the Qwen safetensors path; mention only as a note.

## DPO / ORPO and distillation [run]
- `DPOTrainer(model, ref_model, optimizer, DPOTrainingConfig(algorithm="dpo"|"orpo",
  beta=0.1, lambda_orpo=0.1, label_smoothing=, max_prompt_length=, max_response_length=,
  eval_every_n_steps=, max_steps=), tokenizer=tok)`; `tunix.ORPOTrainer` is an alias (pass
  `ref_model=None`). Batches: dicts with `prompts`, `chosen_responses`, `rejected_responses`
  (lists of strings) or pre-tokenised `TrainingInput`. `trainer.train(train, eval)` under
  `jax.set_mesh`.
- Strings are tokenised as given: apply the chat template to the prompt yourself and end each
  response with `<|im_end|>`. Truncation is silent and keeps the **first** tokens (a short
  `max_prompt_length` cuts off the question). Response mask = `ids != pad_id` (Qwen pad is
  `<|endoftext|>`). `dpo_trainer.process_dpo_record(record, tokenizer, max_prompt, max_resp)`
  shows the arrays (prompt left-padded, responses right-padded).
- History: `loss`, `rewards/margin` (= beta*delta), `rewards/accuracy`, `rewards/chosen`,
  `rewards/rejected`, `log_probs/chosen`, `log_probs/rejected`, train and eval; ORPO also
  `odds_ratio`. First loss is ln 2 with LoRA (actor == reference); accuracy at step 0 is
  rounding noise; `perplexity` = exp(loss), meaningless. A by-hand loss from summed response
  log-probs matches the trainer's last eval loss when `max_steps % eval_every_n_steps == 0`.
- `DistillationTrainer(student_model, teacher_model, strategy, optimizer,
  DistillationTrainingConfig(...))`; `tunix.distillation.strategies.LogitStrategy(
  student_forward_fn, teacher_forward_fn, labels_fn, temperature=2.0, alpha=0.5,
  distill_top_k=0)`; forward fns are `fn(model, input_tokens, input_mask) -> logits`, labels_fn
  `(input_tokens, input_mask) -> one-hot [B, L, V]`. Batches: `peft_trainer.TrainingInput`.
  `with_loss_fn` is not supported. Trains all `Param` of the student.
- `LogitStrategy` has **no padding mask** (plain `jnp.mean` over all positions). Workaround
  in 16: zero the logits of both models and the labels at padded positions.
- Only `loss` reaches the history (train = mixed loss, eval = hard cross-entropy only);
  `distill/*` aux metrics are computed but not logged.
- A student with fewer layers: `dataclasses.replace(teacher.config, num_layers=k)` +
  `nnx.update(student.<part>, nnx.state(teacher.<part>))` for embedder, final_norm, layers.
- `AutoModel.from_pretrained(id, mesh, load_dtype="float32")` works. Needed for full
  fine-tuning (bfloat16 rounds small updates away), and on the Mac CPU float32 generation is
  several times faster than bfloat16.

## Notebook design agreed for 12-16 (all written)
- Model `Qwen/Qwen2.5-0.5B-Instruct` everywhere (ungated, fits an L4).
- 12 tour + inference: mesh, AutoModel, parameter breakdown plot, chat template, Sampler,
  greedy vs temperature (next-token distribution plot from `return_logits`), compile vs
  steady-state timing and throughput vs batch size plots, the seed trap.
- 13 LoRA/QLoRA: synthetic "order text -> JSON" task with exact-match metric, Qwix,
  PeftTrainer, loss curve, before/after bars, trainable-parameter plot.
- 14 GRPO: synthetic arithmetic with `<answer>` format; format + correctness rewards
  tested in plain Python; hand-computed group advantages plot; reward curves.
- 15 agentic: custom multi-turn number-guessing `BaseTaskEnv` + agent, tested offline with
  scripted policies; a custom tool with `ToolAgent`/`ToolEnvironment`; workarounds above.
- 16 DPO + logit distillation (optional), synthetic preference pairs.
- Install cell: `google-tunix==0.1.8` plus `jax[cuda12]` in the same JAX range when a GPU
  is present (Colab's preinstalled JAX is newer); restart the runtime after installing.
