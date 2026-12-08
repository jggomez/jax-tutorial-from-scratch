# %% [markdown]
# # 14 · GRPO and reward functions
#
# **Goal.** Train a language model with reinforcement learning instead of
# target answers. You will write reward functions in plain Python, test them
# without a model, compute GRPO's group advantages by hand, and run Tunix's
# `GRPOLearner` on an arithmetic task with a strict output format.
#
# **Prerequisites.** Notebooks 12 (sampling and the seed trap) and 13 (LoRA).
#
# **Runtime.** L4 or A100 GPU, around 20 minutes. Training speed is set by
# text generation: every step first samples a batch of answers. The smoke
# configuration uses a two-layer random model and four steps; it checks the
# wiring, not the learning.

# %% [markdown]
# ## Install
#
# Same cell as notebook 12. **Restart the runtime after the install.**

# %%
import importlib.metadata as metadata
import os
import shutil
import subprocess
import sys

TUNIX_VERSION = "0.1.8"
JAX_RANGE = ">=0.6.0,!=0.7.2,<0.11.1"


def installed_version(package):
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


if installed_version("google-tunix") != TUNIX_VERSION:
    jax_package = "jax[cuda12]" if shutil.which("nvidia-smi") else "jax"
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", f"google-tunix=={TUNIX_VERSION}", jax_package + JAX_RANGE]
    )
    print("Tunix was installed. Restart the runtime (Runtime > Restart session) and run this cell again.")
else:
    print("google-tunix", TUNIX_VERSION, "is already installed")

# %%
import itertools
import math
import re
import time

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import optax
import qwix
from flax import nnx

import tunix
from tunix.generate import sampler as sampler_lib
from tunix.models.automodel import AutoModel
from tunix.models.qwen2 import model as qwen2
from tunix.rl import advantages as tunix_advantages

SMOKE = os.environ.get("SMOKE") == "1"
print("tunix", metadata.version("google-tunix"), "| jax", jax.__version__, "| flax", metadata.version("flax"))
print("devices", jax.devices())

# %% [markdown]
# ## From targets to rewards
#
# Supervised fine-tuning (notebook 13) needs the right answer for every
# prompt. Often you do not have it, but you can **score** an answer: the
# code compiles, the JSON parses, the number is correct, the reply is short.
# Reinforcement learning trains from that score alone.
#
# The loop:
#
# 1. **Rollout.** The current model (the *policy*, or *actor*) samples several
#    answers to each prompt.
# 2. **Reward.** Your functions give each answer a number.
# 3. **Advantage.** Each reward is compared with the others for the same
#    prompt.
# 4. **Update.** The probability of answers with positive advantage goes up,
#    the probability of the others goes down.
#
# **GRPO** (Group Relative Policy Optimization) is PPO without a value
# network. PPO trains a second model, the critic, to predict the expected
# reward, and uses it as the baseline to compare against. GRPO takes the
# baseline from the data: it samples a **group** of $G$ answers per prompt and
# uses the group's mean reward.
#
# | | PPO | GRPO |
# |---|---|---|
# | Baseline | learned critic | mean reward of the group |
# | Models in memory | actor + critic | actor (+ frozen reference) |
# | Samples per prompt | 1 or more | $G \ge 2$, required |
# | Staying close to the start | clipping | clipping + KL penalty to a reference model |
#
# In Tunix the pieces are:
#
# | Piece | Class |
# |---|---|
# | Sampling settings | `RolloutConfig` |
# | Optimizer and step counts | `RLTrainingConfig` |
# | Which model runs on which mesh | `ClusterConfig` |
# | Actor, reference, sampler and trainer together | `RLEngine` |
# | The algorithm | `GRPOLearner` with a `GRPOConfig` |
# | The task | your dataset and your reward functions |

# %% [markdown]
# ## The task
#
# Arithmetic with a strict output format: the whole reply must be
# `<answer>N</answer>`, with nothing before or after. A chat model's habit is
# to explain itself, so a pretrained model gets the number right more often
# than it gets the format right. There is no dataset of "correct replies"
# here; the reward functions are the only teacher.

# %%
SYSTEM_PROMPT = "You are a calculator. Reply with the final number inside <answer></answer> tags and nothing else."


def make_problem(rng):
    kind = rng.choice(["add", "subtract", "multiply"])
    if kind == "add":
        a, b = (int(value) for value in rng.integers(10, 100, 2))
        return f"What is {a} + {b}?", a + b
    if kind == "subtract":
        a, b = (int(value) for value in rng.integers(10, 100, 2))
        return f"What is {a} - {b}?", a - b
    a, b = int(rng.integers(2, 13)), int(rng.integers(2, 13))
    return f"What is {a} x {b}?", a * b


def make_problems(size, seed):
    rng = np.random.default_rng(seed)
    return [make_problem(rng) for _ in range(size)]


for question, answer in make_problems(4, seed=0):
    print(f"{question:22s} -> <answer>{answer}</answer>")

# %% [markdown]
# ## Reward functions
#
# A Tunix reward function has this signature:
#
# ```python
# def my_reward(prompts, completions, **kwargs) -> list[float]
# ```
#
# - `prompts` and `completions` are lists of strings of the same length: one
#   entry per sampled answer.
# - Every extra column of your dataset arrives as a keyword argument, repeated
#   to line up with the completions. Here that is `answer`. A function
#   receives only the keyword arguments it names, unless it declares
#   `**kwargs`.
# - It returns one float per completion.
#
# When you pass several functions, their rewards are **added**, and each one
# is logged under its own name. Small functions that each check one thing are
# easier to test and to read in the plots than one function that checks
# everything.
#
# Two functions for this task:
#
# - `format_reward`: 1.0 for a reply that is exactly the tag pair with an
#   integer inside, 0.5 when the tags are there with other text around them,
#   0.0 otherwise. The partial credit matters: it gives the model something to
#   climb from. A reward that is 0 for almost every sample teaches nothing.
# - `correctness_reward`: 2.0 when the number inside the tags is right. The
#   answer is read **only** from inside the tags, so a correct number in the
#   wrong format earns nothing here.

# %%
STRICT = re.compile(r"\s*<answer>\s*(-?\d+)\s*</answer>\s*")
LOOSE = re.compile(r"<answer>\s*(-?\d+)\s*</answer>")


def extract_answer(completion):
    """The integer inside the first <answer></answer> pair, or None."""
    match = LOOSE.search(completion)
    return int(match.group(1)) if match else None


def format_reward(prompts, completions, **kwargs):
    rewards = []
    for completion in completions:
        if STRICT.fullmatch(completion):
            rewards.append(1.0)
        elif LOOSE.search(completion):
            rewards.append(0.5)
        else:
            rewards.append(0.0)
    return rewards


def correctness_reward(prompts, completions, answer, **kwargs):
    return [2.0 if extract_answer(completion) == int(target) else 0.0 for completion, target in zip(completions, answer)]


# %% [markdown]
# ### Test rewards before training
#
# Reward functions are ordinary Python. Test them like any other code, on
# hand-written cases, before a GPU is involved. A bug here does not raise an
# error during training: the model learns the bug.

# %%
cases = [
    ("<answer>42</answer>", 42, 1.0, 2.0),                       # perfect
    ("  <answer> 42 </answer>\n", 42, 1.0, 2.0),                  # whitespace is tolerated
    ("<answer>41</answer>", 42, 1.0, 0.0),                       # right format, wrong number
    ("The result is <answer>42</answer>.", 42, 0.5, 2.0),        # extra text: partial format credit
    ("42", 42, 0.0, 0.0),                                        # right number, no tags: nothing
    ("<answer>forty-two</answer>", 42, 0.0, 0.0),                # not an integer
    ("<answer>-7</answer>", -7, 1.0, 2.0),                       # negative numbers
    ("", 42, 0.0, 0.0),                                          # empty reply
]
completions = [case[0] for case in cases]
targets = np.array([case[1] for case in cases])
prompts = ["unused"] * len(cases)

format_values = format_reward(prompts, completions)
correctness_values = correctness_reward(prompts, completions, answer=targets)
print(f"{'completion':40s} {'format':>7s} {'correct':>8s}")
for case, format_value, correctness_value in zip(cases, format_values, correctness_values):
    print(f"{case[0]!r:40s} {format_value:7.1f} {correctness_value:8.1f}")
    assert (format_value, correctness_value) == case[2:]
print("all reward tests passed")

# %% [markdown]
# ### A reward that cannot score a sample (issue #3290)
#
# Some rewards depend on something that can fail: a sandbox that times out, a
# judge model that returns garbage. The natural way to say "no score" is
# `NaN`. **Tunix 0.1.8 counts a NaN reward as 0** when it adds the functions
# together, and returning `None` raises an error. So a sample that could not
# be scored is treated as a sample that scored zero, and the model is pushed
# away from it.
#
# There is no opt-out yet (the issue asks for one). Until there is, decide
# explicitly: catch the failure yourself, return a neutral value you chose,
# and count how often it happens. The wrapper below does that.
#
# To see Tunix's behaviour in a real run, this notebook also passes
# `flaky_probe` to the learner: it returns NaN for the first completion of
# every batch and 0.0 for the others, so it cannot change the training. The
# per-sample rewards are inspected after training.

# %%
def with_fallback(reward_fn, fallback=0.0):
    """Replaces exceptions and non-finite rewards by `fallback`, and counts them."""

    def wrapped(prompts, completions, **kwargs):
        try:
            rewards = list(reward_fn(prompts, completions, **kwargs))
        except Exception:                                       # the whole batch failed
            wrapped.replaced += len(completions)
            wrapped.total += len(completions)
            return [fallback] * len(completions)
        cleaned = [float(r) if r is not None and math.isfinite(r) else fallback for r in rewards]
        wrapped.replaced += sum(r is None or not math.isfinite(r) for r in rewards)
        wrapped.total += len(rewards)
        return cleaned

    wrapped.__name__ = reward_fn.__name__       # Tunix logs each function under its __name__
    wrapped.replaced = wrapped.total = 0
    return wrapped


def unreliable(prompts, completions, **kwargs):
    return [float("nan") if "?" in completion else 1.0 for completion in completions]


guarded = with_fallback(unreliable, fallback=0.5)
print(guarded(["p"] * 3, ["fine", "what?", "also fine"]), f"| replaced {guarded.replaced} of {guarded.total}")
assert guarded(["p"], ["what?"]) == [0.5]


def flaky_probe(prompts, completions, **kwargs):
    return [float("nan")] + [0.0] * (len(completions) - 1)


# %% [markdown]
# ## Group advantages by hand
#
# For one prompt, GRPO samples $G$ answers with rewards $r_1 \dots r_G$. The
# advantage of answer $i$ is its reward standardised within the group:
#
# $$A_i = \frac{r_i - \operatorname{mean}(r)}{\operatorname{std}(r) + \varepsilon}$$
#
# Tunix uses the sample standard deviation (`ddof=1`) and
# $\varepsilon = 10^{-6}$. The function below is that formula in NumPy,
# checked against Tunix's own.

# %%
def group_advantages(rewards, num_generations):
    grouped = np.asarray(rewards, np.float64).reshape(-1, num_generations)
    mean = grouped.mean(axis=1, keepdims=True)
    std = grouped.std(axis=1, ddof=1, keepdims=True)
    return ((grouped - mean) / (std + 1e-6)).reshape(-1).astype(np.float32)


example_rewards = np.array([
    3.0, 1.0, 0.5, 0.0,      # prompt A: one clearly best answer
    3.0, 3.0, 3.0, 1.0,      # prompt B: an easy prompt, one answer worse than the rest
    1.0, 1.0, 1.0, 1.0,      # prompt C: every answer got the same reward
])
by_hand = group_advantages(example_rewards, num_generations=4)
from_tunix = tunix_advantages.compute_advantages(example_rewards, num_generations=4)
np.testing.assert_allclose(by_hand, from_tunix, atol=1e-5)
print("rewards   :", example_rewards.reshape(3, 4).tolist())
print("advantages:", [[round(float(value), 2) for value in group] for group in by_hand.reshape(3, 4)])

figure, axes = plt.subplots(2, 1, figsize=(8, 4.2), sharex=True)
positions = np.arange(12) + np.repeat([0, 0.6, 1.2], 4)
colors = np.repeat(["tab:blue", "tab:orange", "tab:green"], 4)
axes[0].bar(positions, example_rewards, color=colors)
axes[0].set_ylabel("reward")
axes[0].set_title("Rewards are compared inside each group, never across prompts")
axes[1].bar(positions, by_hand, color=colors)
axes[1].axhline(0, color="black", linewidth=0.8)
axes[1].set_ylabel("advantage")
axes[1].set_xticks([1.5, 6.1, 10.7], ["prompt A", "prompt B", "prompt C"])
plt.tight_layout()
plt.show()

# %% [markdown]
# Three things to read from the figure.
#
# - **Prompt B.** A reward of 3.0 is the best possible, yet its advantage is
#   small, because most of the group reached it. The one worse answer gets a
#   large negative advantage. What counts is the comparison, not the size of
#   the reward. Adding a constant to all rewards changes nothing.
# - **Prompt C.** Identical rewards give advantages of exactly zero: this
#   prompt contributes **no gradient**. That happens when the task is too easy
#   or too hard for every sample, or when a reward is too coarse.
# - It also happens when the $G$ answers are **the same text**. That is why
#   the seed trap of notebook 12 is fatal here, and why the next section fixes
#   it before training.
#
# ### The update
#
# The loss is PPO's clipped objective. With
# $\rho = \pi_{\text{new}}(\text{token}) / \pi_{\text{old}}(\text{token})$, the
# ratio of the token's probability now to its probability when it was
# sampled, each token contributes
#
# $$\min\big(\rho A,\; \operatorname{clip}(\rho, 1-\epsilon, 1+\epsilon)\, A\big)$$
#
# plus a penalty $\beta \cdot \mathrm{KL}$ for moving away from the frozen
# reference model. The figure shows the objective as a function of $\rho$.

# %%
ratio = np.linspace(0.5, 1.5, 201)
EPSILON = 0.2
figure, axis = plt.subplots(figsize=(6, 3.2))
for advantage, color in ((1.0, "tab:green"), (-1.0, "tab:red")):
    objective = np.minimum(ratio * advantage, np.clip(ratio, 1 - EPSILON, 1 + EPSILON) * advantage)
    axis.plot(ratio, objective, color=color, label=f"advantage {advantage:+.0f}")
axis.axvspan(1 - EPSILON, 1 + EPSILON, color="gray", alpha=0.15, label="unclipped range")
axis.set(xlabel="probability ratio (new / old)", ylabel="objective (to maximise)", title="Clipped objective, epsilon = 0.2")
axis.legend(fontsize=8)
plt.tight_layout()
plt.show()

# %% [markdown]
# For a good answer (green) the objective stops growing once the ratio passes
# $1 + \epsilon$: there is no reward for making a good token much more likely
# in one step. For a bad answer (red) it stops improving below
# $1 - \epsilon$. Each update is a bounded step.

# %% [markdown]
# ## Fixing the seed before training (issue #2398)
#
# `RolloutConfig.seed` defaults to `None`, and the sampler turns `None` into
# key 0 on **every call** (notebook 12). In this notebook the $G$ answers of
# a prompt are rows of one batch, so they do differ from each other. But
# every training step would reuse the same random numbers, and in the agentic
# learner of notebook 15, where each answer is its own call, all $G$ answers
# come out identical and nothing is learned.
#
# The workaround from the issue: wrap `Sampler.__call__` so that a missing
# seed becomes a new one each time.

# %%
if not hasattr(sampler_lib.Sampler, "_call_without_fresh_seed"):
    sampler_lib.Sampler._call_without_fresh_seed = sampler_lib.Sampler.__call__
    _fresh_seeds = itertools.count(20_000)

    def _call_with_fresh_seed(self, *args, seed=None, **kwargs):
        if seed is None:
            seed = next(_fresh_seeds)
        return sampler_lib.Sampler._call_without_fresh_seed(self, *args, seed=seed, **kwargs)

    sampler_lib.Sampler.__call__ = _call_with_fresh_seed
print("Sampler.__call__ now draws a new seed when none is given")

# %% [markdown]
# ## Models
#
# GRPO needs two models:
#
# - the **reference**: the frozen pretrained model, used for the KL penalty;
# - the **actor**: the model being trained. It is the reference plus LoRA
#   adapters, so the two share the frozen weights and only the adapters are
#   new memory.

# %%
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
mesh = jax.make_mesh((1, 1), ("fsdp", "tp"), axis_types=(jax.sharding.AxisType.Auto,) * 2)


def randomize_for_smoke(model, seed=0):
    """A new Qwen2 is meant to be overwritten by a checkpoint: its embedding has unit variance,
    which makes it repeat its last input token, and its MLP kernels are zero. Give both small
    random values so that the smoke model has a non-trivial output distribution."""
    key = jax.random.key(seed)
    model.embedder.input_embedding[...] = 0.05 * model.embedder.input_embedding[...]
    for index, layer in enumerate(model.layers):
        for offset, name in enumerate(("gate_proj", "up_proj", "down_proj")):
            kernel = getattr(layer.mlp, name).kernel
            noise = jax.random.normal(jax.random.fold_in(key, 3 * index + offset), kernel.shape)
            kernel[...] = (noise / np.sqrt(kernel.shape[0])).astype(kernel.dtype)


def load_model():
    """Returns (model, tokenizer path). Smoke mode: a two-layer model with random weights."""
    if SMOKE:
        config = qwen2.ModelConfig(
            num_layers=2, vocab_size=151936, embed_dim=64, hidden_dim=128, num_heads=2, head_dim=32,
            num_kv_heads=1, rope_theta=1_000_000, norm_eps=1e-6, use_tied_embedding=True,
        )
        with jax.set_mesh(mesh):
            model = qwen2.Qwen2(config, rngs=nnx.Rngs(0))
        randomize_for_smoke(model)
        return model, MODEL_ID
    return AutoModel.from_pretrained(MODEL_ID, mesh)


reference_model, tokenizer_path = load_model()
tokenizer = tunix.Tokenizer(
    tokenizer_type="huggingface", tokenizer_path=tokenizer_path, add_bos=False, add_eos=False
)

LORA_RANK = 8 if SMOKE else 32
provider = qwix.LoraProvider(
    module_path=".*q_proj|.*k_proj|.*v_proj|.*o_proj|.*gate_proj|.*up_proj|.*down_proj",
    rank=LORA_RANK, alpha=float(LORA_RANK),
)
with jax.set_mesh(mesh):
    actor_model = qwix.apply_lora_to_model(
        reference_model, provider, rngs=nnx.Rngs(0), **reference_model.get_model_input()
    )

lora_parameters = sum(leaf.size for leaf in jax.tree.leaves(nnx.state(actor_model, nnx.LoRAParam)))
print(f"actor: reference + {lora_parameters:,} LoRA parameters")

# %% [markdown]
# ## The dataset
#
# The learner iterates over **batches that are dictionaries**:
#
# - `"prompts"`: the prompt strings, already passed through the chat template
#   (the learner sends them to the sampler as they are);
# - any other key: a column for your reward functions.
#
# The values must be **NumPy arrays**, not Python lists. The learner repeats
# every column `num_generations` times with `np.repeat`, and a list of
# strings breaks that step.

# %%
def build_prompt(question):
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": question}]
    return tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)


PROMPTS_PER_STEP = 2 if SMOKE else 4
NUM_GENERATIONS = 4
MAX_STEPS = 4 if SMOKE else 150
MAX_NEW_TOKENS = 8 if SMOKE else 32


def make_batches(problems, batch_size):
    batches = []
    for start in range(0, len(problems) - batch_size + 1, batch_size):
        chunk = problems[start : start + batch_size]
        batches.append({
            "prompts": np.array([build_prompt(question) for question, _ in chunk]),
            "answer": np.array([answer for _, answer in chunk]),
        })
    return batches


train_problems = make_problems(MAX_STEPS * PROMPTS_PER_STEP, seed=0)
eval_problems = make_problems(8 if SMOKE else 64, seed=1)
train_batches = make_batches(train_problems, PROMPTS_PER_STEP)

prompt_lengths = [len(tokenizer.encode(build_prompt(question))) for question, _ in train_problems + eval_problems]
MAX_PROMPT_LENGTH = max(prompt_lengths) + 4
print(train_batches[0]["prompts"][0])
print("answer column:", train_batches[0]["answer"])
print(f"{len(train_batches)} batches of {PROMPTS_PER_STEP} prompts x {NUM_GENERATIONS} generations "
      f"= {PROMPTS_PER_STEP * NUM_GENERATIONS} sampled answers per step | longest prompt {max(prompt_lengths)} tokens")

# %% [markdown]
# ## Before training
#
# The baseline, measured on problems that are not in the training set, with
# greedy decoding.

# %%
def evaluate(model, problems, batch_size=8, show=0):
    sampler = tunix.Sampler(
        transformer=model,
        tokenizer=tokenizer,
        cache_config=tunix.CacheConfig(
            cache_size=MAX_PROMPT_LENGTH + MAX_NEW_TOKENS + 16,
            num_layers=model.config.num_layers,
            num_kv_heads=model.config.num_kv_heads,
            head_dim=model.config.head_dim,
        ),
    )
    completions = []
    for start in range(0, len(problems), batch_size):
        prompts = [build_prompt(question) for question, _ in problems[start : start + batch_size]]
        prompts += [prompts[-1]] * (batch_size - len(prompts))
        output = sampler(input_strings=prompts, max_generation_steps=MAX_NEW_TOKENS,
                         max_prompt_length=MAX_PROMPT_LENGTH, seed=0)
        completions.extend(output.text)
    completions = completions[: len(problems)]
    answers = np.array([answer for _, answer in problems])
    for (question, answer), completion in list(zip(problems, completions))[:show]:
        print(f"  {question:22s} target {answer:5d} | model: {completion!r}")
    return {
        "strict format": float(np.mean(np.array(format_reward(None, completions)) == 1.0)),
        "correct in tags": float(np.mean(np.array(correctness_reward(None, completions, answer=answers)) > 0)),
        "mean reward": float(np.mean(np.array(format_reward(None, completions))
                                     + np.array(correctness_reward(None, completions, answer=answers)))),
    }


results = {"before": evaluate(reference_model, eval_problems, show=4)}
print(results["before"])

# %% [markdown]
# ## Wiring the engine
#
# Four configuration objects, from the inside out.

# %%
LEARNING_RATE = 1e-3 if SMOKE else 2e-5

rollout_config = tunix.RolloutConfig(
    max_tokens_to_generate=MAX_NEW_TOKENS,
    max_prompt_length=MAX_PROMPT_LENGTH,
    kv_cache_size=MAX_PROMPT_LENGTH + MAX_NEW_TOKENS + 64,
    temperature=0.9,               # the answers of a group must differ: sample, do not decode greedily
    top_p=1.0,
)

training_config = tunix.RLTrainingConfig(
    actor_optimizer=optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(LEARNING_RATE, b1=0.9, b2=0.99, weight_decay=0.01),
    ),
    eval_every_n_steps=MAX_STEPS + 1,     # no evaluation set is passed to train()
    max_steps=MAX_STEPS,                  # required
)

cluster_config = tunix.ClusterConfig(
    role_to_mesh={tunix.Role.ACTOR: mesh, tunix.Role.REFERENCE: mesh, tunix.Role.ROLLOUT: mesh},
    rollout_engine="vanilla",             # the Tunix sampler of notebook 12
    offload_to_cpu=False,
    training_config=training_config,
    rollout_config=rollout_config,
)

grpo_config = tunix.GRPOConfig(
    num_generations=NUM_GENERATIONS,      # G: answers sampled per prompt
    num_iterations=1,                     # gradient passes over each batch of rollouts
    beta=0.04,                            # weight of the KL penalty to the reference model
    epsilon=0.2,                          # clipping range
)

# %% [markdown]
# | Setting | Effect of raising it |
# |---|---|
# | `num_generations` | better baseline per prompt, more generation time per step |
# | `temperature` | more varied answers in a group (more signal), more nonsense |
# | `beta` | the actor stays closer to the reference: safer, slower |
# | `epsilon` | larger steps per update |
# | `max_tokens_to_generate` | room for longer answers; generation time grows with it |
#
# A **role** says which job a model does. Here the three roles share one
# mesh. On several accelerators you can give the rollout its own devices.
#
# The engine builds the sampler and the trainer; the learner adds the
# algorithm and your reward functions.

# %%
engine = tunix.RLEngine(
    actor=actor_model, reference=reference_model, tokenizer=tokenizer, cluster_config=cluster_config
)

sampled = []           # (step, completions): kept to read what the model actually wrote
per_sample = []        # per-sample reward arrays of each step, for the NaN check below


def keep_completions(buffer):
    """Called by the engine with the raw metrics of each step, before they are averaged."""
    if "completions" not in buffer.metrics:
        return
    values, _ = buffer.metrics["completions"]
    sampled.append((buffer.global_steps, [str(text) for text in np.asarray(values, dtype=object).ravel()]))
    per_sample.append({
        name: np.concatenate([np.atleast_1d(np.asarray(value, np.float64)) for value in buffer.metrics[name][0]])
        for name in ("rewards/sum", "rewards/format_reward", "rewards/correctness_reward", "rewards/flaky_probe")
    })


engine.with_external_metrics_logger(keep_completions)

learner = tunix.GRPOLearner(
    rl_engine=engine,
    algo_config=grpo_config,
    reward_fns=[format_reward, correctness_reward, flaky_probe],
)

start = time.perf_counter()
learner.train(train_batches)
training_seconds = time.perf_counter() - start
print(f"{engine.actor_trainer.train_steps} updates in {training_seconds:.0f} s "
      f"({training_seconds / max(1, engine.actor_trainer.train_steps):.1f} s per step)")

# %% [markdown]
# ## What happened
#
# Every metric is in the trainer's logger, grouped by prefix: `rewards/...`
# (one entry per reward function, by its `__name__`, plus summaries),
# `completions/...` (lengths) and `actor/...` (loss, KL, clipping).

# %%
history = engine.actor_trainer.metrics_logger


def series(prefix, name):
    return np.asarray(history.get_metric_history(prefix, name, "train"), np.float64)


def smooth(values, window):
    if len(values) < window:
        return values
    return np.convolve(values, np.ones(window) / window, mode="valid")


WINDOW = 1 if SMOKE else 10
format_series = series("rewards", "format_reward")
correctness_series = series("rewards", "correctness_reward")
total_series = series("rewards", "score/mean")

figure, axes = plt.subplots(1, 3, figsize=(13, 3.4))
axes[0].plot(smooth(format_series, WINDOW), label="format (max 1)")
axes[0].plot(smooth(correctness_series, WINDOW), label="correctness (max 2)")
axes[0].plot(smooth(total_series, WINDOW), label="total (max 3)", color="black")
axes[0].set(xlabel="training step", ylabel="mean reward of the batch", title="Rewards")
axes[0].legend(fontsize=8)

axes[1].plot(smooth(series("completions", "mean_length"), WINDOW))
axes[1].set(xlabel="training step", ylabel="tokens", title="Mean completion length")

axes[2].plot(smooth(series("actor", "kl"), WINDOW), label="KL to the reference")
axes[2].plot(smooth(series("actor", "pg_clipfrac"), WINDOW), label="fraction of clipped tokens")
axes[2].set(xlabel="training step", title="How far the actor moved")
axes[2].legend(fontsize=8)
plt.tight_layout()
plt.show()

quarter = max(1, len(total_series) // 4)
print(f"mean total reward: first {quarter} steps {total_series[:quarter].mean():.3f} "
      f"| last {quarter} steps {total_series[-quarter:].mean():.3f}")

# %% [markdown]
# How to read the three panels in a full run:
#
# - **Rewards.** Per-step values are noisy, because each step sees different
#   problems; the plot shows a moving average. The split by function tells you
#   *what* is being learned. Format is the easier target and normally moves
#   first.
# - **Completion length.** A model that learns "nothing else" writes shorter
#   replies. Length falling together with format reward rising is the same
#   event seen twice.
# - **KL and clipping.** KL starts at zero (the actor is the reference) and
#   grows as the adapters move. A clipped fraction near zero means the steps
#   are small; a large one means the learning rate is high for this task.
#
# In smoke mode there are four steps of a random model: the panels only show
# that the metrics exist.
#
# Reading samples is as important as reading curves. The first and the last
# recorded batch:

# %%
for step, completions in (sampled[0], sampled[-1]):
    print(f"step {step}:")
    for completion in completions[:NUM_GENERATIONS]:
        print("   ", repr(completion))

# %% [markdown]
# ### The NaN check
#
# `flaky_probe` returned NaN for the first completion of every batch. The
# callback above kept the per-sample rewards, so the first step can be read
# sample by sample.

# %%
first = per_sample[0]
print(f"{'sample':>6s} {'format':>7s} {'correct':>8s} {'probe':>6s} {'sum used for training':>22s}")
for index in range(NUM_GENERATIONS):
    print(f"{index:6d} {first['rewards/format_reward'][index]:7.1f} {first['rewards/correctness_reward'][index]:8.1f} "
          f"{first['rewards/flaky_probe'][index]:6.1f} {first['rewards/sum'][index]:22.1f}")

for step in per_sample:
    assert np.isnan(step["rewards/flaky_probe"][0])                    # the reward function did return NaN
    assert np.isfinite(step["rewards/sum"]).all()                      # and the sum is an ordinary number
    np.testing.assert_allclose(step["rewards/sum"], step["rewards/format_reward"] + step["rewards/correctness_reward"])

print("\nlogged mean of flaky_probe per step:", series("rewards", "flaky_probe")[:4])
print("logged rewards/nonfinite_frac per step:", series("rewards", "nonfinite_frac")[:4])
assert not np.isnan(series("rewards", "flaky_probe")).any()

# %% [markdown]
# Sample 0 has a NaN from the probe and a finite sum: the NaN was added as
# zero. Nothing failed, and the logs give no hint either. The logged mean of
# `flaky_probe` skips the NaN values, and `nonfinite_frac` stays at 0. A
# reward function that returns NaN for a tenth of its samples would look, in
# every curve, like a model that is wrong a tenth of the time.
#
# So do not rely on the logs to notice it. Use the `with_fallback` wrapper,
# choose the neutral value yourself, and look at its counter.

# %% [markdown]
# ## After training

# %%
results["after GRPO"] = evaluate(engine.actor_trainer.model, eval_problems, show=4)
print(results["after GRPO"])

figure, axis = plt.subplots(figsize=(6, 3.4))
metrics = ("strict format", "correct in tags")
positions = np.arange(len(metrics))
for offset, (label, row) in zip((-0.2, 0.2), results.items()):
    bars = axis.bar(positions + offset, [row[metric] for metric in metrics], width=0.4, label=label)
    axis.bar_label(bars, fmt="%.2f", fontsize=8)
axis.set_xticks(positions, metrics)
axis.set(ylim=(0, 1.15), ylabel="fraction of held-out problems", title="Greedy answers before and after GRPO")
axis.legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# The bars are measured with greedy decoding on problems the model did not
# train on. Compare them with the training curves: training samples at
# temperature 0.9, so the greedy numbers are usually a little better than the
# training rewards suggest.
#
# RL runs vary from seed to seed far more than supervised runs. If the reward
# did not move in a full run, the first things to check are, in order: the
# samples (are the answers of a group different?), the reward tests, the
# share of prompts where all rewards are equal, and then the learning rate.

# %% [markdown]
# ## Common pitfalls
#
# - **Identical answers within a group.** Zero advantage, zero gradient, no
#   error. Caused by greedy rollouts (`top_p=None`) or by the seed default
#   (issue #2398). Read the samples.
# - **A sparse reward.** If almost every sample scores 0, almost every group
#   is "prompt C". Add partial credit.
# - **A reward the model can game.** If `correctness_reward` accepted the
#   number anywhere in the text, listing many numbers would pay. Extract the
#   answer from one exact place.
# - **NaN rewards** count as 0 (issue #3290). Wrap unreliable rewards and
#   count the fallbacks.
# - **Python lists in the dataset.** Columns must be NumPy arrays.
# - **Reserved reward names.** A reward function must not be called `sum`,
#   `mean`, `std`, `min`, `max` or `nonfinite_frac`: those names are used for
#   the summaries.
# - **`gradient_accumulation_steps` in `RLTrainingConfig`.** It must stay
#   `None`; `max_steps` must be set.
# - **A cache that is too small.** `kv_cache_size` must hold
#   `max_prompt_length + max_tokens_to_generate`.
# - **Reusing a learner.** `learner.train` closes the engine when it ends.
#   Build a new engine and learner for another run.
# - **Judging by the reward curve alone.** It moves with the difficulty of
#   each batch. Keep a fixed evaluation set, as above.

# %% [markdown]
# ## Exercises
#
# 1. Write `brevity_reward`: 0.2 for completions of at most 12 tokens, 0
#    otherwise. Test it, then explain what it adds on top of `format_reward`.
# 2. With `group_advantages`, show that adding 100 to every reward leaves the
#    advantages unchanged, and that multiplying one group's rewards by 10 does
#    too.
# 3. Compute, for a list of rewards, the share of groups that give no
#    gradient. Apply it to a sparse reward: 1.0 with probability 0.05.
# 4. Train with `beta=0.0` and compare the KL curve.
# 5. Replace `correctness_reward` by a version with partial credit for being
#    close (for example within 10% of the target). Does accuracy improve
#    faster?

# %% [markdown]
# ## Solutions
#
# Exercises 1 to 3 are solved below; 4 and 5 are reruns of the training cell.

# %%
# Exercise 1
def brevity_reward(prompts, completions, **kwargs):
    return [0.2 if len(tokenizer.encode(completion)) <= 12 else 0.0 for completion in completions]


assert brevity_reward(None, ["<answer>42</answer>", "Let me think step by step about this problem. " * 3]) == [0.2, 0.0]
print("brevity_reward:", brevity_reward(None, ["<answer>42</answer>", "The answer is, after careful thought, <answer>42</answer>."]))

# %% [markdown]
# `format_reward` gives the same 0.5 to "tags plus one extra word" and "tags
# plus three paragraphs". The brevity term orders those cases, which gives a
# gradient towards the strict format even inside the partial-credit band.

# %%
# Exercise 2
shifted = group_advantages(example_rewards + 100.0, 4)
scaled_rewards = example_rewards.copy()
scaled_rewards[:4] *= 10.0
scaled = group_advantages(scaled_rewards, 4)
np.testing.assert_allclose(shifted, by_hand, atol=1e-3)
np.testing.assert_allclose(scaled, by_hand, atol=1e-3)
print("advantages are unchanged by a shift of all rewards and by rescaling one group")

# %%
# Exercise 3
def share_without_gradient(rewards, num_generations):
    grouped = np.asarray(rewards).reshape(-1, num_generations)
    return float(np.mean(grouped.max(axis=1) == grouped.min(axis=1)))


sparse = (np.random.default_rng(0).random(4000) < 0.05).astype(np.float32)
for generations in (4, 8, 16):
    print(f"G = {generations:2d}: {100 * share_without_gradient(sparse, generations):.0f}% of the groups give no gradient")
assert share_without_gradient(example_rewards, 4) == 1 / 3

# %% [markdown]
# With a reward that fires 5% of the time and groups of 4, most groups are
# all zeros. Larger groups help, at the price of more generation. Partial
# credit helps more.

# %% [markdown]
# ## References
#
# - [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300): Shao et al., the paper that introduces GRPO.
# - [DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948): GRPO with format and accuracy rewards at scale.
# - [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347): Schulman et al., the clipped objective.
# - [Tunix on GitHub](https://github.com/google/tunix) and the [Tunix documentation](https://tunix.readthedocs.io/en/latest/): `GRPOLearner`, `RLEngine`.
# - [Qwix on GitHub](https://github.com/google/qwix): LoRA for the actor.
# - Tunix issues: [#2398](https://github.com/google/tunix/issues/2398) (every sampler call uses key 0 by default) and [#3290](https://github.com/google/tunix/issues/3290) (a NaN reward counts as 0).
# - [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct): the model card.

# %% [markdown]
# **Next:** [15 · Agentic RL with a custom environment](../15_agentic_rl_custom_environment/15_agentic_rl_custom_environment.ipynb)
