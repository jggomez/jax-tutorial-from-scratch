# %% [markdown]
# # 15 · Agentic RL with a custom environment
#
# **Goal.** Train a language model on a task that takes several turns. You
# will write an environment and an agent for a number guessing game, test them
# without a model by running Tunix's own episode loop with scripted players,
# train with `AgenticGRPOLearner`, and then give an agent a tool of your own.
#
# **Prerequisites.** Notebook 14 (GRPO, reward functions, group advantages,
# the seed patch).
#
# **Runtime.** L4 or A100 GPU. The time goes into text generation: every
# training step plays 16 episodes of up to 6 turns, one model call per turn.
# Expect tens of minutes; the full-size run has not been timed on a GPU yet.
# The smoke configuration uses a two-layer random model and three steps. It
# checks the wiring, not the learning.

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
import asyncio
import copy
import itertools
import json
import re
import threading
import time

import jax
import matplotlib.pyplot as plt
import numpy as np
import optax
import qwix
from absl import logging as absl_logging
from flax import nnx

import tunix
from tunix.generate import sampler as sampler_lib
from tunix.models.automodel import AutoModel
from tunix.models.qwen2 import model as qwen2
from tunix.rl.agentic.agents import agent_types, base_agent, tool_agent
from tunix.rl.agentic.environments import base_environment, tool_environment
from tunix.rl.agentic.parser.chat_template_parser import parser as chat_parser_lib
from tunix.rl.agentic.tools import base_tool
from tunix.rl.agentic.trajectory import trajectory_collect_engine
from tunix.rl.rollout import base_rollout

SMOKE = os.environ.get("SMOKE") == "1"
# Tunix logs one warning per episode that ends early. This notebook counts those cases itself.
absl_logging.set_verbosity(absl_logging.ERROR)
print("tunix", metadata.version("google-tunix"), "| jax", jax.__version__, "| flax", metadata.version("flax"))
print("devices", jax.devices())

# %% [markdown]
# ## From one answer to an episode
#
# In notebook 14 the model wrote one answer and a reward function scored it.
# Many tasks do not fit that shape: the model has to act, look at what
# happened, and act again. Using a tool, playing a game, fixing code until the
# tests pass. That interaction is an **episode**, and the model inside it is
# an **agent**.
#
# | | Single turn (notebook 14) | Agentic (this notebook) |
# |---|---|---|
# | One sample is | one completion | one episode: several model turns with environment replies between them |
# | Reward comes from | reward functions on the text | the environment, at every step |
# | What you write | dataset + reward functions | an environment, an agent, a dataset of tasks |
# | Model calls per sample | 1 | 1 per turn |
# | Learner | `GRPOLearner` | `AgenticGRPOLearner` |
#
# The algorithm does not change. An episode gets **one number**, the sum of
# its step rewards, and GRPO compares the $G$ episodes that started from the
# same task exactly as it compared $G$ answers.
#
# If you have used Gymnasium, the environment will look familiar:
#
# | Gymnasium | Tunix |
# |---|---|
# | `env.reset()` | `BaseTaskEnv._initial_observation()` |
# | `env.step(action)` returns observation, reward, terminated, truncated, info | `BaseTaskEnv._step_impl(action)` returns `EnvStepResult(observation, reward, done, info)`; the base class counts steps and truncates at `max_steps` |
# | a policy network maps an observation to an action | the LLM writes text; an **agent** class turns observations into chat messages and text into an action |
# | the rollout loop you write | `TrajectoryCollectEngine` |
# | the trainer (for example PPO in Stable-Baselines3) | `AgenticGRPOLearner` |
#
# The split between agent and environment matters:
#
# - the **agent** owns the conversation and the parsing: what the model sees,
#   and how its text becomes a structured action;
# - the **environment** owns the rules and the reward. It never sees raw model
#   text unless the agent passes it on.

# %% [markdown]
# ## The game
#
# The environment picks a secret number between 1 and 20. Each turn the
# model makes one guess in the form `<guess>N</guess>`, and the environment
# answers whether the secret is higher or lower. The model has 6 turns.
#
# The quickest strategy is binary search: guess the middle of what is still
# possible. A chat model does not do that by itself. In a check of the
# pretrained Qwen2.5-0.5B on a CPU, greedy play opened with 15 and then moved
# one number at a time (15, 14, 13, ...). It follows the hints but wastes
# turns. That is the gap the reward will push on.
#
# ### Rewards
#
# | Event | Reward |
# |---|---|
# | Correct guess | 1.0, plus 0.1 for every turn left unused |
# | A guess that the earlier hints already ruled out | -0.1 |
# | A reply without a readable guess | -0.2 |
# | Any other guess | 0 |
#
# The bonus for unused turns is what makes a fast win better than a slow one.
# The two penalties give partial credit below a win, for the same reason as in
# notebook 14: episodes that all score the same teach nothing.

# %%
LOW, HIGH = 1, 20
MAX_TURNS = 6

SYSTEM_PROMPT = (
    f"You are playing a number guessing game. The user picked a secret whole number between {LOW} and {HIGH}. "
    "Reply with only your guess wrapped in tags, like this: <guess>7</guess>. After each guess the user tells you "
    "whether the secret number is higher or lower. Use those hints to find the number in as few guesses as you can."
)
FIRST_MESSAGE = f"I picked a number between {LOW} and {HIGH}. Make your first guess."
MALFORMED_REPLY = "I could not read a guess. Reply like this: <guess>7</guess>"

episode_log = []          # one row per environment step; filled by GuessEnv


def scalar(value):
    """The learner hands every task field over as a one-element NumPy array. Unwrap it."""
    array = np.asarray(value)
    return array.reshape(-1)[0].item() if array.size == 1 else value


class GuessEnv(base_environment.BaseTaskEnv):
    """Number guessing. The task is a dict with "prompts" (the first user message) and "secret"."""

    def __init__(self, task=None, *, max_steps=MAX_TURNS, low=LOW, high=HIGH, **kwargs):
        # The learner also passes group_id and pair_index; the base class keeps them in self.extra_kwargs.
        super().__init__(task=task, max_steps=max_steps, **kwargs)
        self.secret = int(scalar(self.task["secret"]))
        self.low, self.high = low, high

    def _initial_observation(self):
        self.low_bound, self.high_bound = self.low, self.high      # what the hints still allow
        self.guesses = []
        self.won = False
        return self.task                    # the agent reads the "prompts" field as the first user message

    def _step_impl(self, action):
        guess = action.get("guess") if isinstance(action, dict) else None
        self.guesses.append(guess)
        if guess is None:
            result = base_environment.EnvStepResult(MALFORMED_REPLY, -0.2, False, {"outcome": "malformed"})
        elif guess == self.secret:
            self.won = True
            bonus = 0.1 * (self.max_steps - self.step_count)       # step_count already includes this turn
            result = base_environment.EnvStepResult("Correct!", 1.0 + bonus, True, {"outcome": "correct"})
        else:
            ruled_out = not (self.low_bound <= guess <= self.high_bound)
            if guess < self.secret:
                self.low_bound = max(self.low_bound, guess + 1)
                reply = f"Too low. The number is higher than {guess}."
            else:
                self.high_bound = min(self.high_bound, guess - 1)
                reply = f"Too high. The number is lower than {guess}."
            result = base_environment.EnvStepResult(
                reply, -0.1 if ruled_out else 0.0, False, {"outcome": "ruled out" if ruled_out else "useful"}
            )
        episode_log.append({
            "group_id": self.extra_kwargs.get("group_id"), "pair_index": self.extra_kwargs.get("pair_index"),
            "secret": self.secret, "turn": self.step_count, "guess": guess,
            "outcome": result.info["outcome"], "reward": result.reward,
        })
        return result


# %% [markdown]
# Things to notice in the environment:
#
# - You implement `_initial_observation` and `_step_impl`. `reset()` and
#   `step()` belong to the base class, which counts the steps and ends the
#   episode at `max_steps`. Do not count steps yourself.
# - The constructor's first argument is the **task**: one row of your dataset.
#   The learner builds one environment per episode, as
#   `env_class(task, group_id=..., pair_index=..., **env_kwargs)`.
# - The environment is your code, so it can record anything. Here every step
#   goes into `episode_log`. After training, that log is a better view of what
#   the model did than any averaged metric.
#
# ### The agent
#
# `ConversationAgentBase` keeps the chat messages and the trajectory. By
# default it turns the first observation (a dict with a `"prompts"` field)
# into a user message, and every later string observation into another user
# message. What is left for you is `update_from_model`: take the model's
# text, decide what action it means, and record a `Step`.

# %%
GUESS_PATTERN = re.compile(r"<guess>\s*(-?\d+)\s*</guess>")


class GuessAgent(base_agent.ConversationAgentBase):
    def update_from_model(self, response, **kwargs):
        self._messages.append({"role": "assistant", "content": response})
        match = GUESS_PATTERN.search(response)
        # The payload is a dict on purpose: a payload of None would be replaced by [] before the environment sees it.
        action = agent_types.Action(action={"guess": int(match.group(1)) if match else None})
        previous = self._trajectory.steps[-1].chat_completions if self._trajectory.steps else []
        self._trajectory.steps.append(agent_types.Step(
            chat_completions=[*previous, *(copy.deepcopy(message) for message in self._messages[len(previous):])],
            action=action,
            model_response=response,
        ))
        return action


# %% [markdown]
# ## Test without a model
#
# The loop that plays an episode is Tunix's `TrajectoryCollectEngine`. It
# asks a `model_call` function for the next reply, hands the reply to the
# agent, the action to the environment, and the observation back to the
# agent. The learner gives it a `model_call` that samples from the LLM.
#
# Nothing forces `model_call` to be a model. Below it is a plain Python
# function, a **scripted policy**, that reads the chat messages and returns
# text. That runs your environment and agent through the same loop the
# learner will use, in milliseconds, with players whose behaviour you know.

# %%
def run_async(coroutine):
    """Runs a coroutine to completion in a helper thread. A notebook already has an event loop running."""
    box = {}

    def runner():
        try:
            box["value"] = asyncio.run(coroutine)
        except BaseException as error:              # re-raised in the calling thread below
            box["error"] = error

    thread = threading.Thread(target=runner)
    thread.start()
    thread.join()
    if "error" in box:
        raise box["error"]
    return box["value"]


def run_episode(agent, env, policy):
    """Plays one episode with Tunix's engine. `policy` maps the list of chat messages to the next reply."""

    def model_call(messages, env, **kwargs):
        return base_rollout.RolloutOutput(
            text=[policy(messages)], logits=None, tokens=[np.zeros(1, np.int32)],
            left_padded_prompt_tokens=np.zeros((1, 1), np.int32), logprobs=None,
        )

    engine = trajectory_collect_engine.TrajectoryCollectEngine(agent, env, model_call=model_call)
    return run_async(engine.collect(mode="Trajectory"))


def play(policy, secret, env_class=GuessEnv, **env_kwargs):
    agent = GuessAgent(system_prompt=SYSTEM_PROMPT)
    env = env_class({"prompts": FIRST_MESSAGE, "secret": secret}, **env_kwargs)
    trajectory = run_episode(agent, env, policy)
    return trajectory, agent, env


# %% [markdown]
# Four scripted players. Each one is a function from the conversation so far
# to the next reply.

# %%
def binary_search_policy(messages):
    """Guesses the middle of the range that the hints still allow."""
    low, high = LOW, HIGH
    last_guess = None
    for message in messages:
        if message["role"] == "assistant":
            last_guess = int(GUESS_PATTERN.search(message["content"]).group(1))
        elif message["role"] == "user" and last_guess is not None:
            if "higher" in message["content"]:
                low = last_guess + 1
            elif "lower" in message["content"]:
                high = last_guess - 1
    return f"<guess>{(low + high) // 2}</guess>"


def counting_policy(messages):
    """1, 2, 3, ...: follows the format, ignores the hints."""
    turn = sum(message["role"] == "assistant" for message in messages)
    return f"<guess>{turn + 1}</guess>"


def make_random_policy(seed):
    rng = np.random.default_rng(seed)
    return lambda messages: f"<guess>{int(rng.integers(LOW, HIGH + 1))}</guess>"


def chatty_policy(messages):
    """A plausible chat reply that never uses the tags."""
    return "I think it might be 10."


trajectory, agent, env = play(binary_search_policy, secret=13)
print("status:", trajectory.status.name, "| episode reward:", round(trajectory.reward, 2))
print(f"{'turn':>4s} {'guess':>6s} {'reward':>7s} {'return from here':>17s}  environment reply")
for index, step in enumerate(trajectory.steps):
    print(f"{index + 1:4d} {step.action.action['guess']:6d} {step.reward:7.2f} {step.mc_return:17.2f}  {step.observation}")

assert trajectory.status.name == "SUCCEEDED" and env.guesses == [10, 15, 12, 13]
assert np.isclose(trajectory.reward, 1.0 + 0.1 * (MAX_TURNS - 4))

# %% [markdown]
# The trajectory holds one `Step` per model turn, each with the reward the
# environment gave it. `mc_return` is the sum of rewards from that step to
# the end. `trajectory.reward` is the sum over the whole episode, and it is
# the only number the GRPO learner uses.
#
# Now every player against every secret:

# %%
def evaluate(policy, secrets):
    rows = []
    for secret in secrets:
        trajectory, _, env = play(policy, secret)
        rows.append({
            "secret": secret, "won": env.won, "turns": len(env.guesses), "return": trajectory.reward,
            "unreadable": sum(guess is None for guess in env.guesses), "status": trajectory.status.name,
        })
    return rows


def summarize(rows):
    wins = [row for row in rows if row["won"]]
    return {
        "win rate": float(np.mean([row["won"] for row in rows])),
        "mean return": float(np.mean([row["return"] for row in rows])),
        "guesses per win": float(np.mean([row["turns"] for row in wins])) if wins else float("nan"),
        "unreadable replies": float(np.sum([row["unreadable"] for row in rows]) / np.sum([row["turns"] for row in rows])),
    }


ALL_SECRETS = list(range(LOW, HIGH + 1))
scripted_rows = {
    "binary search": evaluate(binary_search_policy, ALL_SECRETS),
    "counting": evaluate(counting_policy, ALL_SECRETS),
    "random": evaluate(make_random_policy(0), ALL_SECRETS),
    "chatty": evaluate(chatty_policy, ALL_SECRETS),
}
scripted = {name: summarize(rows) for name, rows in scripted_rows.items()}
print(f"{'player':14s} {'win rate':>9s} {'mean return':>12s} {'guesses per win':>16s}")
for name, row in scripted.items():
    print(f"{name:14s} {row['win rate']:9.2f} {row['mean return']:12.2f} {row['guesses per win']:16.2f}")

assert scripted["binary search"]["win rate"] == 1.0
assert max(row["turns"] for row in scripted_rows["binary search"]) == 5       # 20 numbers need at most 5 halvings
assert scripted["counting"]["win rate"] == MAX_TURNS / len(ALL_SECRETS)       # it wins only for secrets 1 to 6
assert np.isclose(scripted["chatty"]["mean return"], -0.2 * MAX_TURNS)
assert {row["status"] for row in scripted_rows["chatty"]} == {"MAX_STEPS_REACHED"}

figure, axes = plt.subplots(1, 2, figsize=(11, 3.4))
names = list(scripted)
bars = axes[0].bar(names, [scripted[name]["mean return"] for name in names],
                   color=["tab:green", "tab:blue", "tab:orange", "tab:red"])
axes[0].bar_label(bars, fmt="%.2f", fontsize=8)
axes[0].axhline(0, color="black", linewidth=0.8)
axes[0].set(ylabel="mean episode return over the 20 secrets", title="Scripted players")

turn_axis = np.arange(1, MAX_TURNS + 1)
axes[1].plot(turn_axis, 1.0 + 0.1 * (MAX_TURNS - turn_axis), marker="o", label="win on this turn")
axes[1].axhline(0.0, color="tab:orange", linestyle="--", label="no win, all guesses useful")
axes[1].axhline(-0.2 * MAX_TURNS, color="tab:red", linestyle="--", label="no readable guess at all")
axes[1].set(xlabel="turn of the winning guess", ylabel="episode return", title="What the reward pays for")
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.show()

# %% [markdown]
# The table is the specification of the task in numbers. Binary search always
# wins, in at most 5 guesses. Counting wins only when the secret is small.
# The chatty player never produces a readable guess, ends every episode at the
# turn limit (status `MAX_STEPS_REACHED`) and collects the penalty six times.
#
# These numbers are also the scale for reading the training curves later: a
# mean return near the "counting" bar means the model follows the format but
# searches badly; the "binary search" bar is the ceiling.
#
# Had the reward design been wrong (say, a slow win paying more than a fast
# one), it would show here, before any GPU time is spent.

# %% [markdown]
# ## How an episode becomes training data
#
# For training, the whole episode is **one sequence**: the prompt, then every
# model turn and every environment reply in order. The loss is computed only
# on the tokens the model sampled. Environment replies and chat-template
# tokens are context: the model reads them, but is not trained to produce
# them.
#
# The engine keeps a token count for everything after the prompt, model turns
# **and** environment replies, and compares it with one budget,
# `max_response_length`. The figure draws that accounting for the binary
# search episode above. It needs the tokenizer and the chat parser, so they
# are loaded here.

# %%
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
tokenizer = tunix.Tokenizer(tokenizer_type="huggingface", tokenizer_path=MODEL_ID, add_bos=False, add_eos=False)
chat_parser = chat_parser_lib.QwenChatTemplateParser(tokenizer, enable_thinking=True)


def prompt_tokens(messages):
    """Tokens of the first model call: system prompt, first user message and the assistant header."""
    return len(tokenizer.encode(chat_parser.parse(messages, add_generation_prompt=True, is_first_msg=True)))


def sampled_tokens(text):
    """Tokens the model samples for one turn: the text plus the end-of-turn token."""
    return len(tokenizer.encode(text)) + 1


def environment_tokens(text):
    """Tokens the engine adds for one environment reply: the user turn plus the next assistant header."""
    return len(tokenizer.encode(chat_parser.parse([{"role": "user", "content": text}], add_generation_prompt=True)))


messages = agent.chat_completions                         # the binary search episode: system, user, then turns
segments = [("prompt", prompt_tokens(messages[:2]))]
for message in messages[2:-1]:                             # the reply to the final guess is never fed back
    if message["role"] == "assistant":
        segments.append(("sampled by the model (trained on)", sampled_tokens(message["content"])))
    else:
        segments.append(("environment reply (context)", environment_tokens(message["content"])))

colors = {"prompt": "lightgray", "sampled by the model (trained on)": "tab:green",
          "environment reply (context)": "tab:blue"}
figure, axis = plt.subplots(figsize=(11, 1.9))
position = 0
for label, length in segments:
    axis.barh(0, length, left=position, color=colors[label], edgecolor="white",
              label=label if label not in axis.get_legend_handles_labels()[1] else None)
    axis.text(position + length / 2, 0, str(length), ha="center", va="center", fontsize=8)
    position += length
axis.set(yticks=[], xlabel="tokens", title="One episode as one training sequence (4 guesses)")
axis.legend(fontsize=8, ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.45))
plt.show()

response_tokens = sum(length for label, length in segments if label != "prompt")
trained_tokens = sum(length for label, length in segments if label.startswith("sampled"))
print(f"prompt {segments[0][1]} tokens | after the prompt {response_tokens} tokens, of which {trained_tokens} are trained on")

# %% [markdown]
# Most of the sequence is context. A guess is a handful of tokens, and each
# environment reply costs more than twice that once the chat-template tokens
# around it are counted.
#
# ### The token budget
#
# `max_response_length` is the budget for **everything after the prompt in
# the whole episode**. It is not a per-turn limit. Two consequences:
#
# - Size it for the longest episode you want: turns × (tokens per model turn
#   + tokens per environment reply).
# - When the budget runs out, the episode ends on the spot (status
#   `MAX_CONTEXT_LIMIT_REACHED`). If that happens right after a model turn,
#   the environment never sees that last action, so it is never scored. In a
#   trial with a budget that was too small, a rambling episode ended one turn
#   early and so collected one penalty fewer than its neighbour. A tight
#   budget can reward the wrong thing.
#
# The cell below measures the pieces and sets the budget with room to spare.

# %%
GUESS_TOKENS = sampled_tokens(f"<guess>{HIGH}</guess>")
ENVIRONMENT_TOKENS = max(environment_tokens(text) for text in (
    f"Too high. The number is lower than {HIGH}.", f"Too low. The number is higher than {HIGH}.", MALFORMED_REPLY,
))
TURN_ALLOWANCE = 16                                      # room for a turn that says more than the guess
MAX_RESPONSE_LENGTH = MAX_TURNS * (TURN_ALLOWANCE + ENVIRONMENT_TOKENS)
MAX_PROMPT_LENGTH = prompt_tokens([
    {"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": FIRST_MESSAGE},
]) + 8

print(f"a guess: {GUESS_TOKENS} tokens | an environment reply: up to {ENVIRONMENT_TOKENS} tokens")
print(f"budget for {MAX_TURNS} turns: {MAX_RESPONSE_LENGTH} tokens | prompt: up to {MAX_PROMPT_LENGTH} tokens")
assert GUESS_TOKENS <= TURN_ALLOWANCE

# %% [markdown]
# ## The seed patch (issue #2398)
#
# Notebook 14 explained the problem: the sampler turns a missing seed into
# key 0 on every call. There it only repeated random numbers across steps.
# Here it is fatal. Each turn of each episode is its own sampler call, so
# without the patch all $G$ episodes of a group are **the same episode**:
# equal rewards, zero advantages, no learning, and no error message.
#
# The patch is the one from notebook 14, with one addition used only in
# smoke mode. The random smoke model never produces the end-of-turn token, so
# its first turn would use up the whole episode budget. Smoke mode cuts every
# turn at 6 tokens so that episodes have several turns and the multi-turn
# code runs.

# %%
SMOKE_TURN_TOKENS = 6

if not hasattr(sampler_lib.Sampler, "_call_without_fresh_seed"):
    sampler_lib.Sampler._call_without_fresh_seed = sampler_lib.Sampler.__call__
    _fresh_seeds = itertools.count(20_000)

    def _call_with_fresh_seed(self, *args, seed=None, **kwargs):
        if seed is None:
            seed = next(_fresh_seeds)
        if SMOKE and kwargs.get("max_generation_steps") is not None:
            kwargs["max_generation_steps"] = min(kwargs["max_generation_steps"], SMOKE_TURN_TOKENS)
        return sampler_lib.Sampler._call_without_fresh_seed(self, *args, seed=seed, **kwargs)

    sampler_lib.Sampler.__call__ = _call_with_fresh_seed
print("Sampler.__call__ now draws a new seed when none is given")

# %% [markdown]
# ## Models
#
# The same pair as in notebook 14: a frozen reference and an actor made of the
# reference plus LoRA adapters.

# %%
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
    """Smoke mode: a two-layer model with random weights. Otherwise the pretrained model."""
    if SMOKE:
        config = qwen2.ModelConfig(
            num_layers=2, vocab_size=151936, embed_dim=64, hidden_dim=128, num_heads=2, head_dim=32,
            num_kv_heads=1, rope_theta=1_000_000, norm_eps=1e-6, use_tied_embedding=True,
        )
        with jax.set_mesh(mesh):
            model = qwen2.Qwen2(config, rngs=nnx.Rngs(0))
        randomize_for_smoke(model)
        return model
    return AutoModel.from_pretrained(MODEL_ID, mesh)[0]


LORA_RANK = 8 if SMOKE else 32


def add_lora(model):
    provider = qwix.LoraProvider(
        module_path=".*q_proj|.*k_proj|.*v_proj|.*o_proj|.*gate_proj|.*up_proj|.*down_proj",
        rank=LORA_RANK, alpha=float(LORA_RANK),
    )
    with jax.set_mesh(mesh):
        return qwix.apply_lora_to_model(model, provider, rngs=nnx.Rngs(0), **model.get_model_input())


reference_model = load_model()
actor_model = add_lora(reference_model)
lora_parameters = sum(leaf.size for leaf in jax.tree.leaves(nnx.state(actor_model, nnx.LoRAParam)))
print(f"actor: reference + {lora_parameters:,} LoRA parameters")

# %% [markdown]
# ### A model as a player
#
# To measure a model, wrap it as a policy: render the messages with the chat
# parser, generate one turn greedily, return the text. Then `evaluate` works
# for a model exactly as it did for the scripted players.
#
# This evaluation path re-encodes the whole conversation at every turn. The
# learner is smarter: it keeps the token ids and the KV cache of the episode
# and only feeds the new tokens.

# %%
def model_policy(model, max_context, turn_tokens):
    """A greedy player. `max_context` must hold the longest conversation; `turn_tokens` caps one reply."""
    sampler = tunix.Sampler(
        transformer=model,
        tokenizer=tokenizer,
        cache_config=tunix.CacheConfig(
            cache_size=max_context + turn_tokens + 16,
            num_layers=model.config.num_layers,
            num_kv_heads=model.config.num_kv_heads,
            head_dim=model.config.head_dim,
        ),
    )

    def policy(messages):
        prompt = chat_parser.parse(messages, add_generation_prompt=True, is_first_msg=True)
        with jax.set_mesh(mesh):
            output = sampler(input_strings=[prompt], max_generation_steps=turn_tokens,
                             max_prompt_length=max_context, seed=0)
        return output.text[0]

    return policy


def show_episode(policy, secret):
    _, agent, env = play(policy, secret)
    replies = [message["content"] for message in agent.chat_completions if message["role"] == "assistant"]
    print(f"secret {secret:2d} | {'won' if env.won else 'lost'} in {len(env.guesses)} turns | replies: {replies}")


EVAL_SECRETS = [4, 13, 18] if SMOKE else ALL_SECRETS
GAME_CONTEXT = MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH

reference_policy = model_policy(reference_model, GAME_CONTEXT, TURN_ALLOWANCE)
start = time.perf_counter()
results = {"before": summarize(evaluate(reference_policy, EVAL_SECRETS))}
print(f"{len(EVAL_SECRETS)} episodes in {time.perf_counter() - start:.0f} s")
print(results["before"])
for secret in EVAL_SECRETS[:3]:
    show_episode(reference_policy, secret)

# %% [markdown]
# Compare the row with the scripted players. In smoke mode the model is
# random, every reply is unreadable, and the return is the chatty player's.

# %% [markdown]
# ## The dataset
#
# A batch is again a dictionary of **NumPy arrays**, one entry per task:
#
# - `"prompts"`: required. Here it is the first user message, as plain text.
#   **Do not apply the chat template yourself** in the agentic learner: the
#   agent builds the messages and the chat parser renders them.
# - every other key is task data. The environment receives the whole row as
#   its `task`; that is how `secret` reaches `GuessEnv` without the model
#   ever seeing it.

# %%
PROMPTS_PER_STEP = 2 if SMOKE else 4
NUM_GENERATIONS = 2 if SMOKE else 4
MAX_STEPS = 3 if SMOKE else 60


def make_batches(steps, batch_size, seed):
    rng = np.random.default_rng(seed)
    return [
        {"prompts": np.array([FIRST_MESSAGE] * batch_size), "secret": rng.integers(LOW, HIGH + 1, batch_size)}
        for _ in range(steps)
    ]


train_batches = make_batches(MAX_STEPS, PROMPTS_PER_STEP, seed=0)
print(train_batches[0])
print(f"{MAX_STEPS} steps x {PROMPTS_PER_STEP} secrets x {NUM_GENERATIONS} episodes "
      f"= {PROMPTS_PER_STEP * NUM_GENERATIONS} episodes per step, up to {MAX_TURNS} model calls each")

# %% [markdown]
# ## Wiring the learner
#
# The engine is built as in notebook 14. Two settings are new and both are
# checked when the learner is created:
#
# - `RolloutConfig.return_logprobs=True`. The learner reuses the
#   log-probabilities recorded while sampling.
# - `RolloutConfig.max_tokens_to_generate` must equal the learner's
#   `max_response_length`: the episode budget from above.

# %%
LEARNING_RATE = 1e-3 if SMOKE else 2e-5


def build_engine(actor, max_prompt_length, max_response_length, max_steps):
    rollout_config = tunix.RolloutConfig(
        max_tokens_to_generate=max_response_length,      # the budget of the whole episode
        max_prompt_length=max_prompt_length,
        kv_cache_size=max_prompt_length + max_response_length + 64,
        temperature=0.9,
        top_p=1.0,
        return_logprobs=True,                             # required by the agentic learner
    )
    training_config = tunix.RLTrainingConfig(
        actor_optimizer=optax.chain(
            optax.clip_by_global_norm(1.0),
            optax.adamw(LEARNING_RATE, b1=0.9, b2=0.99, weight_decay=0.01),
        ),
        eval_every_n_steps=max_steps + 1,
        max_steps=max_steps,
    )
    cluster_config = tunix.ClusterConfig(
        role_to_mesh={tunix.Role.ACTOR: mesh, tunix.Role.REFERENCE: mesh, tunix.Role.ROLLOUT: mesh},
        rollout_engine="vanilla",
        offload_to_cpu=False,
        training_config=training_config,
        rollout_config=rollout_config,
    )
    return tunix.RLEngine(actor=actor, reference=reference_model, tokenizer=tokenizer, cluster_config=cluster_config)


engine = build_engine(actor_model, MAX_PROMPT_LENGTH, MAX_RESPONSE_LENGTH, MAX_STEPS)

agentic_config = tunix.AgenticGRPOConfig(
    num_generations=NUM_GENERATIONS,            # G: episodes per task
    num_iterations=1,
    beta=0.04,
    epsilon=0.2,
    system_prompt=SYSTEM_PROMPT,                # handed to the agent's constructor
    max_response_length=MAX_RESPONSE_LENGTH,
    max_concurrency=1,                          # episodes played at the same time
    episode_timeout=600.0,                      # seconds; an episode that takes longer is cut
)

# %% [markdown]
# | Setting | Meaning |
# |---|---|
# | `agent_class`, `agent_kwargs` | your agent; it is built as `agent_class(system_prompt=..., **agent_kwargs)` |
# | `env_class`, `env_kwargs` | your environment; built once per episode from one dataset row |
# | `chat_parser` | renders chat messages to text for this model family, turn by turn |
# | `reward_fns` | optional; text reward functions **added** to the environment's reward |
# | `max_concurrency` | how many episodes run at once. With the single-GPU sampler the model calls still run one after another, so 1 loses nothing; raise it when the environment is slow (a sandbox, an API) |
#
# A note on `reward_fns`. In the agentic learner a reward function receives
# as `completions` only the **first assistant message** of each episode, not
# the whole conversation. To see it, the run below passes `first_turn_probe`,
# which records what it is given and returns 0. For multi-turn tasks, put the
# reward in the environment.

# %%
probe_record = []


def first_turn_probe(prompts, completions, secret, **kwargs):
    probe_record.append({"completions": list(completions), "secret": np.asarray(secret).tolist()})
    return [0.0] * len(completions)


learner = tunix.AgenticGRPOLearner(
    rl_engine=engine,
    algo_config=agentic_config,
    reward_fns=[first_turn_probe],
    chat_parser=chat_parser,
    agent_class=GuessAgent,
    env_class=GuessEnv,
    env_kwargs={"max_steps": MAX_TURNS},
)

episode_log.clear()
start = time.perf_counter()
learner.train(train_batches)
training_seconds = time.perf_counter() - start
print(f"{engine.actor_trainer.train_steps} updates in {training_seconds:.0f} s "
      f"({training_seconds / max(1, engine.actor_trainer.train_steps):.1f} s per step)")

# %% [markdown]
# ## What happened
#
# Two sources. The trainer's logger has the averaged metrics, under the
# prefixes `rewards/`, `generation/` and `actor/`. The environment's own log
# has every step of every episode.
#
# The learner numbers the tasks in order: `group_id` counts tasks from the
# start of training and `pair_index` is the episode within the group. So
# `group_id // PROMPTS_PER_STEP` is the training step.

# %%
history = engine.actor_trainer.metrics_logger


def series(prefix, name):
    return np.asarray(history.get_metric_history(prefix, name, "train"), np.float64)


def smooth(values, window):
    values = np.asarray(values, np.float64)
    if len(values) < window:
        return values
    return np.convolve(values, np.ones(window) / window, mode="valid")


episodes = {}                                              # (group_id, pair_index) -> rows of that episode
for row in episode_log:
    episodes.setdefault((row["group_id"], row["pair_index"]), []).append(row)

steps_seen = sorted({group_id // PROMPTS_PER_STEP for group_id, _ in episodes})
per_step = {name: [] for name in ("return", "win rate", "turns", "correct", "useful", "ruled out", "malformed")}
for step in steps_seen:
    step_episodes = [rows for (group_id, _), rows in episodes.items() if group_id // PROMPTS_PER_STEP == step]
    step_rows = [row for rows in step_episodes for row in rows]
    per_step["return"].append(np.mean([sum(row["reward"] for row in rows) for rows in step_episodes]))
    per_step["win rate"].append(np.mean([rows[-1]["outcome"] == "correct" for rows in step_episodes]))
    per_step["turns"].append(np.mean([len(rows) for rows in step_episodes]))
    for outcome in ("correct", "useful", "ruled out", "malformed"):
        per_step[outcome].append(np.mean([row["outcome"] == outcome for row in step_rows]))

assert len(episodes) == MAX_STEPS * PROMPTS_PER_STEP * NUM_GENERATIONS
assert steps_seen == list(range(MAX_STEPS))
# The reward the learner trained on is the sum of the step rewards of this notebook's environment.
np.testing.assert_allclose(series("rewards", "env"), per_step["return"], atol=1e-5)

WINDOW = 1 if SMOKE else 5
figure, axes = plt.subplots(2, 2, figsize=(12, 6.4))
axes[0, 0].plot(smooth(series("rewards", "env"), WINDOW), color="black", label="model")
for name, color in (("binary search", "tab:green"), ("counting", "tab:blue")):
    axes[0, 0].axhline(scripted[name]["mean return"], color=color, linestyle="--", label=f"{name} (scripted)")
axes[0, 0].set(xlabel="training step", ylabel="mean episode return", title="Return")
axes[0, 0].legend(fontsize=8)

axes[0, 1].plot(smooth(per_step["win rate"], WINDOW), label="win rate")
turns_axis = axes[0, 1].twinx()
turns_axis.plot(smooth(per_step["turns"], WINDOW), color="tab:orange", label="turns per episode")
turns_axis.set_ylabel("turns")
axes[0, 1].set(xlabel="training step", ylabel="win rate", ylim=(-0.05, 1.05), title="Wins and episode length")
axes[0, 1].legend(fontsize=8, loc="upper left")
turns_axis.legend(fontsize=8, loc="upper right")

axes[1, 0].stackplot(
    np.arange(len(steps_seen)),
    [per_step[outcome] for outcome in ("correct", "useful", "ruled out", "malformed")],
    labels=("correct", "useful guess", "ruled-out guess", "unreadable"),
    colors=("tab:green", "tab:blue", "tab:orange", "tab:red"),
)
axes[1, 0].set(xlabel="training step", ylabel="share of environment steps", title="What the turns were")
axes[1, 0].legend(fontsize=8, loc="lower left")

axes[1, 1].plot(smooth(series("actor", "kl"), WINDOW), label="KL to the reference")
length_axis = axes[1, 1].twinx()
length_axis.plot(smooth(series("generation", "completions/mean_length"), WINDOW), color="tab:gray",
                 label="tokens sampled per episode")
length_axis.set_ylabel("tokens")
axes[1, 1].set(xlabel="training step", title="Distance from the reference, episode size")
axes[1, 1].legend(fontsize=8, loc="upper left")
length_axis.legend(fontsize=8, loc="upper right")
plt.tight_layout()
plt.show()

quarter = max(1, len(steps_seen) // 4)
print(f"mean return: first {quarter} steps {np.mean(per_step['return'][:quarter]):.3f} "
      f"| last {quarter} steps {np.mean(per_step['return'][-quarter:]):.3f}")

# %% [markdown]
# How to read the panels in a full run:
#
# - **Return.** The dashed lines are the scripted players from the offline
#   test. They place the model on a scale you understand.
# - **Wins and episode length.** A model that searches better wins more often
#   and in fewer turns. The two curves should move in opposite directions.
# - **What the turns were.** The share of each outcome among all environment
#   steps. This panel tells you *what* changed: fewer unreadable replies is a
#   format gain; fewer ruled-out guesses means the hints are being used.
# - **KL and size.** As in notebook 14. The gray curve counts the tokens the
#   model sampled in an episode, all turns together, so it follows the number
#   of turns.
#
# In smoke mode there are three steps of a random model: every reply is
# unreadable, every episode has the same return, and the advantages are zero.
# The panels only show that the pipeline produces the numbers.
#
# The episode log, first and last group of the run:

# %%
def describe_group(group_id):
    for pair_index in range(NUM_GENERATIONS):
        rows = episodes[(group_id, pair_index)]
        print(f"  secret {rows[0]['secret']:2d} | guesses {[row['guess'] for row in rows]} "
              f"| return {sum(row['reward'] for row in rows):+.2f}")


last_group = MAX_STEPS * PROMPTS_PER_STEP - 1
print("first group:")
describe_group(0)
print("last group:")
describe_group(last_group)

cut_short = [rows for rows in episodes.values() if len(rows) < MAX_TURNS and rows[-1]["outcome"] != "correct"]
print(f"\nepisodes cut by the token budget or the time limit: {len(cut_short)} of {len(episodes)}")
if SMOKE:
    assert not cut_short                                # 6 turns of 6 tokens fit the budget

# %% [markdown]
# An episode with fewer than 6 steps and no win was ended by the token
# budget or the time limit, not by the game. If that count is not small,
# raise `TURN_ALLOWANCE`.
#
# And the reward-function probe:

# %%
first_call = probe_record[0]
print("completions passed to the reward function for the first group:")
for text in first_call["completions"]:
    print("   ", repr(text))
print("secret column:", first_call["secret"])

assert len(first_call["completions"]) == NUM_GENERATIONS
assert np.allclose(series("rewards", "first_turn_probe"), 0.0)
if SMOKE:                                               # one turn, not the 6 turns of the episode
    assert all(len(tokenizer.encode(text)) <= SMOKE_TURN_TOKENS for text in first_call["completions"])

# %% [markdown]
# One string per episode, and it is the first reply only. With reward
# functions present, the logger also splits the reward into `rewards/env`
# (the environment) and one entry per function.

# %% [markdown]
# ## After training

# %%
trained_policy = model_policy(engine.actor_trainer.model, GAME_CONTEXT, TURN_ALLOWANCE)
results["after GRPO"] = summarize(evaluate(trained_policy, EVAL_SECRETS))
print(results["after GRPO"])
for secret in EVAL_SECRETS[:3]:
    show_episode(trained_policy, secret)

figure, axes = plt.subplots(1, 2, figsize=(10, 3.4))
labels = list(results)
bars = axes[0].bar(labels, [results[label]["win rate"] for label in labels], color=["tab:gray", "tab:green"])
axes[0].bar_label(bars, fmt="%.2f", fontsize=8)
axes[0].set(ylim=(0, 1.15), ylabel="win rate", title=f"Greedy play, {len(EVAL_SECRETS)} secrets")
bars = axes[1].bar(labels, [results[label]["mean return"] for label in labels], color=["tab:gray", "tab:green"])
axes[1].bar_label(bars, fmt="%.2f", fontsize=8)
axes[1].axhline(scripted["binary search"]["mean return"], color="tab:green", linestyle="--", label="binary search")
axes[1].axhline(scripted["counting"]["mean return"], color="tab:blue", linestyle="--", label="counting")
axes[1].set(ylabel="mean episode return", title="Against the scripted players")
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.show()

# %% [markdown]
# The evaluation plays greedily, one episode per secret. Greedy play of a
# fixed model is deterministic, so with every secret from 1 to 20 this is the
# complete picture of the policy, not a sample.
#
# If the full run did not improve: read the episode log first. Are the
# episodes of a group different from each other? Do the returns within a
# group differ? Then look at the "What the turns were" panel, and only then
# at the learning rate.

# %% [markdown]
# ## Giving the agent a tool
#
# The second half uses the classes Tunix ships for tool use, so there is
# less to write:
#
# - `BaseTool`: you subclass it once per tool;
# - `ToolAgent`: adds the tool descriptions to the system prompt and parses
#   tool calls out of the model's text;
# - `ToolEnvironment`: runs the tools, returns their output as the next
#   observation, and scores the final answer with a reward function.
#
# The task: a shop assistant with a price list the model cannot know. The
# product names are invented, so the only way to answer "what do 3 zorblat
# cost?" is to look the price up and multiply.

# %%
PRICES = {"zorblat": 7, "quintrel": 13, "vexmoor": 4, "dapplin": 9, "brimsk": 16, "yolvane": 6}


class PriceTool(base_tool.BaseTool):
    """Look up the unit price, in dollars, of a product in the shop catalogue."""

    def get_json_schema(self):
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": {"product": {"type": "string", "description": "The product name"}},
                    "required": ["product"],
                },
            },
        }

    def apply(self, **kwargs):
        product = str(kwargs.get("product", "")).strip().lower()
        if product not in PRICES:
            return base_tool.ToolOutput(name=self.name, error=f"unknown product {product!r}")
        return base_tool.ToolOutput(name=self.name, output=str(PRICES[product]))


TOOL_MAP = {"get_price": PriceTool}        # tool name -> class; Tunix creates the instances
TOOL_SYSTEM_PROMPT = (
    "You are a shop assistant. First look up the unit price with the get_price tool. "
    "Then reply with the total cost as a plain number.\n\n"
)

tool_instance = PriceTool(name="get_price", description=PriceTool.__doc__)
print(tool_instance.apply(product="brimsk"), "|", tool_instance.apply(product="sprocket"))
try:
    tool_instance.name = "other"
except AttributeError as error:
    print("AttributeError:", error)

print("\n--- system message built by ToolAgent ---")
print(tool_agent.ToolAgent(system_prompt=TOOL_SYSTEM_PROMPT, tool_parser_name="qwen", tool_map=TOOL_MAP)
      .chat_completions[0]["content"])

# %% [markdown]
# What the output shows:
#
# - A tool returns a `ToolOutput` with either `output` or `error`. An error
#   is not an exception: it goes back to the model as text, so the model can
#   react to it.
# - Tool instances are **immutable** after construction. A tool cannot keep
#   state between calls; per-episode state belongs in the environment.
# - You pass classes, not instances. Tunix builds each tool with the dict key
#   as `name` and the class docstring as `description`, and that docstring is
#   what the model reads. Write it for the model.
# - `ToolAgent` appends the tool list and the call format to your system
#   prompt with nothing in between, which is why `TOOL_SYSTEM_PROMPT` ends
#   with a blank line. The format is the one Qwen was trained on:
#   `<tool_call>{"name": ..., "arguments": ...}</tool_call>`.
#
# ### The reward
#
# `ToolEnvironment` calls `reward_fn(task=..., action=...)` once, when the
# episode ends. `action` is the final answer as a string.

# %%
def total_reward(task, action):
    """1.0 when the last integer in the final answer is the expected total."""
    numbers = re.findall(r"-?\d+", str(action).replace(",", ""))
    return 1.0 if numbers and int(numbers[-1]) == int(scalar(task["answer"])) else 0.0


assert total_reward({"answer": 21}, "The total is $21.") == 1.0
assert total_reward({"answer": 21}, "3 zorblat at 7 dollars each") == 0.0       # the last number is the unit price
assert total_reward({"answer": np.array([21])}, "21") == 1.0                    # the learner passes arrays
assert total_reward({"answer": 21}, "") == 0.0


def make_tool_tasks(size, seed):
    rng = np.random.default_rng(seed)
    tasks = []
    for _ in range(size):
        product = str(rng.choice(list(PRICES)))
        quantity = int(rng.integers(2, 10))
        tasks.append({"question": f"What do {quantity} {product} cost in total?", "answer": quantity * PRICES[product]})
    return tasks


def play_tool_task(policy, task, env_class=tool_environment.ToolEnvironment):
    agent = tool_agent.ToolAgent(system_prompt=TOOL_SYSTEM_PROMPT, tool_parser_name="qwen", tool_map=TOOL_MAP)
    env = env_class(task, tool_map=TOOL_MAP, reward_fn=total_reward, max_steps=TOOL_MAX_TURNS)
    trajectory = run_episode(agent, env, policy)
    return trajectory, agent


def scripted_replies(replies):
    iterator = iter(replies)
    return lambda messages: next(iterator)


def call(name, **arguments):
    return "<tool_call>\n" + json.dumps({"name": name, "arguments": arguments}) + "\n</tool_call>"


TOOL_MAX_TURNS = 4
task = {"question": "What do 3 zorblat cost in total?", "answer": 21}

trajectory, agent = play_tool_task(scripted_replies([call("get_price", product="zorblat"), "The total is 21."]), task)
print("status:", trajectory.status.name, "| reward:", trajectory.reward)
for message in agent.chat_completions[1:]:
    print(f"  {message['role']:9s} {message['content']!r}")
assert trajectory.reward == 1.0 and [step.reward for step in trajectory.steps] == [0.0, 1.0]

trajectory, agent = play_tool_task(scripted_replies([call("get_price", product="sprocket"), "I do not know."]), task)
print("\nstatus:", trajectory.status.name, "| reward:", trajectory.reward)
for message in agent.chat_completions[1:]:
    print(f"  {message['role']:9s} {message['content']!r}")
assert trajectory.reward == 0.0

# %% [markdown]
# The episode has the same shape as the guessing game: a model turn, an
# environment reply (role `tool`), another model turn. A reply **without** a
# tool call ends the episode: `ToolAgent` wraps it in a synthetic `finish`
# call and the environment scores it.
#
# ### An explicit `finish` call crashes (issue #2050)
#
# A model can also write the `finish` call itself. In Tunix 0.1.8 that path
# fails: the agent serialises the arguments of every parsed call to a JSON
# string, and the environment then treats that string as a dictionary.

# %%
finish_script = [call("get_price", product="zorblat"), call("finish", response="21")]

try:
    play_tool_task(scripted_replies(finish_script), task)
    stock_crashed = False
except AttributeError as error:
    stock_crashed = True
    print("ToolEnvironment raised AttributeError:", error)


class FixedToolEnvironment(tool_environment.ToolEnvironment):
    """ToolEnvironment that also accepts the arguments of a `finish` call as a JSON string."""

    @staticmethod
    def _extract_llm_answer(action):
        if isinstance(action, list):
            for tool_call in action:
                function = tool_call.get("function", {})
                if function.get("name") == "finish":
                    arguments = function.get("arguments", {})
                    if isinstance(arguments, str):
                        try:
                            arguments = json.loads(arguments)
                        except json.JSONDecodeError:
                            return arguments
                    return str(arguments.get("response", "")) if isinstance(arguments, dict) else str(arguments)
        return tool_environment.ToolEnvironment._extract_llm_answer(action)


trajectory, agent = play_tool_task(scripted_replies(finish_script), task, env_class=FixedToolEnvironment)
print("FixedToolEnvironment:", trajectory.status.name, "| reward:", trajectory.reward)
assert stock_crashed and trajectory.reward == 1.0

# %% [markdown]
# Inside the learner that exception would end the training run at the first
# episode in which the model happens to write `finish`. Use the subclass.
# This is also why scripted episodes are worth writing: the crash was found
# with two lines of fake model output.
#
# ### The pretrained model with the tool

# %%
def evaluate_tool(policy, tasks):
    rewards, used_tool = [], []
    for task in tasks:
        trajectory, agent = play_tool_task(policy, task, env_class=FixedToolEnvironment)
        rewards.append(trajectory.reward)
        used_tool.append(any(message["role"] == "tool" for message in agent.chat_completions))
    return {"correct total": float(np.mean(rewards)), "called the tool": float(np.mean(used_tool))}


def show_tool_episode(policy, task):
    trajectory, agent = play_tool_task(policy, task, env_class=FixedToolEnvironment)
    print(f"{task['question']}  (expected {task['answer']}, reward {trajectory.reward})")
    for message in agent.chat_completions[2:]:
        print(f"  {message['role']:9s} {message['content']!r}")


TOOL_TURN_TOKENS = 48
tool_messages = tool_agent.ToolAgent(
    system_prompt=TOOL_SYSTEM_PROMPT, tool_parser_name="qwen", tool_map=TOOL_MAP
).chat_completions + [{"role": "user", "content": "What do 9 quintrel cost in total?"}]
TOOL_PROMPT_LENGTH = prompt_tokens(tool_messages) + 8
TOOL_RESPONSE_LENGTH = TOOL_MAX_TURNS * (TOOL_TURN_TOKENS + environment_tokens("Tool returned result: 16") + 8)
TOOL_CONTEXT = TOOL_PROMPT_LENGTH + TOOL_RESPONSE_LENGTH
print(f"tool prompt: up to {TOOL_PROMPT_LENGTH} tokens | episode budget: {TOOL_RESPONSE_LENGTH} tokens")

tool_eval_tasks = make_tool_tasks(2 if SMOKE else 12, seed=1)
reference_tool_policy = model_policy(reference_model, TOOL_CONTEXT, TOOL_TURN_TOKENS)
tool_results = {"before": evaluate_tool(reference_tool_policy, tool_eval_tasks)}
print(tool_results["before"])
show_tool_episode(reference_tool_policy, tool_eval_tasks[0])

# %% [markdown]
# In a check of the pretrained model on a CPU (two questions), it wrote a
# correct `get_price` call on its first turn and then answered with the unit
# price instead of the total. Calling the tool was not the hard part; using
# the result was. The reward only pays for the right total, so that is what
# training pushes on.
#
# ### Training with the tool classes
#
# The learner call differs from the guessing game in three places:
#
# - `agent_class=ToolAgent`, with the tools in `agent_kwargs`;
# - `env_class=FixedToolEnvironment`, with the tools, the reward function and
#   the turn limit in `env_kwargs`;
# - the dataset has the question **twice**: as `"prompts"`, which the learner
#   requires, and as `"question"`, which is the field `ToolAgent` reads.
#
# This run is short and starts from a new set of adapters. Treat it as a
# demonstration of the wiring; it has not been tuned.

# %%
TOOL_STEPS = 2 if SMOKE else 30


def make_tool_batches(steps, batch_size, seed):
    tasks = make_tool_tasks(steps * batch_size, seed)
    batches = []
    for start in range(0, len(tasks), batch_size):
        questions = np.array([task["question"] for task in tasks[start : start + batch_size]])
        answers = np.array([task["answer"] for task in tasks[start : start + batch_size]])
        batches.append({"prompts": questions, "question": questions, "answer": answers})
    return batches


tool_actor = add_lora(reference_model)
tool_engine = build_engine(tool_actor, TOOL_PROMPT_LENGTH, TOOL_RESPONSE_LENGTH, TOOL_STEPS)
tool_learner = tunix.AgenticGRPOLearner(
    rl_engine=tool_engine,
    algo_config=tunix.AgenticGRPOConfig(
        num_generations=NUM_GENERATIONS, beta=0.04, epsilon=0.2, system_prompt=TOOL_SYSTEM_PROMPT,
        max_response_length=TOOL_RESPONSE_LENGTH, max_concurrency=1, episode_timeout=600.0,
    ),
    chat_parser=chat_parser,
    agent_class=tool_agent.ToolAgent,
    agent_kwargs={"tool_parser_name": "qwen", "tool_map": TOOL_MAP},
    env_class=FixedToolEnvironment,
    env_kwargs={"tool_map": TOOL_MAP, "reward_fn": total_reward, "max_steps": TOOL_MAX_TURNS},
)

start = time.perf_counter()
tool_learner.train(make_tool_batches(TOOL_STEPS, PROMPTS_PER_STEP, seed=0))
print(f"{tool_engine.actor_trainer.train_steps} updates in {time.perf_counter() - start:.0f} s")

tool_reward_curve = np.asarray(
    tool_engine.actor_trainer.metrics_logger.get_metric_history("rewards", "mean", "train"), np.float64
)
tool_results["after GRPO"] = evaluate_tool(
    model_policy(tool_engine.actor_trainer.model, TOOL_CONTEXT, TOOL_TURN_TOKENS), tool_eval_tasks
)
print("before:", tool_results["before"])
print("after: ", tool_results["after GRPO"])

figure, axis = plt.subplots(figsize=(6, 3))
axis.plot(smooth(tool_reward_curve, WINDOW))
axis.set(xlabel="training step", ylabel="share of episodes with the right total", ylim=(-0.05, 1.05),
         title="Tool task: mean reward while training")
plt.tight_layout()
plt.show()
assert len(tool_reward_curve) == TOOL_STEPS

# %% [markdown]
# With no `reward_fns`, the logger has no `rewards/env` entry; the episode
# reward is under `rewards/mean`. Since `total_reward` is 0 or 1, the curve
# is the share of sampled episodes that ended with the right total.

# %% [markdown]
# ## Common pitfalls
#
# - **Identical episodes in a group.** The seed default (issue #2398) makes
#   all $G$ episodes the same. Apply the patch, and check the episode log.
# - **An action payload of `None`.** The engine replaces it with `[]` before
#   the environment sees it. Use a dict or a string for "no valid action".
# - **Task fields are arrays.** Inside the learner every field of `task` is a
#   one-element NumPy array, including the prompt. Unwrap before comparing.
# - **`max_response_length` is the budget of the episode**, environment
#   replies included, and it must equal `max_tokens_to_generate`. When it
#   runs out the last action is not scored.
# - **`return_logprobs=False`.** The learner refuses to start.
# - **Applying the chat template to `"prompts"`.** The agentic learner
#   renders the messages itself; a pre-templated prompt gets templated twice.
# - **`reward_fns` for a multi-turn task.** They see only the first assistant
#   message. Put multi-turn rewards in the environment.
# - **An explicit `finish` tool call** crashes `ToolEnvironment` (issue
#   #2050). Subclass it.
# - **`ToolAgent` and the `"question"` field.** It reads the first user
#   message from `"question"`, while the learner needs `"prompts"`. Provide
#   both.
# - **Stateful tools.** Tool instances are immutable and shared. Keep state
#   in the environment.
# - **Counting steps in `_step_impl`.** The base class does it; `step_count`
#   is already updated when `_step_impl` runs.
# - **Reusing a learner or an engine.** `train` closes the engine. Build new
#   ones, as the tool section does.
# - **Gemma checkpoints in a notebook.** Issues #686 and #884 report asyncio
#   errors when loading Gemma through Orbax inside a notebook; the workaround
#   given there is `await asyncio.sleep(0)` after loading. The Qwen
#   safetensors path used here is not affected.

# %% [markdown]
# ## Exercises
#
# 1. `BaseTaskEnv` accepts a `final_reward_fn`: a function without arguments
#    that the engine calls once when the episode is over, adding its value to
#    the last step. Subclass `GuessEnv` so that an episode that ends without
#    a win costs an extra 0.5. Check it with the scripted players.
# 2. What is the best mean return any player can reach over the 20 secrets
#    with this reward? Compare with `binary_search_policy`.
# 3. Write a player that follows the hints but moves one number at a time
#    from 15, like the pretrained model in the CPU check. Where does it sit
#    between "counting" and "binary search"?
# 4. Add a second tool, `get_stock`, and script an episode in which the model
#    calls both tools in a single turn. How do the two results reach the
#    model?
# 5. Train the guessing game with `NUM_GENERATIONS = 8` and half as many
#    steps. Same number of episodes: which run ends with the better return?

# %% [markdown]
# ## Solutions
#
# Exercises 1 to 4 are solved below; 5 is a rerun of the training cells.

# %%
# Exercise 1
class StrictGuessEnv(GuessEnv):
    def __init__(self, task=None, **kwargs):
        super().__init__(task, final_reward_fn=self._final_reward, **kwargs)

    def _final_reward(self):
        return 0.0 if self.won else -0.5


lost, _, _ = play(counting_policy, secret=13, env_class=StrictGuessEnv)
won, _, _ = play(binary_search_policy, secret=13, env_class=StrictGuessEnv)
print("counting, secret 13:", [round(step.reward, 2) for step in lost.steps], "-> return", round(lost.reward, 2))
print("binary search, secret 13: return", round(won.reward, 2))
assert np.isclose(lost.reward, -0.5) and np.isclose(lost.steps[-1].reward, -0.5)
assert np.isclose(won.reward, 1.0 + 0.1 * (MAX_TURNS - 4))

# %% [markdown]
# The final reward lands on the last step, also when the episode was cut by
# the turn limit.

# %%
# Exercise 2
def best_mean_return(numbers, turns):
    """Best achievable sum of returns when `numbers` secrets are still possible and `turns` turns are left."""
    if numbers == 0 or turns == 0:
        return 0.0
    best = 0.0
    for left in range(numbers):                   # guess the number with `left` candidates below it
        right = numbers - 1 - left
        value = (1.0 + 0.1 * (turns - 1)) + best_mean_return(left, turns - 1) + best_mean_return(right, turns - 1)
        best = max(best, value)
    return best


optimum = best_mean_return(len(ALL_SECRETS), MAX_TURNS) / len(ALL_SECRETS)
print(f"best possible mean return {optimum:.3f} | binary search {scripted['binary search']['mean return']:.3f}")
assert np.isclose(optimum, scripted["binary search"]["mean return"])

# %% [markdown]
# Binary search is optimal for this reward: no player can average more. The
# recursion tries every first guess and plays the two remaining ranges
# optimally.

# %%
# Exercise 3
def one_step_policy(messages):
    guess = 15
    for message in messages:
        if message["role"] == "user" and "higher" in message["content"]:
            guess += 1
        elif message["role"] == "user" and "lower" in message["content"]:
            guess -= 1
    return f"<guess>{guess}</guess>"


one_step = summarize(evaluate(one_step_policy, ALL_SECRETS))
print("one step at a time from 15:", {name: round(value, 2) for name, value in one_step.items()})
assert scripted["counting"]["mean return"] < one_step["mean return"] < scripted["binary search"]["mean return"]

# %% [markdown]
# It wins whenever the secret is within five numbers of 15, which is better
# than counting from 1 and far from binary search.

# %%
# Exercise 4
class StockTool(base_tool.BaseTool):
    """Look up how many units of a product are in stock."""

    def get_json_schema(self):
        return {"type": "function", "function": {
            "name": self.name, "description": self.description,
            "parameters": {"type": "object", "properties": {"product": {"type": "string"}}, "required": ["product"]},
        }}

    def apply(self, **kwargs):
        return base_tool.ToolOutput(name=self.name, output={"units": 3})


two_tools = {"get_price": PriceTool, "get_stock": StockTool}
both_calls = call("get_price", product="zorblat") + "\n" + call("get_stock", product="zorblat")
agent = tool_agent.ToolAgent(system_prompt=TOOL_SYSTEM_PROMPT, tool_parser_name="qwen", tool_map=two_tools)
env = FixedToolEnvironment(task, tool_map=two_tools, reward_fn=total_reward, max_steps=TOOL_MAX_TURNS)
trajectory = run_episode(agent, env, scripted_replies([both_calls, "21"]))
tool_replies = [message["content"] for message in agent.chat_completions if message["role"] == "tool"]
print(tool_replies)
print(chat_parser.parse(agent.chat_completions[3:5], add_generation_prompt=True))
assert sorted(tool_replies) == ["Tool returned result: 7", 'Tool returned result: {"units": 3}']
assert len(trajectory.steps) == 2

# %% [markdown]
# Both calls run in the same environment step (in parallel threads, so their
# order is not fixed), and each result becomes its own `tool` message. The
# chat parser renders consecutive tool messages as one user turn with two
# `<tool_response>` blocks, which is the layout of Qwen's chat template.

# %% [markdown]
# ## References
#
# - [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300): Shao et al., the paper that introduces GRPO.
# - [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629): Yao et al., the act-observe loop that agents follow.
# - [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347): Schulman et al., the clipped objective.
# - [Tunix on GitHub](https://github.com/google/tunix) and the [Tunix documentation](https://tunix.readthedocs.io/en/latest/): the `rl/agentic` package.
# - [Qwen function calling](https://qwen.readthedocs.io/en/latest/framework/function_call.html): the `<tool_call>` format.
# - Tunix issues: [#2398](https://github.com/google/tunix/issues/2398) (every sampler call uses key 0 by default), [#2050](https://github.com/google/tunix/issues/2050) (`finish` tool call), [#686](https://github.com/google/tunix/issues/686) and [#884](https://github.com/google/tunix/issues/884) (asyncio errors when loading Gemma in a notebook).
# - [Qwix on GitHub](https://github.com/google/qwix): LoRA for the actor.
# - [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct): the model card.

# %% [markdown]
# **Next:** [16 · DPO and distillation](../16_dpo_and_distillation/16_dpo_and_distillation.ipynb)
