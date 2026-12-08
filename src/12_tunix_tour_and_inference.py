# %% [markdown]
# # 12 · Tunix tour and inference
#
# **Goal.** Load a pretrained language model with Tunix, look at what it is
# made of, and generate text with it: chat templates, the KV cache, greedy
# decoding against sampling, batching, and one trap with random seeds.
#
# **Prerequisites.** Notebooks 05 (pytrees and state), 06 (sharding), 07 (Flax
# NNX) and 10 (transformers and the KV cache).
#
# **Runtime.** L4 GPU, around 5 minutes. The model is Qwen2.5-0.5B-Instruct
# (about 1 GB download, no access request needed). It also runs on a CPU,
# slowly. The smoke configuration replaces the model with a two-layer copy
# with random weights: the code paths are the same, the generated text is
# noise.

# %% [markdown]
# ## Install
#
# Tunix 0.1.8 needs Python 3.12 or newer and a JAX version below 0.11.1. Colab
# ships a newer JAX, so the cell below installs Tunix together with a JAX in
# the supported range, with CUDA support when a GPU is present.
#
# **After the install finishes, restart the runtime** (Runtime > Restart
# session) and run the notebook again from the top. JAX is already imported by
# Colab at that point, and the old version stays in memory until the restart.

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
import collections
import time

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from flax import nnx

import tunix
from tunix.models.automodel import AutoModel
from tunix.models.qwen2 import model as qwen2
from tunix.sft import utils as sft_utils

SMOKE = os.environ.get("SMOKE") == "1"
print("tunix", metadata.version("google-tunix"), "| jax", jax.__version__, "| flax", metadata.version("flax"))
print("devices", jax.devices())

# %% [markdown]
# ## What Tunix is
#
# Tunix is a JAX library for **post-training** language models: everything
# you do to a model after pretraining. It is built on the pieces from the
# first two parts of this course.
#
# | Piece | Library | Where you met it |
# |---|---|---|
# | Models are `nnx.Module` objects | Flax NNX | notebooks 07 to 11 |
# | Optimizers | Optax | notebook 06 |
# | Placement of arrays on devices | `jax.sharding.Mesh` | notebook 06 |
# | LoRA and quantization | Qwix | notebook 13 |
# | Checkpoints | Orbax | notebook 08 |
#
# What Tunix adds on top:
#
# | Task | Tunix class | PyTorch ecosystem equivalent | Notebook |
# |---|---|---|---|
# | Load a pretrained model | `AutoModel.from_pretrained` | `transformers.AutoModelForCausalLM` | 12 |
# | Generate text | `Sampler` | `model.generate` | 12 |
# | Supervised fine-tuning, LoRA | `PeftTrainer` | `peft` + `Trainer` | 13 |
# | Reinforcement learning with rewards | `GRPOLearner`, `PPOLearner` | `trl` GRPO trainer | 14 |
# | Multi-turn agents and environments | `AgenticGRPOLearner` | no standard equivalent | 15 |
# | Preference tuning, distillation | `DPOTrainer`, `DistillationTrainer` | `trl.DPOTrainer` | 16 |
#
# The model in every Tunix notebook is the same small one, so that what you
# learn here carries over: `Qwen/Qwen2.5-0.5B-Instruct`, a 0.5 billion
# parameter chat model.

# %% [markdown]
# ## The mesh
#
# Every Tunix model is created on a **mesh**: a named grid of devices
# (notebook 06). The model code annotates each weight with the mesh axes it
# may be split along. Tunix models use two axis names:
#
# - `fsdp`: the axis the batch and the weights are spread over ("fully
#   sharded data parallel");
# - `tp`: tensor parallelism, a second axis for splitting large matrices.
#
# With one GPU both axes have size 1. The mesh is still required, because the
# sharding annotations refer to its axis names. With 4 devices you would
# change the shape to `(4, 1)` and nothing else in the notebook.
#
# The axis types must be `Auto`. Recent JAX versions create meshes with
# `Explicit` axes by default, where the sharding becomes part of each array's
# type and every operation must state its output sharding. Tunix models are
# written for `Auto` axes, where the compiler decides. With an `Explicit`
# mesh the pretrained model loads, and then fails on its first forward pass
# with a `ShardingTypeError` in the embedding lookup.

# %%
mesh = jax.make_mesh((1, 1), ("fsdp", "tp"), axis_types=(jax.sharding.AxisType.Auto,) * 2)
print(mesh)

# %% [markdown]
# ## Loading the model
#
# `AutoModel.from_pretrained` downloads the checkpoint from the Hugging Face
# Hub, picks the matching Tunix architecture from the model name, and loads
# the `safetensors` weights into it. This is the same job you did by hand for
# the ViT in notebook 11. It returns the model and the local directory of the
# download, which also holds the tokenizer files.
#
# In smoke mode the function below builds the same architecture with two
# small layers and random weights instead.
#
# > **Gemma models and issues #686 / #884.** Some Gemma checkpoints are loaded
# > through Orbax rather than safetensors. In a notebook that path can print
# > `RuntimeError: cannot enter context` from asyncio, or stop the "run all"
# > after the loading cell, although the model did load. The workaround
# > reported in those issues is to put `await asyncio.sleep(0)` in a cell right
# > after loading, and to run the following cells again. The Qwen safetensors
# > path used in this course does not go through that code.

# %%
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"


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
    """Returns (model, tokenizer path)."""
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


start = time.perf_counter()
model, tokenizer_path = load_model()
print(f"loaded {type(model).__name__} in {time.perf_counter() - start:.1f} s | tokenizer files: {tokenizer_path}")
print(model.config)

# %% [markdown]
# The model is an ordinary `nnx.Module`. Everything from Part 2 applies:
# `nnx.state` gives its variables as a pytree, and `nnx.iter_graph` walks the
# module tree.
#
# The config above describes the architecture. Two entries are worth reading:
#
# - `num_heads` and `num_kv_heads` differ. Qwen2 uses **grouped-query
#   attention**: several query heads share one key/value head, which shrinks
#   the KV cache.
# - `use_tied_embedding=True`: the output layer reuses the input embedding
#   matrix, so there is no separate `lm_head` weight.
#
# Where are the parameters?

# %%
def parameter_groups(model):
    groups = collections.Counter()
    for path, value in nnx.iter_graph(model):
        if isinstance(value, nnx.Param):
            if "embedder" in path:
                groups["embedding"] += value.size
            elif "attn" in path:
                groups["attention"] += value.size
            elif "mlp" in path:
                groups["MLP"] += value.size
            else:
                groups["norms"] += value.size
    return groups


groups = parameter_groups(model)
total_parameters = sum(groups.values())
assert total_parameters == sum(leaf.size for leaf in jax.tree.leaves(nnx.state(model, nnx.Param)))
dtypes = {str(leaf.dtype) for leaf in jax.tree.leaves(nnx.state(model, nnx.Param))}
print(f"parameters: {total_parameters:,} | stored as {dtypes}")
for name, size in groups.most_common():
    print(f"  {name:10s} {size:>13,}  {100 * size / total_parameters:5.1f}%")

figure, axis = plt.subplots(figsize=(6, 3))
names = [name for name, _ in groups.most_common()]
bars = axis.barh(names, [groups[name] / 1e6 for name in names])
axis.bar_label(bars, labels=[f"{100 * groups[name] / total_parameters:.1f}%" for name in names], padding=3)
axis.invert_yaxis()
axis.margins(x=0.15)
axis.set(xlabel="parameters (millions)", title=f"Where the {total_parameters / 1e6:.0f} M parameters are")
plt.tight_layout()
plt.show()

# %% [markdown]
# In Qwen2.5-0.5B the MLP blocks hold about 64% of the parameters and the
# embedding table about 28%: one row per vocabulary entry, and the vocabulary
# has about 152,000 entries. For a model this small the embedding is a large
# share; in bigger models it shrinks. Attention is under 10%. (The smoke
# model is almost all embedding, because its layers are tiny.)

# %% [markdown]
# ## The tokenizer and the chat template
#
# `tunix.Tokenizer` wraps a Hugging Face tokenizer (or a SentencePiece one)
# behind a small common interface: `encode`, `decode`, `bos_id`, `eos_id`,
# `pad_id` and `apply_chat_template`.

# %%
tokenizer = tunix.Tokenizer(
    tokenizer_type="huggingface", tokenizer_path=tokenizer_path, add_bos=False, add_eos=False
)
ids = tokenizer.encode("JAX turns Python functions into compiled programs.")
print("token ids:", ids)
print("pieces:   ", [tokenizer.decode([token]) for token in ids])
print("bos:", tokenizer.bos_id(), "| eos:", tokenizer.eos_id(), repr(tokenizer.decode([tokenizer.eos_id()])),
      "| pad:", tokenizer.pad_id(), repr(tokenizer.decode([tokenizer.pad_id()])))

# %% [markdown]
# A chat model was trained on conversations written in one exact text format,
# with special tokens that mark who is speaking. The **chat template** turns a
# list of messages into that format. Sending plain text to a chat model works,
# but the answers are worse, because the input no longer looks like the
# training data.
#
# `add_generation_prompt=True` ends the prompt with the header of the
# assistant's turn, so that the next token the model predicts is the first
# token of its answer.

# %%
def chat(user_message, system_message=None):
    messages = [{"role": "system", "content": system_message}] if system_message else []
    messages.append({"role": "user", "content": user_message})
    return tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)


prompt = chat("What is the capital of France? Answer with one word.")
print(prompt)
assert prompt.endswith("<|im_start|>assistant\n")

# %% [markdown]
# Qwen marks the start and end of each turn with `<|im_start|>` and
# `<|im_end|>`. Without a system message of your own, its template inserts a
# default one. `<|im_end|>` is also the tokenizer's end-of-sequence token, so
# generation stops when the model closes its turn.

# %% [markdown]
# ## One forward pass by hand
#
# Before using the sampler, call the model directly once. A Tunix model takes
# four arguments:
#
# ```python
# logits, cache = model(input_tokens, positions, cache, attention_mask)
# ```
#
# | Argument | Shape | Meaning |
# |---|---|---|
# | `input_tokens` | `[batch, length]` | token ids |
# | `positions` | `[batch, length]` | position of each token, used by the rotary embeddings |
# | `cache` | dict or `None` | the KV cache; `None` for a full forward pass |
# | `attention_mask` | `[batch, length, length]` | which tokens each token may attend to |
#
# Unlike a Hugging Face model, nothing is built for you: positions and the
# causal mask are explicit inputs. `tunix.sft.utils` has helpers for both.
# Model code runs inside `with jax.set_mesh(mesh):` so the sharding
# annotations can be resolved.

# %%
def next_token_logits(model, prompt):
    """Logits for the token that follows `prompt`: an array of vocabulary size."""
    tokens = np.array([tokenizer.encode(prompt)], np.int32)
    mask = tokens != tokenizer.pad_id()
    with jax.set_mesh(mesh):
        logits, _ = model(
            tokens, sft_utils.build_positions_from_mask(mask), None, sft_utils.make_causal_attn_mask(mask)
        )
    print("tokens", tokens.shape, "-> logits", logits.shape, logits.dtype)
    return np.asarray(logits[0, -1], np.float32)


logits = next_token_logits(model, prompt)
top = np.argsort(logits)[::-1][:5]
probabilities = np.asarray(jax.nn.softmax(logits))
for token in top:
    print(f"  {tokenizer.decode([int(token)])!r:14s} logit {logits[token]:7.2f}   probability {probabilities[token]:.3f}")

# %% [markdown]
# The model returns one row of logits per input position. The last row is the
# prediction for the next token. Text generation is this step in a loop:
# choose a token from that distribution, append it, predict again.
#
# **Temperature** rescales the logits before the softmax. Below 1 it sharpens
# the distribution towards the most likely token; above 1 it flattens it.
# Temperature 0 is the limit where the most likely token is always chosen:
# greedy decoding. The figure shows the ten most likely next tokens for an
# open-ended prompt at three temperatures.

# %%
open_prompt = chat("Write one sentence about the sea.")
open_logits = next_token_logits(model, open_prompt)
top = np.argsort(open_logits)[::-1][:10]
labels = [ascii(tokenizer.decode([int(token)]))[1:-1] for token in top]   # ascii() escapes other scripts

figure, axes = plt.subplots(1, 3, figsize=(12, 3.2), sharey=True)
for axis, temperature in zip(axes, (0.5, 1.0, 1.5)):
    scaled = np.asarray(jax.nn.softmax(open_logits / temperature))
    axis.bar(range(len(top)), scaled[top])
    axis.set_xticks(range(len(top)), labels, rotation=60, ha="right", fontsize=8)
    axis.set_title(f"temperature {temperature}")
axes[0].set_ylabel("probability")
figure.suptitle("The ten most likely first tokens of the answer")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## The sampler
#
# `tunix.Sampler` runs the generation loop for you, compiled with `jit`, with
# a **KV cache** (notebook 10): the keys and values of earlier tokens are
# stored, so each new token costs one step instead of a full pass over the
# whole sequence.
#
# In JAX the cache must have a fixed shape, so you size it up front with
# `CacheConfig`. `cache_size` is the largest total length (prompt plus
# generated tokens) the sampler can handle. The other three fields describe
# the shape of the arrays to allocate and come from the model config.

# %%
CACHE_SIZE = 256
sampler = tunix.Sampler(
    transformer=model,
    tokenizer=tokenizer,
    cache_config=tunix.CacheConfig(
        cache_size=CACHE_SIZE,
        num_layers=model.config.num_layers,
        num_kv_heads=model.config.num_kv_heads,
        head_dim=model.config.head_dim,
    ),
)

MAX_PROMPT_LENGTH = 64
MAX_NEW_TOKENS = 12 if SMOKE else 32

output = sampler(input_strings=[prompt], max_generation_steps=MAX_NEW_TOKENS, max_prompt_length=MAX_PROMPT_LENGTH)
print("answer:", repr(output.text[0]))
print("generated tokens:", len(output.tokens[0]))

# %% [markdown]
# With the real model the answer is `Paris`, and far fewer tokens than
# `max_generation_steps` are generated: the loop stops at the end-of-sequence
# token. (The random smoke model prints noise and usually runs to the limit.)
#
# The arguments you will use most:
#
# | Argument | Meaning |
# |---|---|
# | `input_strings` | a list of prompts; they are decoded as one batch |
# | `max_generation_steps` | upper limit of new tokens |
# | `max_prompt_length` | prompts are left-padded to this length; fix it to avoid recompiling for every prompt length |
# | `temperature`, `top_p`, `top_k` | sampling controls |
# | `seed` | integer or JAX key for sampling |
# | `echo` | include the prompt in the returned text |
# | `return_logprobs` | also return the log-probability of each generated token |
#
# The result is a `SamplerOutput` with `text`, `tokens`, `logprobs` and the
# padded prompt tokens.
#
# No `top_p` and no `beam_size` means **greedy** decoding, whatever the
# temperature. So the first token of the greedy answer must be the most
# likely token from the hand-made forward pass above:

# %%
first_greedy_token = int(output.tokens[0][0])
print("sampler:", first_greedy_token, "| forward pass:", int(np.argmax(logits)))
assert first_greedy_token == int(np.argmax(logits))

# %% [markdown]
# ### The cache size is a hard limit
#
# The prompt length plus the number of new tokens must fit in `cache_size`.
# The sampler checks this before running and raises an error.

# %%
try:
    sampler(input_strings=[prompt], max_generation_steps=CACHE_SIZE, max_prompt_length=MAX_PROMPT_LENGTH)
except ValueError as error:
    print("ValueError:", str(error)[:200])

# %% [markdown]
# ## Sampling, and the seed trap
#
# Passing `top_p` switches the sampler from greedy decoding to sampling.
# `top_p=1.0` samples from the full distribution; a smaller value keeps only
# the most likely tokens whose probabilities add up to `top_p` (nucleus
# sampling).
#
# In JAX, randomness comes from an explicit key (notebook 04), and the
# sampler follows that rule strictly. **If you do not pass `seed`, the sampler
# uses key 0 on every call.** Calling it twice with the same prompt then gives
# the same "random" sample twice. In PyTorch, `model.generate(do_sample=True)`
# draws from a global generator and returns a different text every time, so
# this is easy to miss.

# %%
def sample(seed):
    result = sampler(
        input_strings=[open_prompt], max_generation_steps=MAX_NEW_TOKENS, max_prompt_length=MAX_PROMPT_LENGTH,
        temperature=1.0, top_p=1.0, seed=seed,
    )
    return result.text[0]


without_seed = [sample(None) for _ in range(3)]
with_seeds = [sample(seed) for seed in (1, 2, 3)]

print("seed=None, three calls:")
for text in without_seed:
    print("  ", repr(text))
print("seed=1, 2, 3:")
for text in with_seeds:
    print("  ", repr(text))

assert len(set(without_seed)) == 1, "expected identical samples when no seed is passed"
assert len(set(with_seeds)) > 1, "expected different samples for different seeds"

# %% [markdown]
# Three calls without a seed give one text; three seeds give different
# texts.
#
# This matters far beyond inference. Reinforcement learning with GRPO
# (notebook 14) samples several answers per prompt and learns from the
# differences between them. If every answer is identical there is nothing to
# learn from. Tunix issue #2398 reports exactly this for the agentic learner
# of notebook 15, where the default configuration passes no seed. Single-turn GRPO
# (notebook 14) has it too: every training step reuses the same key.
#
# A small wrapper that passes a new seed on every call is all it takes:

# %%
class SeededSampler:
    """Calls a Tunix sampler with a fresh seed each time, unless one is given."""

    def __init__(self, sampler, seed=0):
        self.sampler = sampler
        self.next_seed = seed

    def __call__(self, *args, seed=None, **kwargs):
        if seed is None:
            seed, self.next_seed = self.next_seed, self.next_seed + 1
        return self.sampler(*args, seed=seed, **kwargs)


seeded = SeededSampler(sampler, seed=100)
texts = [
    seeded(input_strings=[open_prompt], max_generation_steps=MAX_NEW_TOKENS, max_prompt_length=MAX_PROMPT_LENGTH,
           temperature=1.0, top_p=1.0).text[0]
    for _ in range(3)
]
for text in texts:
    print(repr(text))
assert len(set(texts)) > 1

# %% [markdown]
# Inside one call, the rows of a batch do get different random numbers. The
# trap is only about repeated calls.

# %%
batch_output = sampler(
    input_strings=[open_prompt] * 3, max_generation_steps=MAX_NEW_TOKENS, max_prompt_length=MAX_PROMPT_LENGTH,
    temperature=1.0, top_p=1.0, seed=7,
)
for text in batch_output.text:
    print(repr(text))
print("distinct texts in one batch of 3:", len(set(batch_output.text)))

# %% [markdown]
# ## Speed: compilation and batching
#
# The sampler compiles two functions on first use: one that processes the
# prompt and one that runs the decoding loop. Compilation depends on the
# **shapes**: batch size, `max_prompt_length` and `max_generation_steps`. A
# call with new shapes compiles again; a call with shapes seen before reuses
# the compiled code. This is the `jit` behaviour of notebook 03 at the scale
# of a language model.

# %%
TIMING_PROMPT_LENGTH = 48     # a prompt length not used above, so every batch size is a new shape


def timed(batch_size, steps=MAX_NEW_TOKENS):
    start = time.perf_counter()
    result = sampler(
        input_strings=[open_prompt] * batch_size, max_generation_steps=steps, max_prompt_length=TIMING_PROMPT_LENGTH,
        temperature=1.0, top_p=1.0, seed=batch_size,
    )
    seconds = time.perf_counter() - start
    return seconds, sum(len(tokens) for tokens in result.tokens)


BATCH_SIZES = (1, 2, 4) if SMOKE else (1, 2, 4, 8, 16)
first_call, steady, throughput = [], [], []
for batch_size in BATCH_SIZES:
    first_seconds, _ = timed(batch_size)          # new batch size: compiles
    seconds, generated = timed(batch_size)        # same shapes: compiled code is reused
    first_call.append(first_seconds)
    steady.append(seconds)
    throughput.append(generated / seconds)
    print(f"batch {batch_size:2d}: first call {first_seconds:6.2f} s | second call {seconds:6.2f} s "
          f"| {generated} tokens | {generated / seconds:7.1f} tokens/s")

# %%
figure, (time_axis, speed_axis) = plt.subplots(1, 2, figsize=(10, 3.4))
positions = np.arange(len(BATCH_SIZES))
time_axis.bar(positions - 0.2, first_call, width=0.4, label="first call (compiles)")
time_axis.bar(positions + 0.2, steady, width=0.4, label="second call")
time_axis.set_xticks(positions, BATCH_SIZES)
time_axis.set_yscale("log")
time_axis.set(xlabel="batch size", ylabel="seconds (log scale)", title="Compile once per shape")
time_axis.legend()

speed_axis.plot(BATCH_SIZES, throughput, marker="o")
speed_axis.set_xscale("log", base=2)
speed_axis.set_xticks(BATCH_SIZES, BATCH_SIZES)
speed_axis.set(xlabel="batch size", ylabel="generated tokens per second", title="Throughput")
plt.tight_layout()
plt.show()

# %% [markdown]
# On a GPU the first call with a new shape is much slower than the second:
# that gap is compilation. On a CPU, running a 0.5 B model takes so long that
# compilation is a small part of either call and the two bars look alike.
#
# Read the left panel as the cost of a new shape, and the right panel as the
# reason to batch: decoding several prompts together costs little more time
# per step than decoding one, as long as the device has capacity to spare.
# Rows that reach the end-of-sequence token early stop counting, so the
# number of generated tokens is not always `batch size x steps`.
#
# For the reinforcement learning notebooks, generation speed is what limits
# training speed: every training step first generates a batch of answers.

# %% [markdown]
# ## Common pitfalls
#
# - **Not restarting after the install.** The old JAX stays imported and
#   Tunix fails with errors that have nothing to do with your code.
# - **No `seed` when sampling.** Repeated calls return the same text. Pass a
#   new seed per call, or use a wrapper like `SeededSampler` (issue #2398).
# - **Expecting `temperature` alone to sample.** Without `top_p` the sampler
#   is greedy.
# - **A cache that is too small.** `max_prompt_length + max_generation_steps`
#   must fit in `cache_size`. A cache that is far too large wastes memory:
#   it is allocated in full for every row of the batch.
# - **Changing shapes on every call.** Each new batch size, prompt length or
#   step count compiles again. Fix `max_prompt_length` and reuse batch sizes.
# - **Skipping the chat template.** The model answers, but worse.
# - **`return_logits=True` with Qwen2.** In Tunix 0.1.8 it raises
#   `AttributeError: 'Qwen2' object has no attribute 'num_embed'`. Use
#   `return_logprobs=True`, or a direct forward pass as in this notebook.
# - **A mesh with `Explicit` axes.** `jax.make_mesh` without `axis_types`
#   gives one, and the loaded model then raises `ShardingTypeError`. Pass
#   `axis_types=(jax.sharding.AxisType.Auto,) * 2`.
# - **A model call outside `with jax.set_mesh(mesh):`.** Calls made by `Sampler` and the
#   trainers handle this; your own direct calls should be inside the block.
# - **Gemma loading errors from asyncio** (issues #686, #884): see the note
#   in the loading section.

# %% [markdown]
# ## Exercises
#
# 1. Write `top_k_probabilities(logits, k)` that keeps the `k` most likely
#    tokens, renormalises, and returns the result. Check that it sums to 1 and
#    has exactly `k` non-zero entries.
# 2. Use `return_logprobs=True` to compute the total log-probability of a
#    greedy answer and of a sampled answer to the same prompt. Which one is
#    higher, and why is that expected?
# 3. Generate with `top_p` 0.5 and 1.0 for five seeds each and count the
#    distinct texts.
# 4. Send two prompts of very different lengths in one batch. Print
#    `output.padded_prompt_tokens` and find the padding.
# 5. Add a system message that asks for answers in Spanish and compare.

# %% [markdown]
# ## Solutions
#
# Exercises 1 and 2 are solved below; 3 to 5 are small variations of cells
# above.

# %%
# Exercise 1
def top_k_probabilities(logits, k):
    probabilities = np.asarray(jax.nn.softmax(logits))
    keep = np.argsort(probabilities)[::-1][:k]
    filtered = np.zeros_like(probabilities)
    filtered[keep] = probabilities[keep]
    return filtered / filtered.sum()


filtered = top_k_probabilities(open_logits, 5)
print("non-zero entries:", int((filtered > 0).sum()), "| sum:", round(float(filtered.sum()), 6))
assert (filtered > 0).sum() == 5 and abs(filtered.sum() - 1.0) < 1e-5

# %%
# Exercise 2
common = dict(input_strings=[open_prompt], max_generation_steps=MAX_NEW_TOKENS, max_prompt_length=MAX_PROMPT_LENGTH,
              return_logprobs=True)
greedy = sampler(**common)
sampled = sampler(**common, temperature=1.0, top_p=1.0, seed=11)
greedy_mean = float(np.mean(greedy.logprobs[0]))
sampled_mean = float(np.mean(sampled.logprobs[0]))
print(f"greedy : {len(greedy.logprobs[0])} tokens, mean log-probability {greedy_mean:.3f}")
print(f"sampled: {len(sampled.logprobs[0])} tokens, mean log-probability {sampled_mean:.3f}")

# %% [markdown]
# Greedy decoding picks the most likely token at each step, so its average
# log-probability per token is usually the higher of the two. It is not a
# guarantee about the whole sequence: a sampled sequence can end up in a
# region where the model is very confident. Compare means rather than sums,
# because the two answers can have different lengths.

# %% [markdown]
# ## References
#
# - [Tunix on GitHub](https://github.com/google/tunix) and the [Tunix documentation](https://tunix.readthedocs.io/en/latest/).
# - [google-tunix 0.1.8 on PyPI](https://pypi.org/project/google-tunix/0.1.8/): the version pinned here, with its dependency ranges.
# - [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct): the model card.
# - [Qwen2.5 Technical Report](https://arxiv.org/abs/2412.15115): the model family.
# - [Chat templates](https://huggingface.co/docs/transformers/chat_templating): Hugging Face guide to the format used by `apply_chat_template`.
# - [The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751): Holtzman et al., nucleus (top-p) sampling.
# - [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864): Su et al., what the `positions` argument feeds.
# - [JAX: Introduction to parallel programming](https://docs.jax.dev/en/latest/sharded-computation.html): meshes and sharding.
# - [JAX installation](https://docs.jax.dev/en/latest/installation.html): CPU and CUDA wheels.
# - Tunix issues: [#2398](https://github.com/google/tunix/issues/2398) (every sampler call uses key 0 by default), [#686](https://github.com/google/tunix/issues/686) and [#884](https://github.com/google/tunix/issues/884) (asyncio errors when loading Gemma in a notebook).

# %% [markdown]
# **Next:** [13 · LoRA and QLoRA fine-tuning](../13_lora_qlora_finetuning/13_lora_qlora_finetuning.ipynb)
