# %% [markdown]
# # 10 · A GPT-style transformer from scratch
#
# **Goal.** Build a decoder-only transformer language model with nothing but
# `nnx.Linear`, `nnx.Embed` and `nnx.LayerNorm`: causal self-attention written
# by hand, a BPE tokenizer, a training recipe with warmup and weight decay,
# and fast generation with a key-value cache.
#
# **Prerequisites.** Notebooks 07 to 09.
#
# **Runtime.** L4 GPU, roughly 5 to 10 minutes for the full run. The smoke
# configuration runs on CPU in under a minute.

# %%
import importlib.metadata as metadata
import os
import subprocess
import sys

from packaging.version import Version

if Version(metadata.version("flax")) < Version("0.12.5"):
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-U", "flax>=0.12.5", "optax"])
    print("Flax was upgraded. Restart the runtime (Runtime > Restart session) and run this cell again.")

try:
    metadata.version("tokenizers")
except metadata.PackageNotFoundError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "tokenizers"])

# %%
import time
import urllib.request
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import optax
from flax import nnx

SMOKE = os.environ.get("SMOKE") == "1"
print("jax", jax.__version__, "| flax", metadata.version("flax"))
print("devices", jax.devices())

# %% [markdown]
# ## From recurrence to attention
#
# The LSTM of notebook 09 compresses everything it has read into a fixed-size
# carry and processes characters one after another. A transformer keeps every
# previous position available and lets each position **look up** what it
# needs with attention. All positions are processed in parallel during
# training, which is why transformers scale so well on accelerators.
#
# The model here is the GPT architecture:
#
# ```
# tokens -> token embedding + position embedding
#        -> N x [ LayerNorm -> causal self-attention -> + residual
#                 LayerNorm -> MLP                   -> + residual ]
#        -> LayerNorm -> logits over the vocabulary
# ```

# %%
@dataclass(frozen=True)
class Config:
    vocab_size: int
    context: int       # maximum sequence length
    layers: int
    heads: int
    width: int         # embedding size
    dropout: float = 0.1


if SMOKE:
    VOCAB_SIZE, BATCH_SIZE, STEPS = 512, 8, 30
    config = Config(vocab_size=VOCAB_SIZE, context=32, layers=2, heads=2, width=64)
else:
    VOCAB_SIZE, BATCH_SIZE, STEPS = 2048, 64, 4000
    config = Config(vocab_size=VOCAB_SIZE, context=256, layers=6, heads=6, width=384)
print(config)

# %% [markdown]
# ## Tokenization: byte-pair encoding
#
# Characters make sequences long and force the model to learn spelling.
# Whole words make the vocabulary huge and cannot represent unseen words.
# **Byte-pair encoding (BPE)** sits in between: start from bytes and repeatedly
# merge the most frequent adjacent pair into a new token, until the vocabulary
# reaches the size you chose. Frequent words become one token; rare words are
# split into pieces. Every modern LLM uses a variant of this.
#
# Here a small BPE vocabulary is trained on the text itself with the
# `tokenizers` library.

# %%
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
text = urllib.request.urlopen(URL, timeout=60).read().decode("utf-8")

tokenizer = Tokenizer(models.BPE())
tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tokenizer.decoder = decoders.ByteLevel()
trainer = trainers.BpeTrainer(
    vocab_size=VOCAB_SIZE,
    initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    show_progress=False,
)
tokenizer.train_from_iterator(text.split("\n\n"), trainer)

sample = "ROMEO:\nBut, soft! what light through yonder window breaks?"
encoded = tokenizer.encode(sample)
print(encoded.tokens)
print("characters:", len(sample), "-> tokens:", len(encoded.ids))
assert tokenizer.decode(encoded.ids) == sample

# %% [markdown]
# `Ġ` marks a leading space and `Ċ` a newline in the byte-level alphabet.

# %%
data = np.array(tokenizer.encode(text).ids, dtype=np.int32)
split = int(len(data) * 0.9)
train_data, valid_data = data[:split], data[split:]
print(f"{len(text):,} characters -> {len(data):,} tokens ({len(text) / len(data):.2f} characters per token)")


def sample_batch(source, rng):
    starts = rng.integers(0, len(source) - config.context - 1, size=BATCH_SIZE)
    windows = np.stack([source[start : start + config.context + 1] for start in starts])
    return windows[:, :-1], windows[:, 1:]


# %% [markdown]
# ## Causal self-attention, by hand
#
# For every position, attention computes a weighted average of the values at
# all positions, where the weights come from how well the position's **query**
# matches each position's **key**:
#
# $$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d}} + \text{mask}\right) V$$
#
# Three details make it a GPT attention layer.
#
# - **Causal mask.** Position `t` may only attend to positions `<= t`.
#   Otherwise the model could read the answer it is supposed to predict.
#   Masked scores are set to `-inf` so the softmax gives them weight zero.
# - **Multiple heads.** The width is split into `heads` independent attention
#   computations that can specialise.
# - **One projection for Q, K and V.** A single linear layer produces all
#   three, then they are split.

# %%
class CausalSelfAttention(nnx.Module):
    def __init__(self, config: Config, *, rngs: nnx.Rngs):
        assert config.width % config.heads == 0
        self.heads = config.heads
        self.head_width = config.width // config.heads
        self.qkv = nnx.Linear(config.width, 3 * config.width, use_bias=False, rngs=rngs)
        self.proj = nnx.Linear(config.width, config.width, rngs=rngs)
        self.dropout = nnx.Dropout(config.dropout)

    def __call__(self, x, rngs=None):
        batch, time, width = x.shape
        # (batch, time, 3 * width) -> three tensors of (batch, heads, time, head_width)
        qkv = self.qkv(x).reshape(batch, time, 3, self.heads, self.head_width)
        q, k, v = (qkv[:, :, index].transpose(0, 2, 1, 3) for index in range(3))

        scores = q @ k.swapaxes(-1, -2) / jnp.sqrt(self.head_width)       # (batch, heads, time, time)
        causal = jnp.tril(jnp.ones((time, time), dtype=bool))
        scores = jnp.where(causal, scores, -jnp.inf)
        weights = self.dropout(jax.nn.softmax(scores, axis=-1), rngs=rngs)

        out = (weights @ v).transpose(0, 2, 1, 3).reshape(batch, time, width)
        return self.dropout(self.proj(out), rngs=rngs)

    def decode(self, x, cache, position):
        """One new token per sequence, reusing cached keys and values.

        x: (batch, width). cache: {"k", "v"} of (batch, heads, context, head_width).
        """
        batch = x.shape[0]
        q, k, v = self.qkv(x).reshape(batch, 3, self.heads, self.head_width).transpose(1, 0, 2, 3)
        keys = cache["k"].at[:, :, position].set(k)
        values = cache["v"].at[:, :, position].set(v)

        scores = jnp.einsum("bhd,bhtd->bht", q, keys) / jnp.sqrt(self.head_width)
        filled = jnp.arange(keys.shape[2]) <= position                    # ignore empty cache slots
        weights = jax.nn.softmax(jnp.where(filled, scores, -jnp.inf), axis=-1)
        out = jnp.einsum("bht,bhtd->bhd", weights, values).reshape(batch, -1)
        return self.proj(out), {"k": keys, "v": values}


# %% [markdown]
# `decode` is the inference-time version used later for fast generation.
# Ignore it for now; the training path is `__call__`.
#
# ### Checking causality
#
# A correct causal mask means the output at position `t` does not depend on
# any input after `t`. Change the last position and confirm that earlier
# outputs do not move.

# %%
attention = nnx.view(CausalSelfAttention(config, rngs=nnx.Rngs(0)), deterministic=True)
x = jax.random.normal(jax.random.key(0), (1, 8, config.width))
x_changed = x.at[:, -1].add(10.0)

before, after = attention(x), attention(x_changed)
np.testing.assert_allclose(before[:, :-1], after[:, :-1], atol=1e-5)
assert not np.allclose(before[:, -1], after[:, -1])
print("earlier positions are unaffected by a change at the last position")

# %% [markdown]
# Flax ships `nnx.MultiHeadAttention`, which does the same job and is what you
# would normally use. Writing it once by hand makes the KV cache below
# understandable.

# %% [markdown]
# ## The transformer block and the model

# %%
class MLP(nnx.Module):
    def __init__(self, config: Config, *, rngs: nnx.Rngs):
        self.expand = nnx.Linear(config.width, 4 * config.width, rngs=rngs)
        self.contract = nnx.Linear(4 * config.width, config.width, rngs=rngs)
        self.dropout = nnx.Dropout(config.dropout)

    def __call__(self, x, rngs=None):
        return self.dropout(self.contract(nnx.gelu(self.expand(x))), rngs=rngs)


class Block(nnx.Module):
    """Pre-norm transformer block: normalize, transform, add back."""

    def __init__(self, config: Config, *, rngs: nnx.Rngs):
        self.norm1 = nnx.LayerNorm(config.width, rngs=rngs)
        self.attention = CausalSelfAttention(config, rngs=rngs)
        self.norm2 = nnx.LayerNorm(config.width, rngs=rngs)
        self.mlp = MLP(config, rngs=rngs)

    def __call__(self, x, rngs=None):
        x = x + self.attention(self.norm1(x), rngs)
        return x + self.mlp(self.norm2(x), rngs)

    def decode(self, x, cache, position):
        attended, cache = self.attention.decode(self.norm1(x), cache, position)
        x = x + attended
        return x + self.mlp(self.norm2(x)), cache


class GPT(nnx.Module):
    def __init__(self, config: Config, *, rngs: nnx.Rngs):
        self.config = config
        init = nnx.initializers.normal(0.02)
        self.token_embed = nnx.Embed(config.vocab_size, config.width, embedding_init=init, rngs=rngs)
        self.position_embed = nnx.Embed(config.context, config.width, embedding_init=init, rngs=rngs)
        self.dropout = nnx.Dropout(config.dropout)
        self.blocks = nnx.List([Block(config, rngs=rngs) for _ in range(config.layers)])
        self.norm = nnx.LayerNorm(config.width, rngs=rngs)

    def logits(self, x):
        # Weight tying: the output projection reuses the token embedding matrix.
        return self.norm(x) @ self.token_embed.embedding[...].T

    def __call__(self, tokens, rngs=None):
        """tokens: (batch, time) with time <= context. Returns (batch, time, vocab)."""
        positions = jnp.arange(tokens.shape[1])
        x = self.dropout(self.token_embed(tokens) + self.position_embed(positions), rngs=rngs)
        for block in self.blocks:
            x = block(x, rngs)
        return self.logits(x)

    # ---- inference with a key-value cache --------------------------------
    def init_cache(self, batch):
        shape = (batch, self.config.heads, self.config.context, self.config.width // self.config.heads)
        return [{"k": jnp.zeros(shape), "v": jnp.zeros(shape)} for _ in range(self.config.layers)]

    def decode_step(self, token, position, cache):
        """token: (batch,). Returns logits (batch, vocab) and the updated cache."""
        x = self.token_embed(token) + self.position_embed(position)
        new_cache = []
        for block, layer_cache in zip(self.blocks, cache):
            x, layer_cache = block.decode(x, layer_cache, position)
            new_cache.append(layer_cache)
        return self.logits(x), new_cache


model = GPT(config, rngs=nnx.Rngs(0))
parameter_count = sum(leaf.size for leaf in jax.tree.leaves(nnx.state(model, nnx.Param)))
print(f"parameters: {parameter_count:,}")

# %% [markdown]
# Design choices worth knowing by name:
#
# - **Pre-norm.** LayerNorm is applied before attention and MLP, inside the
#   residual branch. It trains more stably than the original post-norm layout.
# - **Learned position embeddings.** Attention itself is order-blind, so the
#   position has to be added to the input. Larger models use rotary embeddings
#   (RoPE) instead; Qwen2.5, which you fine-tune in Part 3, is one of them.
# - **Weight tying.** The same matrix embeds tokens and scores them at the
#   output, which saves parameters and usually helps small models.

# %% [markdown]
# ## Training
#
# The recipe is the standard one for transformers: AdamW, linear warmup then
# cosine decay, gradient clipping, and weight decay on matrices only (not on
# biases, LayerNorm parameters).

# %%
def decay_mask(params):
    """Decay parameters with 2 or more dimensions: kernels and embeddings."""
    return jax.tree.map(lambda leaf: leaf.ndim >= 2, params)


schedule = optax.warmup_cosine_decay_schedule(
    init_value=0.0, peak_value=1e-3, warmup_steps=max(1, STEPS // 20), decay_steps=STEPS, end_value=1e-5
)
optimizer = nnx.Optimizer(
    model,
    optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(schedule, b2=0.95, weight_decay=0.1, mask=decay_mask),
    ),
    wrt=nnx.Param,
)

train_model = nnx.view(model, deterministic=False)
eval_model = nnx.view(model, deterministic=True)


def loss_fn(model, tokens, targets, rngs=None):
    logits = model(tokens, rngs)
    return optax.softmax_cross_entropy_with_integer_labels(logits, targets).mean()


@nnx.jit
def train_step(model, optimizer, rngs, tokens, targets):
    loss, grads = nnx.value_and_grad(loss_fn)(model, tokens, targets, rngs)
    optimizer.update(model, grads)
    return loss


@nnx.jit
def eval_loss(model, tokens, targets):
    return loss_fn(model, tokens, targets)


def validation_loss(model, batches=4 if SMOKE else 20):
    rng = np.random.default_rng(123)
    return float(np.mean([eval_loss(model, *sample_batch(valid_data, rng)) for _ in range(batches)]))


# %% [markdown]
# The learning rate over the whole run. The vertical axis is logarithmic
# because the rate ends two orders of magnitude below its peak.

# %%
schedule_steps = np.arange(STEPS)
learning_rates = np.asarray(jax.vmap(schedule)(jnp.asarray(schedule_steps)))

figure, axis = plt.subplots(figsize=(6, 3.2))
axis.plot(schedule_steps[1:], learning_rates[1:])            # step 0 has rate 0, which a log axis cannot show
axis.set_yscale("log")
axis.set(xlabel="training step", ylabel="learning rate (log scale)", title="Linear warmup, then cosine decay")
plt.tight_layout()
plt.show()
print(f"peak {learning_rates.max():.1e} at step {int(learning_rates.argmax())}, last step {learning_rates[-1]:.1e}")

# %%
rngs = nnx.Rngs(1)
rng = np.random.default_rng(0)
initial_validation = validation_loss(eval_model)
print(f"initial validation loss {initial_validation:.3f} (uniform guess: {np.log(VOCAB_SIZE):.3f})")

train_losses = []                                   # one value per step
validation_curve = [(0, initial_validation)]        # (step, loss)

start = time.perf_counter()
for step in range(1, STEPS + 1):
    loss = train_step(train_model, optimizer, rngs, *sample_batch(train_data, rng))
    train_losses.append(loss)
    if step % (STEPS // 5) == 0:
        validation_curve.append((step, validation_loss(eval_model)))
        print(
            f"step {step:5d}  train loss {float(loss):.3f}  validation loss {validation_curve[-1][1]:.3f}  "
            f"({time.perf_counter() - start:.0f} s)"
        )

final_validation = validation_loss(eval_model)
assert final_validation < initial_validation

# %%
validation_steps, validation_values = zip(*validation_curve)

figure, axis = plt.subplots(figsize=(7, 3.8))
axis.plot(np.arange(1, STEPS + 1), np.asarray(train_losses), linewidth=0.8, alpha=0.7, label="training batch")
axis.plot(validation_steps, validation_values, marker="o", label="validation")
axis.axhline(np.log(VOCAB_SIZE), color="gray", linestyle="--", label="uniform guess")
axis.set(xlabel="training step", ylabel="cross-entropy loss (nats per token)", title="Training and validation loss")
axis.legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# In the plot, follow the two curves from the dashed line down and watch the
# distance between them: the step where the validation curve stops following
# the training curve is where the model starts to memorise.
#
# On this small dataset the training loss keeps falling while the validation
# loss flattens and eventually rises: a model of this size memorises one
# megabyte of text easily. That is expected here. More data is the real fix;
# more dropout or fewer steps are the available knobs.

# %% [markdown]
# ## Generation, the slow way
#
# The direct approach: run the whole model on the sequence so far, take the
# logits at the last position, sample, append, repeat. Shapes must stay fixed
# under `jit`, so the sequence lives in a fixed-size buffer and the causal
# mask guarantees that the unused tail does not affect the positions before
# it.

# %%
def sample_token(key, logits, temperature, top_k):
    logits = logits / temperature
    kth_largest = jnp.sort(logits)[-top_k]
    return jax.random.categorical(key, jnp.where(logits < kth_largest, -jnp.inf, logits))


@nnx.jit(static_argnums=3)
def generate_naive(model, key, prompt, length, temperature=0.8, top_k=40):
    prompt_length = prompt.shape[0]
    buffer = jnp.zeros(model.config.context, jnp.int32).at[:prompt_length].set(prompt)

    def step(buffer, inputs):
        step_key, position = inputs
        logits = model(buffer[None])[0, position - 1]         # full forward pass, every step
        token = sample_token(step_key, logits, temperature, top_k)
        return buffer.at[position].set(token), token

    positions = prompt_length + jnp.arange(length)
    _, tokens = jax.lax.scan(step, buffer, (jax.random.split(key, length), positions))
    return tokens


# %% [markdown]
# Each step recomputes attention for every earlier position, although nothing
# about them has changed. Generating `n` tokens costs `n` full forward passes.
#
# ## Generation with a KV cache
#
# In a causal model, the keys and values of past positions never change once
# computed, because those positions cannot see what comes later. So store
# them. Each new token then needs only:
#
# 1. its own query, key and value;
# 2. one attention lookup over the cached keys and values.
#
# That is what `CausalSelfAttention.decode` does: write the new key and value
# into slot `position` of a fixed-size cache, then attend over the filled
# slots. Every production LLM server works this way, and Tunix's sampler takes
# a `CacheConfig(cache_size=...)` for exactly this buffer.

# %%
@nnx.jit(static_argnums=3)
def generate_cached(model, key, prompt, length, temperature=0.8, top_k=40):
    prompt_length = prompt.shape[0]

    def feed(cache, inputs):                       # fill the cache with the prompt
        token, position = inputs
        logits, cache = model.decode_step(token[None], position, cache)
        return cache, logits[0]

    cache, prompt_logits = jax.lax.scan(feed, model.init_cache(1), (prompt, jnp.arange(prompt_length)))

    def step(state, inputs):
        cache, last_logits = state
        step_key, position = inputs
        token = sample_token(step_key, last_logits, temperature, top_k)
        logits, cache = model.decode_step(token[None], position, cache)
        return (cache, logits[0]), token

    positions = prompt_length + jnp.arange(length)
    _, tokens = jax.lax.scan(step, (cache, prompt_logits[-1]), (jax.random.split(key, length), positions))
    return tokens


# %% [markdown]
# ### The cache must give the same answer
#
# A KV cache is an optimization, so it must not change the result. Feed a
# sequence token by token through `decode_step` and compare with the full
# forward pass.

# %%
@nnx.jit
def cached_logits(model, tokens):
    def feed(cache, inputs):
        token, position = inputs
        logits, cache = model.decode_step(token[None], position, cache)
        return cache, logits[0]

    return jax.lax.scan(feed, model.init_cache(1), (tokens, jnp.arange(tokens.shape[0])))[1]


check_tokens = jnp.asarray(valid_data[: config.context])
full = eval_model(check_tokens[None])[0]
incremental = cached_logits(eval_model, check_tokens)
np.testing.assert_allclose(incremental, full, atol=2e-3, rtol=2e-3)
print("max difference between cached and full logits:", float(jnp.max(jnp.abs(incremental - full))))

# %% [markdown]
# ### Text and timing

# %%
def generate(function, prompt, length, seed=0, **kwargs):
    prompt_ids = jnp.asarray(tokenizer.encode(prompt).ids, dtype=jnp.int32)
    assert len(prompt_ids) + length <= config.context, "prompt + length must fit in the context"
    tokens = function(eval_model, jax.random.key(seed), prompt_ids, length, **kwargs)
    return prompt + tokenizer.decode(np.asarray(tokens).tolist())


PROMPT = "ROMEO:\n"
LENGTH = 16 if SMOKE else 200
print(generate(generate_cached, PROMPT, LENGTH))

# %%
def time_generation(function):
    jax.block_until_ready(function(eval_model, jax.random.key(0), prompt_ids, LENGTH))   # compile
    start = time.perf_counter()
    jax.block_until_ready(function(eval_model, jax.random.key(1), prompt_ids, LENGTH))
    return time.perf_counter() - start


prompt_ids = jnp.asarray(tokenizer.encode(PROMPT).ids, dtype=jnp.int32)
naive_seconds, cached_seconds = time_generation(generate_naive), time_generation(generate_cached)
print(f"naive:  {LENGTH / naive_seconds:8.0f} tokens/s")
print(f"cached: {LENGTH / cached_seconds:8.0f} tokens/s  ({naive_seconds / cached_seconds:.1f}x faster)")

# Same key, same sampling rule: both methods must produce the same text.
same = np.array_equal(
    generate_naive(eval_model, jax.random.key(0), prompt_ids, LENGTH),
    generate_cached(eval_model, jax.random.key(0), prompt_ids, LENGTH),
)
print("naive and cached generation agree token for token:", same)

# %%
figure, axis = plt.subplots(figsize=(4.5, 3.2))
bars = axis.bar(["naive", "KV cache"], [LENGTH / naive_seconds, LENGTH / cached_seconds])
axis.bar_label(bars, fmt="%.0f")
axis.set_yscale("log")
axis.set(ylabel="tokens per second (log scale)", title=f"Generating {LENGTH} tokens")
axis.margins(y=0.2)
plt.tight_layout()
plt.show()

# %% [markdown]
# The bars are the two timings printed above. The naive loop pays for a full
# forward pass over `context` positions at every step, so its disadvantage
# grows with the context length and the model size; compare the ratio of the
# smoke configuration with the full one if you run both.

# %% [markdown]
# The two paths compute the same logits up to floating-point rounding, so a
# sampled token can occasionally differ when two candidates are almost tied;
# after one difference the texts diverge. Exact agreement is common but not
# guaranteed.

# %% [markdown]
# ## Looking at attention
#
# To see what a head attends to, recompute its weights for a short text.

# %%
def attention_weights(model, tokens, layer=0):
    """Attention weights of one layer: (heads, time, time)."""
    x = model.token_embed(tokens) + model.position_embed(jnp.arange(tokens.shape[1]))
    for block in model.blocks[:layer]:
        x = block(x)
    block = model.blocks[layer]
    attention, normalized = block.attention, block.norm1(x)
    batch, time, _ = normalized.shape
    qkv = attention.qkv(normalized).reshape(batch, time, 3, attention.heads, attention.head_width)
    q, k = qkv[:, :, 0].transpose(0, 2, 1, 3), qkv[:, :, 1].transpose(0, 2, 1, 3)
    scores = q @ k.swapaxes(-1, -2) / jnp.sqrt(attention.head_width)
    scores = jnp.where(jnp.tril(jnp.ones((time, time), bool)), scores, -jnp.inf)
    return jax.nn.softmax(scores, axis=-1)[0]


probe = tokenizer.encode("First Citizen:\nBefore we proceed any further, hear me speak.")
probe_ids = probe.ids[: min(len(probe.ids), config.context, 24)]
probe_tokens = probe.tokens[: len(probe_ids)]
weights = attention_weights(eval_model, jnp.asarray(probe_ids)[None])
np.testing.assert_allclose(weights.sum(axis=-1), 1.0, atol=1e-5)          # each row is a distribution
assert float(jnp.triu(weights, k=1).max()) == 0.0                          # nothing attends to the future
print("attention weights:", weights.shape)

heads_shown = min(3, weights.shape[0])               # the smoke model has only 2 heads
figure, axes = plt.subplots(1, heads_shown, figsize=(5 * heads_shown, 5), squeeze=False)
for head, axis in enumerate(axes[0]):
    axis.imshow(weights[head], cmap="viridis")
    axis.set_title(f"layer 0, head {head}")
    axis.set_xlabel("attended position (key)")
    axis.set_xticks(range(len(probe_tokens)), probe_tokens, rotation=90, fontsize=7)
    axis.set_yticks(range(len(probe_tokens)), probe_tokens, fontsize=7)
axes[0, 0].set_ylabel("position doing the lookup (query)")
plt.tight_layout()
plt.show()

# %% [markdown]
# Each row shows where one position looks. Everything above the diagonal is
# zero: that is the causal mask.

# %% [markdown]
# ## Common pitfalls
#
# - **A mask that leaks.** If the validation loss drops toward zero
#   suspiciously fast, the model is seeing the future. Run the causality test.
# - **Sequences longer than `context`.** The position embedding has only
#   `context` rows. An out-of-range position does not raise: `nnx.Embed`
#   returns NaN for it, and the NaN spreads through the whole sequence.
# - **Weight decay on everything.** Decaying LayerNorm scales and biases hurts.
#   Use a mask.
# - **No warmup.** Transformers with Adam often diverge in the first steps
#   without it.
# - **Dropout during generation.** Use the `deterministic=True` view.
# - **Generating past the cache.** `prompt + length` must fit in `context`;
#   real systems slide the window or stop.
# - **Comparing losses across tokenizers.** Loss is per token, and a token
#   here is 2 to 3 characters, so the numbers are not comparable with the
#   character-level LSTM.

# %% [markdown]
# ## Exercises
#
# 1. Replace `CausalSelfAttention` with `nnx.MultiHeadAttention` (pass a
#    causal `mask`) and confirm the loss curve is similar.
# 2. Replace the learned position embeddings with fixed sinusoidal ones.
# 3. Add `bfloat16` mixed precision: cast activations inside the model while
#    keeping parameters in `float32`, and measure the speed change on a GPU.
# 4. Implement rotary position embeddings (RoPE) in `CausalSelfAttention`,
#    including the `decode` path.
# 5. Train on a larger corpus, such as TinyStories, and watch the gap between
#    training and validation loss close.
# 6. Batch the cached generation with `jax.vmap` over keys to sample several
#    continuations of the same prompt at once.

# %% [markdown]
# ## References
#
# - [Attention Is All You Need](https://arxiv.org/abs/1706.03762): Vaswani et al., the transformer paper.
# - [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf): Radford et al., the GPT-2 paper; the pre-norm decoder-only layout used here.
# - [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909): Sennrich et al., byte-pair encoding for text.
# - [Layer Normalization](https://arxiv.org/abs/1607.06450): Ba et al.
# - [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101): Loshchilov and Hutter, the AdamW paper.
# - [Flax API: Attention](https://flax.readthedocs.io/en/latest/api_reference/flax.nnx/nn/attention.html): `nnx.MultiHeadAttention`, the built-in layer for exercise 1.
# - [Optax: Optimizer Schedules](https://optax.readthedocs.io/en/latest/api/optimizer_schedules.html): `warmup_cosine_decay_schedule`.
# - [Hugging Face Tokenizers](https://huggingface.co/docs/tokenizers/index): the library used to train the BPE vocabulary.
# - [nanoGPT](https://github.com/karpathy/nanoGPT): Karpathy's compact PyTorch GPT, a useful side-by-side read.

# %% [markdown]
# **Next:** [11 · ViT transfer learning](../11_vit_transfer_learning/11_vit_transfer_learning.ipynb)
