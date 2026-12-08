# %% [markdown]
# # 09 · A character-level LSTM text generator
#
# **Goal.** Train a recurrent language model that writes Shakespeare-like text
# one character at a time. Along the way: write an LSTM cell by hand and unroll
# it with `jax.lax.scan`, then use Flax's `nnx.LSTMCell` and `nnx.RNN`, and
# sample text with temperature and top-k.
#
# **Prerequisites.** Notebooks 03 (`scan`), 07 and 08.
#
# **Runtime.** T4 GPU, about 3 minutes. On CPU the full run takes considerably
# longer.

# %%
import importlib.metadata as metadata
import os
import subprocess
import sys

from packaging.version import Version

if Version(metadata.version("flax")) < Version("0.12.5"):
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-U", "flax>=0.12.5", "optax"])
    print("Flax was upgraded. Restart the runtime (Runtime > Restart session) and run this cell again.")

# %%
import time
import urllib.request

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
# ## The task
#
# A character-level language model reads a sequence of characters and predicts
# the next one at every position. Given `"To be or not to b"`, the target is
# the same string shifted by one: `"o be or not to be"`.
#
# After training, you generate text by sampling a character from the predicted
# distribution, feeding it back in, and repeating.

# %% [markdown]
# ## Data: Tiny Shakespeare

# %%
URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
text = urllib.request.urlopen(URL, timeout=60).read().decode("utf-8")
print(f"{len(text):,} characters")
print(text[:200])

# %%
vocabulary = sorted(set(text))
char_to_id = {char: index for index, char in enumerate(vocabulary)}
VOCAB_SIZE = len(vocabulary)


def encode(string):
    return np.array([char_to_id[char] for char in string], dtype=np.int32)


def decode(ids):
    return "".join(vocabulary[int(index)] for index in ids)


data = encode(text)
split = int(len(data) * 0.9)
train_data, valid_data = data[:split], data[split:]
print("vocabulary size:", VOCAB_SIZE, "| train:", len(train_data), "| validation:", len(valid_data))
assert decode(encode("To be")) == "To be"

# %% [markdown]
# Each training example is a random window of `SEQ_LEN + 1` characters: the
# first `SEQ_LEN` are the input and the last `SEQ_LEN` are the target.

# %%
SEQ_LEN = 32 if SMOKE else 128
BATCH_SIZE = 16 if SMOKE else 64


def sample_batch(source, rng):
    starts = rng.integers(0, len(source) - SEQ_LEN - 1, size=BATCH_SIZE)
    windows = np.stack([source[start : start + SEQ_LEN + 1] for start in starts])
    return windows[:, :-1], windows[:, 1:]


inputs, targets = sample_batch(train_data, np.random.default_rng(0))
print(inputs.shape, targets.shape)
print(repr(decode(inputs[0][:40])))
print(repr(decode(targets[0][:40])))

# %% [markdown]
# ## Part 1 · An LSTM by hand
#
# An LSTM cell keeps two vectors per example: the **cell state** `c`, a
# long-term memory, and the **hidden state** `h`, the output. At each step it
# computes four gates from the input and the previous hidden state:
#
# $$
# \begin{aligned}
# i &= \sigma(W_i [x, h]) && \text{input gate: how much new information to write} \\
# f &= \sigma(W_f [x, h]) && \text{forget gate: how much old memory to keep} \\
# g &= \tanh(W_g [x, h]) && \text{candidate values} \\
# o &= \sigma(W_o [x, h]) && \text{output gate: how much memory to expose} \\
# c' &= f \odot c + i \odot g \\
# h' &= o \odot \tanh(c')
# \end{aligned}
# $$
#
# The additive update of `c` is what lets gradients survive across many steps.
#
# The cell is a function `(carry, x) -> (new_carry, output)`. That is exactly
# the signature `jax.lax.scan` wants.

# %%
class MyLSTMCell(nnx.Module):
    def __init__(self, in_features, hidden_features, *, rngs: nnx.Rngs):
        init = nnx.initializers.lecun_normal()
        self.hidden_features = hidden_features
        self.w_x = nnx.Param(init(rngs.params(), (in_features, 4 * hidden_features)))
        self.w_h = nnx.Param(init(rngs.params(), (hidden_features, 4 * hidden_features)))
        self.b = nnx.Param(jnp.zeros(4 * hidden_features))

    def __call__(self, carry, x):
        c, h = carry
        gates = x @ self.w_x[...] + h @ self.w_h[...] + self.b[...]
        i, f, g, o = jnp.split(gates, 4, axis=-1)
        c = jax.nn.sigmoid(f + 1.0) * c + jax.nn.sigmoid(i) * jnp.tanh(g)   # +1: start by remembering
        h = jax.nn.sigmoid(o) * jnp.tanh(c)
        return (c, h), h


def unroll(cell, xs, carry=None):
    """Run a cell over a batch of sequences. xs: (batch, time, features)."""
    if carry is None:
        zeros = jnp.zeros((xs.shape[0], cell.hidden_features))
        carry = (zeros, zeros)
    carry, ys = jax.lax.scan(cell, carry, jnp.swapaxes(xs, 0, 1))   # scan runs over the time axis
    return carry, jnp.swapaxes(ys, 0, 1)



cell = MyLSTMCell(8, 16, rngs=nnx.Rngs(0))
(final_c, final_h), outputs = unroll(cell, jnp.ones((4, 10, 8)))
print("outputs:", outputs.shape, "| final cell state:", final_c.shape, "| final hidden:", final_h.shape)
np.testing.assert_allclose(outputs[:, -1], final_h)

# %% [markdown]
# `scan` iterates over the leading axis, so the batch-first input is swapped
# to time-first on the way in and back on the way out. The cell itself never
# sees the time dimension.
#
# A complete model around it: embed characters, unroll, project to logits.

# %%
class MyCharLSTM(nnx.Module):
    def __init__(self, vocab_size, embed_features, hidden_features, *, rngs: nnx.Rngs):
        self.embed = nnx.Embed(vocab_size, embed_features, rngs=rngs)
        self.cell = MyLSTMCell(embed_features, hidden_features, rngs=rngs)
        self.head = nnx.Linear(hidden_features, vocab_size, rngs=rngs)

    def __call__(self, tokens, carry=None):
        carry, hidden = unroll(self.cell, self.embed(tokens), carry)
        return self.head(hidden), carry


def loss_fn(model, tokens, targets):
    logits, _ = model(tokens)
    return optax.softmax_cross_entropy_with_integer_labels(logits, targets).mean()


@nnx.jit
def train_step(model, optimizer, tokens, targets):
    loss, grads = nnx.value_and_grad(loss_fn)(model, tokens, targets)
    optimizer.update(model, grads)
    return loss


my_model = MyCharLSTM(VOCAB_SIZE, 32, 64 if SMOKE else 128, rngs=nnx.Rngs(0))
my_optimizer = nnx.Optimizer(
    my_model, optax.chain(optax.clip_by_global_norm(1.0), optax.adam(3e-3)), wrt=nnx.Param
)

rng = np.random.default_rng(0)
first_loss = None
my_losses = []
for step in range(30 if SMOKE else 300):
    loss = train_step(my_model, my_optimizer, *sample_batch(train_data, rng))
    first_loss = loss if first_loss is None else first_loss
    my_losses.append(loss)
print(f"hand-written LSTM: loss {float(first_loss):.3f} -> {float(loss):.3f}")
print(f"uniform-guess baseline: {np.log(VOCAB_SIZE):.3f}")
assert loss < first_loss

# %% [markdown]
# The loss starts near `log(vocabulary size)`, which is what a model that
# guesses uniformly would score, and falls from there. The hand-written cell
# learns.
#
# Gradient clipping is standard for recurrent networks: backpropagation
# through many time steps occasionally produces very large gradients.
#
# The same numbers as a curve, with the uniform-guess baseline as a dashed
# line. Check where the curve starts relative to the line, and how noisy the
# loss of single batches is.

# %%
figure, axis = plt.subplots(figsize=(6, 3.2))
axis.plot(np.arange(1, len(my_losses) + 1), np.asarray(my_losses), label="training batch")
axis.axhline(np.log(VOCAB_SIZE), color="gray", linestyle="--", label="uniform guess")
axis.set(xlabel="training step", ylabel="cross-entropy loss (nats per character)", title="Hand-written LSTM")
axis.legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Part 2 · The Flax version
#
# Flax provides the cell (`nnx.LSTMCell`, also `nnx.GRUCell` and others) and
# the unrolling wrapper (`nnx.RNN`), which does the `scan` for you.
#
# | PyTorch | Flax NNX |
# |---|---|
# | `nn.LSTM(input, hidden, num_layers=2, batch_first=True)` | one `nnx.RNN(nnx.LSTMCell(...))` per layer |
# | returns `output, (h_n, c_n)` | with `return_carry=True`, returns `(c, h), output` |
# | `batch_first=False` by default | batch-first by default (`time_major=False`) |
#
# Stacking layers is explicit: the output sequence of one `nnx.RNN` is the
# input of the next.

# %%
class CharLSTM(nnx.Module):
    def __init__(self, vocab_size, embed_features, hidden_features, layers, *, dropout_rate=0.1, rngs: nnx.Rngs):
        self.embed = nnx.Embed(vocab_size, embed_features, rngs=rngs)
        sizes = [embed_features] + [hidden_features] * layers
        self.rnns = nnx.List(
            [nnx.RNN(nnx.LSTMCell(m, n, rngs=rngs), return_carry=True) for m, n in zip(sizes[:-1], sizes[1:])]
        )
        self.dropout = nnx.Dropout(dropout_rate)
        self.head = nnx.Linear(hidden_features, vocab_size, rngs=rngs)

    def __call__(self, tokens, carries=None, rngs=None):
        """tokens: (batch, time). Returns logits (batch, time, vocab) and one carry per layer."""
        x = self.embed(tokens)
        new_carries = []
        for index, rnn in enumerate(self.rnns):
            carry, x = rnn(x, initial_carry=None if carries is None else carries[index])
            x = self.dropout(x, rngs=rngs)
            new_carries.append(carry)
        return self.head(x), tuple(new_carries)

    def step(self, token, carries):
        """Advance one character. token: (batch,). Calls the cells directly, without a scan."""
        x = self.embed(token)
        new_carries = []
        for rnn, carry in zip(self.rnns, carries):
            carry, x = rnn.cell(carry, x)
            new_carries.append(carry)
        return self.head(x), tuple(new_carries)


HIDDEN = 64 if SMOKE else 256
model = CharLSTM(VOCAB_SIZE, 64, HIDDEN, layers=2, rngs=nnx.Rngs(0))
parameter_count = sum(leaf.size for leaf in jax.tree.leaves(nnx.state(model, nnx.Param)))
print(f"parameters: {parameter_count:,}")

logits, carries = model(jnp.asarray(inputs), rngs=nnx.Rngs(1))
print("logits:", logits.shape, "| layers:", len(carries), "| carry shapes:", [c.shape for c in carries[0]])

# %% [markdown]
# The model returns its carries so that generation can continue from where a
# previous call stopped. `step` is the single-character version used for
# generation; it skips dropout, which is off at inference anyway.

# %% [markdown]
# ## Training

# %%
STEPS = 60 if SMOKE else 3000
schedule = optax.warmup_cosine_decay_schedule(0.0, 3e-3, max(1, STEPS // 20), STEPS, end_value=1e-4)
optimizer = nnx.Optimizer(
    model, optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(schedule, weight_decay=1e-4)), wrt=nnx.Param
)

train_model = nnx.view(model, deterministic=False)
eval_model = nnx.view(model, deterministic=True)


def dropout_loss_fn(model, tokens, targets, rngs):
    logits, _ = model(tokens, None, rngs)
    return optax.softmax_cross_entropy_with_integer_labels(logits, targets).mean()


@nnx.jit
def lstm_train_step(model, optimizer, rngs, tokens, targets):
    loss, grads = nnx.value_and_grad(dropout_loss_fn)(model, tokens, targets, rngs)
    optimizer.update(model, grads)
    return loss


@nnx.jit
def eval_loss(model, tokens, targets):
    return loss_fn(model, tokens, targets)


def validation_loss(model, batches=5 if SMOKE else 20):
    rng = np.random.default_rng(123)       # same validation batches every time
    return float(np.mean([eval_loss(model, *sample_batch(valid_data, rng)) for _ in range(batches)]))


rngs = nnx.Rngs(1)
rng = np.random.default_rng(0)
start = time.perf_counter()
initial_validation = validation_loss(eval_model)
train_losses = []                                   # one value per step
validation_curve = [(0, initial_validation)]        # (step, loss)

for step in range(1, STEPS + 1):
    loss = lstm_train_step(train_model, optimizer, rngs, *sample_batch(train_data, rng))
    train_losses.append(loss)
    if step % (STEPS // 6) == 0:
        valid = validation_loss(eval_model)
        validation_curve.append((step, valid))
        print(
            f"step {step:5d}  train loss {float(loss):.3f}  validation loss {valid:.3f}  "
            f"perplexity {np.exp(valid):.2f}  ({time.perf_counter() - start:.0f} s)"
        )

final_validation = validation_loss(eval_model)
assert final_validation < initial_validation
if not SMOKE:
    assert final_validation < 1.7

# %% [markdown]
# **Perplexity** is `exp(loss)`: the effective number of characters the model
# is choosing between at each step. It starts at the vocabulary size (65); the
# assert above asks for a loss below 1.7, which is a perplexity below 5.5.
#
# Each batch is processed independently from a zero carry. This is truncated
# backpropagation through time with window `SEQ_LEN`: the model never learns
# dependencies longer than that.
#
# The plot below shows the loss of every training batch and the validation
# loss at each checkpoint. The right-hand axis gives the same quantity in
# **bits per character** (`loss / ln 2`), the unit used in the compression and
# language-modelling literature.

# %%
validation_steps, validation_values = zip(*validation_curve)

figure, axis = plt.subplots(figsize=(7, 3.8))
axis.plot(np.arange(1, STEPS + 1), np.asarray(train_losses), linewidth=0.8, alpha=0.7, label="training batch")
axis.plot(validation_steps, validation_values, marker="o", label="validation")
axis.axhline(np.log(VOCAB_SIZE), color="gray", linestyle="--", label="uniform guess")
axis.set(xlabel="training step", ylabel="cross-entropy loss (nats per character)", title="Two-layer nnx.LSTMCell model")
bits_axis = axis.secondary_yaxis("right", functions=(lambda nats: nats / np.log(2), lambda bits: bits * np.log(2)))
bits_axis.set_ylabel("bits per character")
axis.legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# Things to check: both curves start at the dashed line; most of the drop
# happens early; and the distance between the training and validation curves
# at the end shows how much the model has started to memorise the training
# text. The training points are noisier because each is a single batch with
# dropout on.

# %% [markdown]
# ## Generating text
#
# Generation is a loop:
#
# 1. feed the prompt through the model to build up the carries;
# 2. take the logits for the last position;
# 3. sample a character;
# 4. feed that single character back in, with the carries, and repeat.
#
# Two knobs control the sampling.
#
# - **Temperature** divides the logits before the softmax. Below 1 the
#   distribution sharpens (safer, more repetitive); above 1 it flattens (more
#   varied, more mistakes). As it approaches 0 it becomes greedy decoding.
# - **Top-k** keeps only the `k` most likely characters and discards the rest,
#   which prevents rare bad choices.

# %%
def sample_token(key, logits, temperature, top_k):
    """logits: (vocab,). Returns one sampled token id."""
    logits = logits / temperature
    kth_largest = jnp.sort(logits)[-top_k]
    logits = jnp.where(logits < kth_largest, -jnp.inf, logits)
    return jax.random.categorical(key, logits)


@nnx.jit(static_argnums=3)             # `length` sets the scan length: static
def generate_tokens(model, key, prompt, length, temperature=0.8, top_k=20):
    """prompt: (prompt_len,) int array. Returns `length` generated token ids."""
    logits, carries = model(prompt[None, :])              # warm up on the prompt

    def step(loop_state, step_key):
        carries, last_logits = loop_state
        token = sample_token(step_key, last_logits, temperature, top_k)
        logits, carries = model.step(token[None], carries)
        return (carries, logits[0]), token

    _, tokens = jax.lax.scan(step, (carries, logits[0, -1]), jax.random.split(key, length))
    return tokens


def generate(model, prompt, length=300, temperature=0.8, top_k=20, seed=0):
    tokens = generate_tokens(
        model, jax.random.key(seed), jnp.asarray(encode(prompt)), length, temperature, top_k
    )
    return prompt + decode(np.asarray(tokens))


# %% [markdown]
# The whole generation loop is one `scan` inside one compiled function: the
# random keys are the scanned input, and the carries and last logits are the
# carried state.
#
# **Why `model.step` and not `model(...)` inside the loop.** `nnx.RNN` runs
# its own scan internally. Calling it from inside the body of a
# `jax.lax.scan` nests an NNX transformation inside a plain JAX one, and Flax
# rejects that with `Cannot extract graph node from different trace level`.
# Advancing by one character needs no scan at all, so `step` calls the cells
# directly, which is also cheaper.

# %%
sample_length = 80 if SMOKE else 400
print(generate(eval_model, "ROMEO:\n", length=sample_length))

# %% [markdown]
# ### The effect of temperature

# %%
for temperature in (0.3, 0.8, 1.5):
    print(f"--- temperature {temperature} ---")
    print(generate(eval_model, "First Citizen:\n", length=60 if SMOKE else 200, temperature=temperature, top_k=VOCAB_SIZE))
    print()

# %% [markdown]
# At low temperature the text is conservative and tends to loop. At high
# temperature it invents words. Around 0.8 is usually the readable middle.
#
# The reason is visible in the distribution itself. Take the logits for the
# character that follows one prompt and apply the three temperatures.

# %%
@nnx.jit
def next_char_logits(model, prompt):
    logits, _ = model(prompt[None, :])
    return logits[0, -1]


temperature_prompt = "First Citizen:\nWe are accounted poor citizens, the p"
prompt_logits = next_char_logits(eval_model, jnp.asarray(encode(temperature_prompt)))
most_likely = np.argsort(np.asarray(prompt_logits))[::-1][:10]             # the 10 most likely characters
bar_width = 0.27

figure, axis = plt.subplots(figsize=(7, 3.4))
for offset, temperature in enumerate((0.3, 0.8, 1.5)):
    probabilities = np.asarray(jax.nn.softmax(prompt_logits / temperature))
    axis.bar(np.arange(10) + (offset - 1) * bar_width, probabilities[most_likely], bar_width, label=f"temperature {temperature}")
    print(f"temperature {temperature}: probability of the most likely character {probabilities[most_likely[0]]:.3f}, "
          f"of the 10 shown {probabilities[most_likely].sum():.3f}")
axis.set_xticks(np.arange(10), [repr(vocabulary[index]) for index in most_likely])
axis.set(xlabel="next character", ylabel="probability", title="Next-character distribution after '...the p'")
axis.legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# The ranking of the characters is the same at every temperature; only the
# shape changes. A low temperature moves probability onto the top character,
# a high one spreads it over the tail, including characters outside the ten
# shown, which is where the invented words come from.
#
# ### Is it really using its memory?
#
# A quick check: the carry after reading a prompt must change what comes next.
# Feed the same final character with two different histories and compare the
# predicted distributions.

# %%
@nnx.jit
def next_char_probabilities(model, prompt):
    logits, _ = model(prompt[None, :])
    return jax.nn.softmax(logits[0, -1])


def top_predictions(prompt, k=5):
    probabilities = np.asarray(next_char_probabilities(eval_model, jnp.asarray(encode(prompt))))
    best = np.argsort(probabilities)[::-1][:k]
    return [(vocabulary[index], round(float(probabilities[index]), 3)) for index in best]


print("after 'KING RICHARD III:\\nMy lor' ->", top_predictions("KING RICHARD III:\nMy lor"))
print("after 'the weather and the mor'  ->", top_predictions("the weather and the mor"))

# %% [markdown]
# Both prompts end in `or`, yet the model predicts different continuations,
# because the hidden state carries the context.

# %% [markdown]
# ## Common pitfalls
#
# - **Time and batch axes swapped.** `jax.lax.scan` iterates over the leading
#   axis; `nnx.RNN` is batch-first by default.
# - **Changing sequence lengths.** Each new length recompiles. Train on fixed
#   windows, or pad and pass `seq_lengths` to `nnx.RNN`.
# - **No gradient clipping.** Recurrent models diverge without it sooner or
#   later.
# - **Sampling with dropout on.** Generate with the `deterministic=True` view.
# - **Reusing one key for every sampled character.** The text repeats itself.
#   Split the key once per step, as the `scan` above does.
# - **Carry structure.** `nnx.LSTMCell` uses `(c, h)`. PyTorch returns
#   `(h, c)`.
# - **Expecting long-range coherence.** With truncated backpropagation the
#   model only learns dependencies within `SEQ_LEN` characters. The transformer
#   in the next notebook handles context differently.

# %% [markdown]
# ## Exercises
#
# 1. Replace `nnx.LSTMCell` with `nnx.GRUCell`. Its carry is a single array
#    rather than a pair. Compare validation loss and speed.
# 2. Add **nucleus (top-p) sampling**: keep the smallest set of characters
#    whose cumulative probability exceeds `p`.
# 3. Make training **stateful**: instead of random windows, walk through the
#    text in order and pass the final carries of one batch as the initial
#    carries of the next, wrapped in `jax.lax.stop_gradient`.
# 4. Tie the embedding and output weights (set `embed_features` equal to
#    `hidden_features` and reuse the embedding matrix in the head).
# 5. Train on a text of your own, for example Spanish-language prose from
#    Project Gutenberg.

# %% [markdown]
# ### Solution sketch for exercise 2

# %%
def sample_top_p(key, logits, temperature=0.8, top_p=0.9):
    logits = logits / temperature
    order = jnp.argsort(logits)[::-1]
    sorted_probabilities = jax.nn.softmax(logits[order])
    cumulative = jnp.cumsum(sorted_probabilities)
    keep_sorted = cumulative - sorted_probabilities < top_p      # always keeps the top token
    keep = jnp.zeros_like(keep_sorted).at[order].set(keep_sorted)
    return jax.random.categorical(key, jnp.where(keep, logits, -jnp.inf))


test_logits = jnp.log(jnp.array([0.6, 0.25, 0.1, 0.04, 0.01]))
samples = jax.vmap(lambda k: sample_top_p(k, test_logits, temperature=1.0, top_p=0.8))(
    jax.random.split(jax.random.key(0), 500)
)
print("tokens ever sampled with top_p=0.8:", sorted(set(np.asarray(samples).tolist())))
assert set(np.asarray(samples).tolist()) <= {0, 1}

# %% [markdown]
# ## References
#
# - [Flax API: Recurrent](https://flax.readthedocs.io/en/latest/api_reference/flax.nnx/nn/recurrent.html): `nnx.LSTMCell`, `nnx.GRUCell` and `nnx.RNN`.
# - [`jax.lax.scan`](https://docs.jax.dev/en/latest/_autosummary/jax.lax.scan.html): the loop primitive behind both the hand-written unroll and the generator.
# - [`jax.random.categorical`](https://docs.jax.dev/en/latest/_autosummary/jax.random.categorical.html): sampling from logits.
# - [The Unreasonable Effectiveness of Recurrent Neural Networks](https://karpathy.github.io/2015/05/21/rnn-effectiveness/): Karpathy's post on character-level models, with the [char-rnn code and the Tiny Shakespeare file](https://github.com/karpathy/char-rnn) used here.
# - [Understanding LSTM Networks](https://colah.github.io/posts/2015-08-Understanding-LSTMs/): Olah's illustrated walk through the gates.
# - [On the difficulty of training Recurrent Neural Networks](https://arxiv.org/abs/1211.5063): Pascanu et al., the case for gradient clipping.
# - [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101): Loshchilov and Hutter, the AdamW paper.

# %% [markdown]
# **Next:** [10 · A GPT-style transformer from scratch](../10_transformer_minigpt/10_transformer_minigpt.ipynb)
