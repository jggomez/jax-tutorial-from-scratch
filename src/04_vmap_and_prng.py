# %% [markdown]
# # 04 · `vmap` and random numbers
#
# **Goal.** Write code for one example and let `vmap` batch it, and handle
# randomness the JAX way with explicit keys.
#
# **Prerequisites.** Notebooks 01 to 03.
#
# **Runtime.** CPU.

# %%
import os
import time

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

SMOKE = os.environ.get("SMOKE") == "1"
print("jax", jax.__version__)

# %% [markdown]
# ## Part 1 · `vmap`
#
# In PyTorch and Keras you write every function for a batch and keep track of
# the batch dimension yourself. In JAX you can write the function for a
# **single example** and call `jax.vmap` to get the batched version. The
# batching is pushed down into the primitive operations, so it runs as fast as
# hand-written batched code. It is not a Python loop.

# %%
def predict(w, x):
    """One example: x has shape (features,), result is a scalar."""
    return jnp.tanh(x @ w)


w = jnp.array([0.5, -1.0, 2.0])
single = jnp.array([1.0, 2.0, 3.0])
batch = jnp.stack([single, single * 2, single * 3, single * 4])

print("single:", predict(w, single))
print("batched:", jax.vmap(predict, in_axes=(None, 0))(w, batch))

# %% [markdown]
# ### `in_axes` and `out_axes`
#
# `in_axes` says, for each argument, which axis is the batch axis. `None`
# means "not batched, share it across the batch".
#
# | `in_axes` | Meaning |
# |---|---|
# | `0` (default) | every argument is batched along axis 0 |
# | `(None, 0)` | first argument shared, second batched along axis 0 |
# | `(0, None)` | first batched, second shared |
# | `(None, 1)` | second argument batched along axis 1 |
#
# Arguments can be pytrees; the spec then applies to every leaf.

# %%
def affine(params, x):
    return x @ params["w"] + params["b"]


params = {"w": jnp.ones((3, 2)), "b": jnp.zeros(2)}
print(jax.vmap(affine, in_axes=(None, 0))(params, batch).shape)

# Batch over the *parameters* instead: an ensemble of 5 models on one input.
ensemble = {"w": jnp.ones((5, 3, 2)), "b": jnp.zeros((5, 2))}
print(jax.vmap(affine, in_axes=(0, None))(ensemble, single).shape)

# %% [markdown]
# The second call is something that is awkward in most frameworks: evaluating
# an ensemble of models with one call, with no change to the model code.
#
# ### Nesting `vmap`
#
# Each `vmap` adds one batch dimension. Two of them give all pairs.

# %%
def squared_distance(a, b):
    return jnp.sum((a - b) ** 2)


points = jax.random.normal(jax.random.key(0), (6, 2))
pairwise = jax.vmap(jax.vmap(squared_distance, in_axes=(None, 0)), in_axes=(0, None))
distances = pairwise(points, points)
print(distances.shape)
np.testing.assert_allclose(jnp.diag(distances), 0.0, atol=1e-6)

# %% [markdown]
# ### Per-example gradients
#
# This is the classic demonstration of composing transformations.
# `jax.grad(loss)` gives the gradient for one example; `vmap` over it gives
# one gradient **per example** in a single pass. Differential privacy,
# influence functions and gradient-variance diagnostics all need this, and in
# PyTorch it requires `torch.func` or a dedicated library.

# %%
def example_loss(w, x, y):
    return (predict(w, x) - y) ** 2


targets = jnp.array([0.0, 1.0, 0.0, 1.0])

per_example_grads = jax.jit(jax.vmap(jax.grad(example_loss), in_axes=(None, 0, 0)))
grads = per_example_grads(w, batch, targets)
print("per-example gradient shape:", grads.shape)
print("per-example gradient norms:", jnp.linalg.norm(grads, axis=1))

# The mean of per-example gradients equals the gradient of the mean loss.
mean_loss = lambda w: jnp.mean(jax.vmap(example_loss, in_axes=(None, 0, 0))(w, batch, targets))
np.testing.assert_allclose(grads.mean(axis=0), jax.grad(mean_loss)(w), rtol=1e-5)

# %% [markdown]
# ### `vmap` versus a Python loop

# %%
def loop_predict(w, xs):
    return jnp.stack([predict(w, x) for x in xs])


large = jax.random.normal(jax.random.key(1), (200 if SMOKE else 2000, 3))
vmapped = jax.jit(jax.vmap(predict, in_axes=(None, 0)))
jax.block_until_ready(vmapped(w, large))

start = time.perf_counter()
jax.block_until_ready(loop_predict(w, large))
loop_ms = (time.perf_counter() - start) * 1e3

start = time.perf_counter()
jax.block_until_ready(vmapped(w, large))
vmap_ms = (time.perf_counter() - start) * 1e3
print(f"python loop: {loop_ms:8.2f} ms\nvmap + jit:  {vmap_ms:8.3f} ms")

# %% [markdown]
# The vertical axis is logarithmic: each grid line is a factor of ten. The
# loop pays Python and dispatch overhead once per example, the `vmap` version
# once per batch, so the gap grows with the batch size.

# %%
plt.figure(figsize=(6, 3.5))
plt.bar(["Python loop", "vmap + jit"], [loop_ms, vmap_ms])
plt.yscale("log")
plt.grid(axis="y", which="major", alpha=0.4)
plt.ylabel("wall time (ms)")
plt.title(f"predict on a batch of {large.shape[0]} examples")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Part 2 · Random numbers
#
# NumPy and PyTorch keep a hidden global generator. Every call to
# `np.random.normal()` reads it and advances it. That is a side effect, so it
# cannot work with `jit`, and under `vmap` or on several devices the order in
# which the state is consumed would be undefined.
#
# JAX makes the state explicit. A random function takes a **key** and returns
# values that depend only on that key and the requested shape.

# %%
key = jax.random.key(42)
print(key)
print(jax.random.normal(key, (3,)))
print(jax.random.normal(key, (3,)), "<- same key, same numbers")

# %% [markdown]
# The same key always produces the same output. That is the feature that makes
# results reproducible under `jit`, `vmap` and across devices, and it is also
# the most common bug: **reuse a key and you get correlated "random"
# numbers.**
#
# ### The rule: never use a key twice
#
# To get fresh randomness, **split** the key into new, statistically
# independent keys. A key is consumed once: either passed to a sampler or
# split.

# %%
key = jax.random.key(42)
key, subkey = jax.random.split(key)        # keep `key` for later, use `subkey` now
first = jax.random.normal(subkey, (3,))

key, subkey = jax.random.split(key)
second = jax.random.normal(subkey, (3,))
print(first, second)

# Split into many at once.
key, *layer_keys = jax.random.split(key, 4)
print(len(layer_keys), "independent keys")

# %% [markdown]
# What reuse looks like. Draw two samples of 500 numbers and plot one against
# the other. With the **same key** (left) the two samples are the same
# numbers, so every point falls on the diagonal. With **split keys** (right)
# the points form a round cloud with no visible relationship.

# %%
trap_key = jax.random.key(0)
reused_a = jax.random.normal(trap_key, (500,))
reused_b = jax.random.normal(trap_key, (500,))          # the bug: same key again
key_a, key_b = jax.random.split(trap_key)
split_a = jax.random.normal(key_a, (500,))
split_b = jax.random.normal(key_b, (500,))
print("same key, identical samples:", bool(jnp.all(reused_a == reused_b)))
print(f"split keys, correlation: {jnp.corrcoef(split_a, split_b)[0, 1]:.3f}")

figure, (left, right) = plt.subplots(1, 2, figsize=(8, 3.8), sharex=True, sharey=True)
left.scatter(reused_a, reused_b, s=6)
left.set_title("same key used twice")
left.set_xlabel("first sample")
left.set_ylabel("second sample")
right.scatter(split_a, split_b, s=6)
right.set_title("two keys from split")
right.set_xlabel("first sample")
plt.tight_layout()
plt.show()

# %% [markdown]
# The idiom `key, subkey = jax.random.split(key)` appears in every JAX
# program. Read it as "advance the generator and take one draw".
#
# ### `fold_in`: derive a key from an integer
#
# When you already have a natural index, such as a training step, an epoch or
# a worker id, `fold_in` derives a key from it without threading a split key
# through the whole loop.

# %%
base_key = jax.random.key(0)
for step in range(3):
    step_key = jax.random.fold_in(base_key, step)
    print(step, jax.random.uniform(step_key))

# %% [markdown]
# This also makes a training run resumable: the randomness at step 1000 is the
# same whether you ran steps 0 to 999 or restored a checkpoint.
#
# ### New-style and legacy keys
#
# `jax.random.key(seed)` creates a **typed** key array, which is what this
# course uses. You will see `jax.random.PRNGKey(seed)` in older code: it
# creates a raw `uint32` array of shape `(2,)`. Both still work with the
# samplers, but typed keys cannot be confused with ordinary integer arrays, so
# prefer `jax.random.key`.

# %%
typed = jax.random.key(0)
legacy = jax.random.PRNGKey(0)
print("typed: ", typed.dtype, typed.shape)
print("legacy:", legacy.dtype, legacy.shape)

# %% [markdown]
# ### Keys and `vmap`
#
# Keys are arrays, so they batch. To give each example its own randomness,
# split one key per example and `vmap` over the keys.

# %%
def noisy_predict(key, w, x, noise=0.1):
    return predict(w, x + noise * jax.random.normal(key, x.shape))


keys = jax.random.split(jax.random.key(7), batch.shape[0])
print(jax.vmap(noisy_predict, in_axes=(0, None, 0))(keys, w, batch))

# %% [markdown]
# A classic mistake is to pass **one** key with `in_axes=None`: every example
# then receives identical noise.

# %%
shared_key = jax.random.key(7)
same_input = jnp.tile(single, (4, 1))
identical = jax.vmap(noisy_predict, in_axes=(None, None, 0))(shared_key, w, same_input)
distinct = jax.vmap(noisy_predict, in_axes=(0, None, 0))(keys, w, same_input)
print("one shared key:", identical)
print("one key each:  ", distinct)

# %% [markdown]
# All four examples have the same input here, so any difference between the
# outputs comes from the noise alone. The printed values differ only in the
# fourth decimal, so the plot shows each output minus the noise-free
# prediction. With one shared key the four bars are equal: there is
# effectively one noise draw, copied. With one key per example they differ.

# %%
clean = predict(w, single)
positions = np.arange(len(identical))
plt.figure(figsize=(6, 3.5))
plt.bar(positions - 0.2, identical - clean, width=0.4, label="one shared key (in_axes=None)")
plt.bar(positions + 0.2, distinct - clean, width=0.4, label="one key per example (in_axes=0)")
plt.axhline(0.0, color="gray", linewidth=0.8)
plt.xticks(positions, [f"example {i}" for i in positions])
plt.ylabel("output minus noise-free output")
plt.title("Same input, four examples")
plt.legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# ### Putting it together: dropout and parameter initialization
#
# Two places where keys show up in every model.

# %%
def dropout(key, x, rate):
    keep = jax.random.bernoulli(key, 1.0 - rate, x.shape)
    return jnp.where(keep, x / (1.0 - rate), 0.0)


def init_mlp(key, sizes):
    keys = jax.random.split(key, len(sizes) - 1)
    return [
        {
            "w": jax.random.normal(k, (fan_in, fan_out)) * jnp.sqrt(2.0 / fan_in),
            "b": jnp.zeros(fan_out),
        }
        for k, fan_in, fan_out in zip(keys, sizes[:-1], sizes[1:])
    ]


def mlp(params, x, key=None, dropout_rate=0.0):
    for index, layer in enumerate(params[:-1]):
        x = jax.nn.relu(x @ layer["w"] + layer["b"])
        if key is not None:                                  # static: fine under jit
            x = dropout(jax.random.fold_in(key, index), x, dropout_rate)
    return x @ params[-1]["w"] + params[-1]["b"]


init_key, dropout_key = jax.random.split(jax.random.key(3))
mlp_params = init_mlp(init_key, [3, 16, 16, 2])
print("eval: ", mlp(mlp_params, single))
print("train:", mlp(mlp_params, single, key=dropout_key, dropout_rate=0.5))

# %% [markdown]
# Evaluation takes no key, so it is deterministic by construction. There is no
# `model.eval()` flag to forget in this style. Flax NNX reintroduces a
# convenient wrapper for this in notebook 07.

# %% [markdown]
# ## Common pitfalls
#
# - **Reusing a key.** Two samplers called with the same key return correlated
#   values. Split first.
# - **Sharing a key across a `vmap`.** Every example gets the same noise.
# - **Splitting inside a loop without rebinding.** `_, sub = split(key)` in a
#   loop yields the same `sub` each time; write `key, sub = split(key)`.
# - **`vmap` over a function with a Python `if` on values.** Same restriction
#   as `jit`; use `jnp.where`.
# - **Wrong `in_axes`.** If a shared argument is batched by mistake you get a
#   shape error about mismatched batch sizes. Mark shared arguments `None`.
# - **Expecting `vmap` to save memory.** It evaluates the whole batch at once.
#   For memory-bounded mapping use `jax.lax.map`, which runs sequentially.

# %% [markdown]
# ## Exercises
#
# 1. Write `cosine_similarity(a, b)` for two vectors, then use `vmap` to build
#    a function returning the full similarity matrix between two sets of
#    vectors.
# 2. Write `apply_conv1d(kernel, signal)` for a single signal with
#    `jnp.convolve`, and batch it over signals with a shared kernel, then over
#    kernels with a shared signal.
# 3. Estimate pi by Monte Carlo: sample points in the unit square and count
#    those inside the quarter circle. Use `jax.random.split` to run 100
#    independent estimates with `vmap` and report their mean and standard
#    deviation.
# 4. Find the bug:
#
#    ```python
#    key = jax.random.key(0)
#    noise_a = jax.random.normal(key, (1000,))
#    noise_b = jax.random.normal(key, (1000,))
#    print(jnp.corrcoef(noise_a, noise_b)[0, 1])
#    ```

# %% [markdown]
# ### Solutions

# %%
def cosine_similarity(a, b):
    return a @ b / (jnp.linalg.norm(a) * jnp.linalg.norm(b))


similarity_matrix = jax.vmap(jax.vmap(cosine_similarity, in_axes=(None, 0)), in_axes=(0, None))
vectors = jax.random.normal(jax.random.key(4), (5, 8))
np.testing.assert_allclose(jnp.diag(similarity_matrix(vectors, vectors)), 1.0, rtol=1e-5)


def apply_conv1d(kernel, signal):
    return jnp.convolve(signal, kernel, mode="same")


signals = jax.random.normal(jax.random.key(5), (4, 32))
kernels = jax.random.normal(jax.random.key(6), (3, 5))
assert jax.vmap(apply_conv1d, in_axes=(None, 0))(kernels[0], signals).shape == (4, 32)
assert jax.vmap(apply_conv1d, in_axes=(0, None))(kernels, signals[0]).shape == (3, 32)


def estimate_pi(key, samples=2_000):
    xy = jax.random.uniform(key, (samples, 2))
    return 4.0 * jnp.mean(jnp.sum(xy**2, axis=1) < 1.0)


estimates = jax.vmap(estimate_pi)(jax.random.split(jax.random.key(8), 100))
print(f"pi ~ {estimates.mean():.4f} +/- {estimates.std():.4f}")
assert abs(estimates.mean() - jnp.pi) < 0.05

# The 100 estimates, one per split key. They differ because the keys differ,
# and they scatter around the true value.
plt.figure(figsize=(6, 3.5))
plt.hist(np.asarray(estimates), bins=15)
plt.axvline(float(jnp.pi), color="black", linestyle="--", label="pi")
plt.axvline(float(estimates.mean()), color="C1", label="mean of the estimates")
plt.xlabel("estimate of pi")
plt.ylabel("number of estimates")
plt.title("100 independent Monte Carlo estimates")
plt.legend()
plt.tight_layout()
plt.show()

# Exercise 4: the same key is used twice, so the two samples are identical.
bug_key = jax.random.key(0)
correlated = jnp.corrcoef(
    jax.random.normal(bug_key, (1000,)), jax.random.normal(bug_key, (1000,))
)[0, 1]
key_a, key_b = jax.random.split(bug_key)
independent = jnp.corrcoef(
    jax.random.normal(key_a, (1000,)), jax.random.normal(key_b, (1000,))
)[0, 1]
print(f"same key: correlation {correlated:.3f}; split keys: correlation {independent:.3f}")

# %% [markdown]
# ## References
#
# - [Automatic vectorization](https://docs.jax.dev/en/latest/automatic-vectorization.html): the official tutorial on `vmap`, including per-example gradients.
# - [jax.vmap](https://docs.jax.dev/en/latest/_autosummary/jax.vmap.html): reference for `in_axes` and `out_axes`.
# - [Pseudorandom numbers](https://docs.jax.dev/en/latest/random-numbers.html): the official tutorial on keys, `split` and why there is no global state.
# - [jax.random module](https://docs.jax.dev/en/latest/jax.random.html): reference for `key`, `split`, `fold_in` and all samplers.
# - [JAX PRNG Design (JEP 263)](https://docs.jax.dev/en/latest/jep/263-prng.html): the design note behind the splittable, counter-based generator.
# - [JEP 9263: Typed keys and pluggable RNGs](https://docs.jax.dev/en/latest/jep/9263-typed-keys.html): why `jax.random.key` replaced raw `PRNGKey` arrays.
# - [Parallel random numbers: as easy as 1, 2, 3](https://www.thesalmons.org/john/random123/papers/random123sc11.pdf): Salmon et al. (2011), the Threefry generator JAX uses by default.
# - [Splittable pseudorandom number generators using cryptographic hashing](https://publications.lib.chalmers.se/records/fulltext/183348/local_183348.pdf): Claessen and Palka (2013), the splitting construction JAX follows.

# %% [markdown]
# **Next:** [05 · Pytrees and state](../05_pytrees_and_state/05_pytrees_and_state.ipynb)
