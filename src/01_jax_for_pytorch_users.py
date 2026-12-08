# %% [markdown]
# # 01 · JAX for PyTorch and Keras users
#
# **Goal.** Get a working mental model of JAX: what an array is, why you cannot
# mutate it, where it lives, and what "functional" means in practice.
#
# **Prerequisites.** NumPy, and experience training models in PyTorch or Keras.
#
# **Runtime.** CPU is enough. Any Colab runtime works.

# %% [markdown]
# ## Setup
#
# Colab ships JAX preinstalled. The cell below only prints what you have, so
# that a version mismatch is the first thing you see rather than the last.

# %%
import os

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

SMOKE = os.environ.get("SMOKE") == "1"  # shrinks workloads for quick CPU test runs

print("jax", jax.__version__)
print("devices", jax.devices())

# %% [markdown]
# ## The one-paragraph model
#
# JAX is NumPy plus **function transformations**. You write a plain Python
# function of arrays, and JAX gives you new functions derived from it:
#
# | Transformation | What you get | PyTorch analogue |
# |---|---|---|
# | `jax.grad(f)` | a function that computes the gradient of `f` | `loss.backward()` |
# | `jax.jit(f)` | a compiled version of `f` | `torch.compile` |
# | `jax.vmap(f)` | a batched version of `f` | `torch.vmap` |
#
# These transformations only work reliably on **pure functions**: the output
# depends only on the inputs, and nothing outside the function is modified.
# Almost every difference from PyTorch follows from that single rule:
#
# - arrays are immutable,
# - model parameters are passed in and returned, not stored and mutated,
# - random numbers need an explicit key.
#
# This notebook covers arrays. Gradients, compilation, batching and randomness
# each get their own notebook.

# %% [markdown]
# ## `jax.numpy` is NumPy, mostly
#
# The API mirrors NumPy closely enough that `jnp` is usually a drop-in
# replacement.

# %%
x = jnp.arange(6.0).reshape(2, 3)
print(x)
print(type(x))
print(x.shape, x.dtype)
print(jnp.sin(x).sum(axis=1))
print(x @ x.T)

# %% [markdown]
# Two things in that output are worth noticing.
#
# **The public type is `jax.Array`.** The printed class is an internal
# implementation (`ArrayImpl`), and there is one array type for CPU, GPU and
# TPU. Use `jax.Array` in type hints and `isinstance` checks.
#
# **The dtype is `float32`, not `float64`.** JAX defaults to 32-bit because
# that is what accelerators want. NumPy defaults to 64-bit, so results can
# differ in the last digits.

# %%
print(np.arange(3.0).dtype)   # float64
print(jnp.arange(3.0).dtype)  # float32

# Asking for float64 gives float32 (with a warning) unless x64 mode is enabled.
print(jnp.array([1.0], dtype=jnp.float64).dtype)

# %% [markdown]
# "The last digits" has a concrete size. The plot below evaluates `sin` in
# NumPy (`float64`) and in JAX (`float32`) on the same points and shows the
# absolute difference. Look at the vertical scale: every difference is below
# 1e-6, because `float32` holds roughly seven significant digits.

# %%
grid = np.linspace(0.0, 10.0, 400)
difference = np.abs(np.sin(grid) - np.asarray(jnp.sin(grid), dtype=np.float64))
print(f"largest difference: {difference.max():.1e}")

plt.figure(figsize=(6, 3.5))
plt.semilogy(grid, difference, ".", markersize=3)
plt.xlabel("x")
plt.ylabel("|sin float64 - sin float32|")
plt.title("NumPy (float64) versus JAX (float32)")
plt.tight_layout()
plt.show()

# %% [markdown]
# If you need 64-bit precision (scientific computing, numerical checks), turn
# it on once at the start of the program with
# `jax.config.update("jax_enable_x64", True)`. For deep learning, leave it off.

# %% [markdown]
# ## Arrays are immutable
#
# This is the first thing that breaks when porting NumPy or PyTorch code.

# %%
a = jnp.zeros(5)
try:
    a[0] = 1.0
except TypeError as error:
    print("TypeError:", str(error).splitlines()[0])

# %% [markdown]
# The replacement is the `.at` property, which returns a **new** array and
# leaves the original untouched.

# %%
b = a.at[0].set(1.0)
c = b.at[1:3].add(5.0)
d = c.at[-1].mul(3.0).at[-1].set(7.0)

print("a", a)
print("b", b)
print("c", c)
print("d", d)

# %% [markdown]
# | NumPy / PyTorch in-place | JAX |
# |---|---|
# | `x[i] = v` | `x = x.at[i].set(v)` |
# | `x[i] += v` | `x = x.at[i].add(v)` |
# | `x[i] *= v` | `x = x.at[i].mul(v)` |
# | `x[i] = max(x[i], v)` | `x = x.at[i].max(v)` |
#
# This looks wasteful, but inside a compiled function the compiler turns these
# into in-place updates when it is safe to do so. You write the functional
# form and get the performance of the mutating one.

# %% [markdown]
# ### Out-of-bounds indexing does not raise
#
# NumPy raises `IndexError` for a bad index. JAX cannot, because code running
# on an accelerator has no way to raise a Python exception. Instead, reads are
# clamped to the last valid index and writes are dropped.

# %%
v = jnp.arange(5)
print(v[10])                 # clamped: returns the last element
print(v.at[10].set(99))      # dropped: array unchanged

# %% [markdown]
# Reading every index from 0 to 9 of that 5-element array makes the clamping
# visible. Past the dashed line the array has ended, and JAX keeps returning
# the last element instead of failing.

# %%
requested = jnp.arange(10)
returned = v[requested]

plt.figure(figsize=(6, 3.5))
plt.step(requested, returned, where="mid", marker="o", label="value returned by v[i]")
plt.axvline(len(v) - 0.5, color="gray", linestyle="--", label="end of the array")
plt.xlabel("requested index i")
plt.ylabel("returned value")
plt.title("Out-of-bounds reads are clamped")
plt.legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# This is a real source of silent bugs. Validate indices before they reach
# JAX code.

# %% [markdown]
# ## Moving data between NumPy and JAX
#
# Conversion is explicit in one direction and automatic in the other.

# %%
from_numpy = jnp.asarray(np.ones((2, 2)))     # NumPy -> JAX (copies to the device)
back_to_numpy = np.asarray(from_numpy)        # JAX -> NumPy (copies to host memory)
print(type(from_numpy).__name__, type(back_to_numpy).__name__)

# JAX functions accept NumPy arrays directly.
print(jnp.sum(np.ones(4)))

# %% [markdown]
# JAX functions do **not** accept Python lists as array inputs. This is
# deliberate: converting a long list element by element is slow, and failing
# loudly is better than being slow silently.

# %%
try:
    jnp.sum([1, 2, 3])
except TypeError as error:
    print("TypeError:", str(error).splitlines()[0])

print(jnp.sum(jnp.array([1, 2, 3])))

# %% [markdown]
# ## Devices
#
# In PyTorch you move tensors with `.to(device)` or `.cuda()`. In JAX there is
# normally nothing to do: arrays are created on the default device, which is
# the accelerator if one is present.

# %%
x = jnp.ones((1000, 1000))
print(x.device)
print(x.devices())

# %% [markdown]
# On a Colab GPU runtime this prints `cuda:0`; on CPU it prints the CPU
# device. You only reach for `jax.device_put` when you need explicit
# placement, and for multi-device work you use sharding (notebook 06).

# %% [markdown]
# ## Execution is asynchronous
#
# JAX returns from an operation before the accelerator has finished computing
# it. That matters as soon as you measure time: without waiting for the
# result, you time the dispatch, not the work.

# %%
import time

size = 500 if SMOKE else 3000
m = jnp.ones((size, size))

start = time.perf_counter()
result = m @ m
dispatch_time = time.perf_counter() - start

start = time.perf_counter()
result = (m @ m).block_until_ready()
real_time = time.perf_counter() - start

print(f"without block_until_ready: {dispatch_time * 1e3:.2f} ms")
print(f"with block_until_ready:    {real_time * 1e3:.2f} ms")

# %% [markdown]
# The bars show the two measurements. The left one stops the clock when the
# call returns, which can be before the product is finished. The right one
# waits for the result. How far apart they are depends on the device and on
# the matrix size.

# %%
plt.figure(figsize=(6, 3.5))
plt.bar(["without\nblock_until_ready", "with\nblock_until_ready"],
        [dispatch_time * 1e3, real_time * 1e3])
plt.ylabel("wall time (ms)")
plt.title(f"Timing one {size} x {size} matrix product")
plt.tight_layout()
plt.show()

# %% [markdown]
# The first number only measures how long it took to hand the work over, so it
# can be far smaller than the real cost, on CPU as well as on a GPU.
# **Always call `.block_until_ready()` when benchmarking.**

# %% [markdown]
# ## Pure functions
#
# A function is pure when its result depends only on its arguments and it
# changes nothing outside itself. Here is the same computation written both
# ways.

# %%
# Impure: reads and writes a global. This is the habit to drop.
counter = 0


def impure_scale(x):
    global counter
    counter += 1
    return x * counter


# Pure: state goes in as an argument and comes out as a result.
def pure_scale(x, counter):
    counter = counter + 1
    return x * counter, counter


value, state = pure_scale(jnp.ones(3), 0)
value, state = pure_scale(value, state)
print(value, state)

# %% [markdown]
# The impure version works when called directly, and that is what makes it
# dangerous: it breaks only once you compile it. Notebook 03 shows exactly
# how. For now, the pattern to remember is
#
# ```python
# new_state, output = step(state, inputs)
# ```
#
# A training step in JAX has this shape: parameters and optimizer state go in,
# updated parameters and optimizer state come out.
#
# | | PyTorch | JAX |
# |---|---|---|
# | Parameters | stored in `nn.Module`, mutated by the optimizer | a plain nested structure you pass around |
# | Gradients | accumulated in `param.grad` | returned by a function |
# | Update | `optimizer.step()` mutates in place | `params = update(params, grads)` |
# | Randomness | global generator | explicit key argument |
#
# Flax NNX (notebook 07) brings back a module-style API on top of this, so you
# will not write everything by hand forever. Learning the functional core
# first makes the NNX behaviour predictable instead of magical.

# %% [markdown]
# ## A first taste of the transformations
#
# The next notebooks go deep on each of these. This is only to show that they
# compose.

# %%
def loss(w, x, y):
    prediction = jnp.tanh(x @ w)
    return jnp.mean((prediction - y) ** 2)


w = jnp.array([0.5, -0.3, 0.1])
xs = jnp.ones((4, 3))
ys = jnp.zeros(4)

grad_fn = jax.grad(loss)                 # gradient with respect to the first argument
fast_grad_fn = jax.jit(grad_fn)          # compiled gradient
per_example = jax.vmap(grad_fn, in_axes=(None, 0, 0))  # one gradient per example

print("loss       ", loss(w, xs, ys))
print("grad       ", fast_grad_fn(w, xs, ys))
print("per-example", per_example(w, xs, ys).shape)

# %% [markdown]
# ## Common pitfalls
#
# - **Mutating an array.** Use `x = x.at[i].set(v)` and remember to rebind the
#   name; `x.at[i].set(v)` on its own line does nothing.
# - **Expecting `IndexError`.** Out-of-bounds reads clamp and writes are
#   dropped.
# - **Expecting `float64`.** The default is `float32`.
# - **Passing lists.** Convert with `jnp.array(...)` first.
# - **Benchmarking without `block_until_ready()`.** You measure dispatch only.
# - **Hidden state.** Globals, attributes mutated inside a function and
#   `print` calls will misbehave once the function is compiled.

# %% [markdown]
# ## Exercises
#
# 1. Write `normalize_rows(x)` that divides each row of a 2-D array by its L2
#    norm, without any in-place operation. Check it against NumPy.
# 2. Write `one_hot(labels, num_classes)` using `jnp.zeros` and `.at[...]`.
#    Then compare with the one-liner `labels[:, None] == jnp.arange(num_classes)`
#    and with `jax.nn.one_hot`.
# 3. Rewrite this running-mean class as a pure function
#    `update(state, x) -> (state, mean)`:
#
#    ```python
#    class RunningMean:
#        def __init__(self):
#            self.total, self.count = 0.0, 0
#        def update(self, x):
#            self.total += x
#            self.count += 1
#            return self.total / self.count
#    ```
# 4. Time `jnp.linalg.inv` on a 2000 x 2000 matrix with and without
#    `block_until_ready()`, on a CPU runtime and on a GPU runtime.

# %% [markdown]
# ### Solutions
#
# Try the exercises before reading on.

# %%
def normalize_rows(x):
    return x / jnp.linalg.norm(x, axis=1, keepdims=True)


def one_hot(labels, num_classes):
    out = jnp.zeros((labels.shape[0], num_classes))
    return out.at[jnp.arange(labels.shape[0]), labels].set(1.0)


def running_mean_update(state, x):
    total, count = state
    total, count = total + x, count + 1
    return (total, count), total / count


rows = jnp.array([[3.0, 4.0], [1.0, 0.0]])
np.testing.assert_allclose(
    normalize_rows(rows),
    np.asarray(rows) / np.linalg.norm(np.asarray(rows), axis=1, keepdims=True),
    rtol=1e-6,
)

labels = jnp.array([0, 2, 1])
np.testing.assert_array_equal(one_hot(labels, 3), jax.nn.one_hot(labels, 3))

state = (0.0, 0)
for sample in [2.0, 4.0, 6.0]:
    state, mean = running_mean_update(state, sample)
assert mean == 4.0
print("all checks passed")

# %% [markdown]
# ## References
#
# - [Quickstart: How to think in JAX](https://docs.jax.dev/en/latest/notebooks/thinking_in_jax.html): the official short tour of arrays, `jit`, `grad` and `vmap`.
# - [Key concepts](https://docs.jax.dev/en/latest/key-concepts.html): `jax.Array`, transformations, tracing and pytrees in a few pages.
# - [JAX - The Sharp Bits](https://docs.jax.dev/en/latest/notebooks/Common_Gotchas_in_JAX.html): pure functions, immutable arrays, out-of-bounds indexing, non-array inputs, default dtypes.
# - [jax.numpy.ndarray.at](https://docs.jax.dev/en/latest/_autosummary/jax.numpy.ndarray.at.html): reference for the `.at[...]` functional updates.
# - [Asynchronous dispatch](https://docs.jax.dev/en/latest/async_dispatch.html): why a call returns before the work is done.
# - [Benchmarking JAX code](https://docs.jax.dev/en/latest/benchmarking.html): how to time JAX correctly.
# - [Compiling machine learning programs via high-level tracing](https://mlsys.org/Conferences/doc/2018/146.pdf): Frostig, Johnson and Leary (2018), the paper that introduced JAX.
# - [jax-ml/jax on GitHub](https://github.com/jax-ml/jax): source code, releases and issue tracker.

# %% [markdown]
# **Next:** [02 · Automatic differentiation](../02_autodiff/02_autodiff.ipynb)
