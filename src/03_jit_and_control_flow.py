# %% [markdown]
# # 03 · `jit` and control flow
#
# **Goal.** Understand what `jax.jit` actually does, so that its restrictions
# stop being surprising: tracing, recompilation, side effects, and how to
# write loops and branches that compile.
#
# **Prerequisites.** Notebooks 01 and 02.
#
# **Runtime.** CPU. The speed-ups are larger on a GPU.

# %%
import os
import time
from functools import partial

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

SMOKE = os.environ.get("SMOKE") == "1"
print("jax", jax.__version__)


def timed(function, *args, repeats=20):
    """Average wall time of a call in milliseconds, waiting for the result."""
    jax.block_until_ready(function(*args))  # warm-up, includes compilation
    start = time.perf_counter()
    for _ in range(repeats):
        jax.block_until_ready(function(*args))
    return (time.perf_counter() - start) / repeats * 1e3


# %% [markdown]
# ## Why compile
#
# Without `jit`, JAX dispatches every operation to the device one at a time,
# with Python overhead in between. `jax.jit` compiles the whole function with
# XLA into one optimized program: operations are fused, temporaries are
# removed and Python disappears from the hot path.

# %%
def selu(x, alpha=1.67, scale=1.05):
    return scale * jnp.where(x > 0, x, alpha * jnp.exp(x) - alpha)


selu_jit = jax.jit(selu)
data = jax.random.normal(jax.random.key(0), (100_000 if SMOKE else 1_000_000,))

eager_ms, jit_ms = timed(selu, data), timed(selu_jit, data)
print(f"eager: {eager_ms:.3f} ms")
print(f"jit:   {jit_ms:.3f} ms")

# %% [markdown]
# The same two numbers as bars. Both are measured after a warm-up call, so
# compilation is not included. How much shorter the `jit` bar is depends on
# the device and on the array size.

# %%
plt.figure(figsize=(6, 3.5))
plt.bar(["eager", "jit"], [eager_ms, jit_ms])
plt.ylabel("time per call (ms)")
plt.title(f"selu on {data.size:,} elements, after warm-up")
plt.tight_layout()
plt.show()

# %% [markdown]
# `jit` is usually used as a decorator: `@jax.jit`.
#
# ## How it works: tracing
#
# The first time you call a jitted function, JAX runs your Python code
# **once**, with placeholder objects called *tracers* instead of real arrays.
# A tracer knows its shape and dtype but has no values. JAX records the
# operations applied to the tracers, compiles that recording, and caches it.
#
# Later calls with the same shapes and dtypes skip your Python code entirely
# and run the compiled program.
#
# A `print` inside the function makes this visible.

# %%
@jax.jit
def traced(x):
    print("  tracing with", x)          # runs only while tracing
    return x * 2.0


print("first call:")
traced(jnp.ones(3))
print("second call, same shape:")
traced(jnp.ones(3))
print("third call, new shape:")
traced(jnp.ones(4))
print("fourth call, new dtype:")
traced(jnp.ones(3, dtype=jnp.int32))

# %% [markdown]
# Three consequences follow, and they account for almost every `jit` problem.
#
# 1. **Side effects run at trace time only.** The `print` fired on calls one,
#    three and four, never on call two.
# 2. **A new shape or dtype means a new trace and a new compilation.**
# 3. **Values are unknown while tracing.** The printed object is a tracer with
#    a shape and dtype but no numbers.

# %% [markdown]
# ## Consequence 1: side effects
#
# Anything that is not part of the returned computation happens once, at
# trace time. This is the impure function from notebook 01 again.

# %%
call_log = []


@jax.jit
def impure(x):
    call_log.append("called")     # side effect: only during tracing
    return x + 1.0


for _ in range(5):
    impure(jnp.ones(2))
print("calls made: 5, log entries:", len(call_log))

# %% [markdown]
# Reading a global has the same problem in reverse: its value is baked in at
# trace time, and later changes are ignored.

# %%
scale = 2.0


@jax.jit
def uses_global(x):
    return x * scale


print(uses_global(jnp.ones(2)))
scale = 100.0
print(uses_global(jnp.ones(2)), "<- still uses scale = 2.0")

# %% [markdown]
# The fix is always the same: pass it as an argument.
#
# To print real values from inside compiled code, use `jax.debug.print`, which
# runs at execution time.

# %%
@jax.jit
def debuggable(x):
    total = jnp.sum(x)
    jax.debug.print("sum at run time = {t}", t=total)
    return total / x.size


debuggable(jnp.arange(4.0))
debuggable(jnp.arange(4.0) * 10)

# %% [markdown]
# ## Consequence 2: recompilation
#
# Compilation is slow, often hundreds of milliseconds and much more for a
# large model. Each new input shape triggers it again. A training loop whose
# last batch is smaller than the rest pays for a second compilation, and a
# loop over variable-length sequences can recompile on every step.

# %%
@jax.jit
def total(x):
    return jnp.sum(x**2)


call_lengths = [1000, 1000, 1001, 1002]
call_ms = []
for length in call_lengths:
    start = time.perf_counter()
    jax.block_until_ready(total(jnp.ones(length)))
    call_ms.append((time.perf_counter() - start) * 1e3)
    print(f"length {length}: {call_ms[-1]:7.2f} ms")

# %% [markdown]
# On a log scale the pattern is hard to miss. Calls 1, 3 and 4 each see a new
# shape and pay for a compilation. Call 2 repeats the shape of call 1, hits
# the cache, and is far cheaper than the other three.

# %%
plt.figure(figsize=(6, 3.5))
bar_labels = [f"call {i + 1}\nlength {n}" for i, n in enumerate(call_lengths)]
bar_colors = ["C0" if n in call_lengths[:i] else "C1" for i, n in enumerate(call_lengths)]
plt.bar(bar_labels, call_ms, color=bar_colors)
plt.bar([0], [0], color="C1", label="new shape: trace + compile + run")
plt.bar([0], [0], color="C0", label="cached shape: run only")
plt.yscale("log")
plt.ylim(top=max(call_ms) * 30)          # headroom for the legend
plt.ylabel("wall time (ms)")
plt.title("Each new input shape triggers a compilation")
plt.legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# Keep shapes fixed: drop or pad the last batch, and pad sequences to a small
# set of bucket lengths.
#
# Python scalars and other non-array arguments are a related trap. With
# `static_argnums` the *value* becomes part of the cache key, so every new
# value recompiles. That is right for a configuration flag and wrong for
# something that changes each step.

# %%
@partial(jax.jit, static_argnums=1)
def power(x, exponent):
    print(f"  tracing for exponent={exponent}")
    result = x
    for _ in range(exponent - 1):     # Python loop: needs a concrete exponent
        result = result * x
    return result


power(jnp.ones(3), 2)
power(jnp.ones(3), 2)
power(jnp.ones(3), 3)

# %% [markdown]
# ## Consequence 3: values are unknown, so Python `if` fails
#
# A Python `if` needs a concrete `True` or `False`. A tracer has no value.

# %%
@jax.jit
def relu_broken(x):
    if x > 0:
        return x
    return 0.0


try:
    relu_broken(1.0)
except jax.errors.TracerBoolConversionError as error:
    print("TracerBoolConversionError:", str(error).splitlines()[0])

# %% [markdown]
# Note what *is* allowed: branching on **shapes**, dtypes, or Python values
# that are static, because those are known at trace time.

# %%
@jax.jit
def flatten_if_needed(x):
    if x.ndim > 1:                # shape information: concrete during tracing
        x = x.reshape(-1)
    return x.sum()


print(flatten_if_needed(jnp.ones((2, 3))))

# %% [markdown]
# For branches that depend on values, there are three tools.
#
# | Tool | Use it when |
# |---|---|
# | `jnp.where(cond, a, b)` | both sides are cheap; computes both, selects elementwise |
# | `jax.lax.cond(pred, true_fn, false_fn, *operands)` | a scalar predicate picks one of two expensive branches |
# | `jax.lax.switch(index, branches, *operands)` | more than two branches |

# %%
@jax.jit
def relu(x):
    return jnp.where(x > 0, x, 0.0)


@jax.jit
def step_or_reset(state, should_reset):
    return jax.lax.cond(
        should_reset,
        lambda s: jnp.zeros_like(s),     # true branch
        lambda s: s + 1.0,               # false branch
        state,
    )


print(relu(jnp.array([-1.0, 2.0])))
print(step_or_reset(jnp.ones(2), False), step_or_reset(jnp.ones(2), True))

# %% [markdown]
# Both branches of `cond` must return the same shapes and dtypes, because the
# compiled program has one fixed output type.

# %% [markdown]
# ## Loops
#
# A Python `for` loop inside `jit` works, but it is **unrolled**: a loop of
# 1000 steps becomes 1000 copies of the body in the compiled program. Compile
# time grows with the number of iterations.
#
# The structured alternatives compile the body once.
#
# | Tool | Python equivalent | Differentiable in reverse mode |
# |---|---|---|
# | `jax.lax.fori_loop(lo, hi, body, init)` | `for i in range(lo, hi)` | yes, when bounds are static |
# | `jax.lax.while_loop(cond, body, init)` | `while cond(x)` | no |
# | `jax.lax.scan(f, init, xs)` | loop with carried state **and** per-step outputs | yes |
#
# `scan` is the one to learn well: an RNN, an ODE solver, a training loop and
# a rollout in a reinforcement learning environment are all scans.

# %% [markdown]
# ### `scan`
#
# ```python
# def step(carry, x):
#     ...
#     return new_carry, y
#
# final_carry, ys = jax.lax.scan(step, init_carry, xs)
# ```
#
# It walks along the leading axis of `xs`, threads `carry` through, and stacks
# every `y`.

# %%
def cumulative_sum(xs):
    def step(carry, x):
        carry = carry + x
        return carry, carry

    return jax.lax.scan(step, 0.0, xs)


final, partial_sums = cumulative_sum(jnp.arange(1.0, 6.0))
print(final, partial_sums)

# %% [markdown]
# A more realistic example: a recurrent cell unrolled over a sequence. This is
# exactly what notebook 09 builds on for the LSTM.

# %%
def rnn_forward(params, inputs):
    def step(hidden, x):
        hidden = jnp.tanh(hidden @ params["w_hh"] + x @ params["w_xh"] + params["b"])
        return hidden, hidden

    initial = jnp.zeros(params["b"].shape)
    return jax.lax.scan(step, initial, inputs)


k1, k2, k3 = jax.random.split(jax.random.key(1), 3)
rnn_params = {
    "w_hh": jax.random.normal(k1, (16, 16)) * 0.1,
    "w_xh": jax.random.normal(k2, (8, 16)) * 0.1,
    "b": jnp.zeros(16),
}
sequence = jax.random.normal(k3, (50 if SMOKE else 500, 8))

last_hidden, all_hidden = jax.jit(rnn_forward)(rnn_params, sequence)
print(last_hidden.shape, all_hidden.shape)

# %% [markdown]
# `all_hidden` is the stacked per-step output: one row per time step, one
# column per hidden unit. Plotting a few columns over the first 50 steps
# shows the trajectory that `scan` recorded. The inputs are random noise, so
# the curves are noisy too, but every value stays inside (-1, 1), the range
# of `tanh`.

# %%
plt.figure(figsize=(6, 3.5))
for unit in range(3):
    plt.plot(all_hidden[:50, unit], label=f"hidden unit {unit}")
plt.xlabel("time step")
plt.ylabel("hidden activation")
plt.title("Per-step outputs stacked by lax.scan")
plt.legend(ncol=3, fontsize=8)
plt.tight_layout()
plt.show()

# %% [markdown]
# Compare compile times of the unrolled Python loop and the scan. The gap
# widens with sequence length.

# %%
def rnn_python_loop(params, inputs):
    hidden = jnp.zeros(params["b"].shape)
    for x in inputs:                       # unrolled at trace time
        hidden = jnp.tanh(hidden @ params["w_hh"] + x @ params["w_xh"] + params["b"])
    return hidden


def compile_time(function, *args):
    fresh = jax.jit(lambda *a: function(*a))   # new function object: empty cache
    start = time.perf_counter()
    jax.block_until_ready(fresh(*args))
    return time.perf_counter() - start


loop_seconds = compile_time(rnn_python_loop, rnn_params, sequence)
scan_seconds = compile_time(rnn_forward, rnn_params, sequence)
print(f"python loop: {loop_seconds:.2f} s to compile and run")
print(f"lax.scan:    {scan_seconds:.2f} s to compile and run")

# %% [markdown]
# Both bars are a first call on a fresh function, so they are dominated by
# tracing and compilation. The Python loop traces one copy of the body per
# time step; the scan traces the body once.

# %%
plt.figure(figsize=(6, 3.5))
plt.bar(["Python loop (unrolled)", "lax.scan"], [loop_seconds, scan_seconds])
plt.ylabel("first call: compile + run (s)")
plt.title(f"RNN over {sequence.shape[0]} time steps")
plt.tight_layout()
plt.show()

# %% [markdown]
# ### `fori_loop` and `while_loop`

# %%
@jax.jit
def power_iteration(matrix, steps=50):
    def body(_, vector):
        vector = matrix @ vector
        return vector / jnp.linalg.norm(vector)

    vector = jax.lax.fori_loop(0, steps, body, jnp.ones(matrix.shape[0]))
    return vector @ matrix @ vector          # dominant eigenvalue estimate


@jax.jit
def newton_sqrt(target, tolerance=1e-6):
    def not_converged(state):
        guess, _ = state
        return jnp.abs(guess * guess - target) > tolerance

    def refine(state):
        guess, iterations = state
        return 0.5 * (guess + target / guess), iterations + 1

    return jax.lax.while_loop(not_converged, refine, (target, 0))


symmetric = jnp.array([[2.0, 1.0], [1.0, 3.0]])
print("dominant eigenvalue:", power_iteration(symmetric), "exact:", np.linalg.eigvalsh(symmetric)[-1])
print("sqrt(2), iterations:", newton_sqrt(2.0))

# %% [markdown]
# `while_loop` runs a data-dependent number of iterations, so reverse-mode
# differentiation through it is not supported. If you need gradients, use
# `scan` or `fori_loop` with a fixed number of steps.

# %% [markdown]
# ## Where to put `jit`
#
# Compile the **largest** unit that has fixed shapes, typically the whole
# training step, not the individual layers. Transformations compose, and
# `jit` goes on the outside.

# %%
def loss(w, x, y):
    return jnp.mean((x @ w - y) ** 2)


@jax.jit
def train_step(w, x, y, learning_rate=0.1):
    value, grad = jax.value_and_grad(loss)(w, x, y)
    return w - learning_rate * grad, value


kx, kw = jax.random.split(jax.random.key(2))
features = jax.random.normal(kx, (256, 4))
true_w = jnp.array([1.0, -2.0, 0.5, 3.0])
labels = features @ true_w

w = jnp.zeros(4)
for _ in range(30 if SMOKE else 300):
    w, value = train_step(w, features, labels)
print("loss", value, "w", w)

# %% [markdown]
# ## Looking at what was traced
#
# `jax.make_jaxpr` shows the recorded program. It is the fastest way to answer
# "what did JAX actually see?" when a function misbehaves under `jit`.

# %%
print(jax.make_jaxpr(selu)(jnp.ones(3)))

# %% [markdown]
# ## Common pitfalls
#
# - **`print` shows tracers or prints once.** Use `jax.debug.print`.
# - **Globals and attributes are frozen at trace time.** Pass them as
#   arguments.
# - **`if tracer:` raises `TracerBoolConversionError`.** Use `jnp.where` or
#   `jax.lax.cond`.
# - **Slow steps scattered through training.** Changing shapes are causing
#   recompilation; pad or drop the odd batch.
# - **Very long compile time.** A Python loop is being unrolled; use
#   `jax.lax.scan` or `fori_loop`.
# - **Timing the first call.** It includes compilation. Warm up first.
# - **Jitting a function defined inside a loop.** Each new function object has
#   an empty cache, so it recompiles every time. Define it once, outside.

# %% [markdown]
# ## Exercises
#
# 1. Predict, then verify, how many times "tracing" is printed:
#
#    ```python
#    @jax.jit
#    def f(x, n):
#        print("tracing")
#        return x * n
#
#    f(jnp.ones(2), 1); f(jnp.ones(2), 2); f(jnp.ones(2), 2.0); f(jnp.ones(3), 2)
#    ```
# 2. Write `clip_by_norm(x, max_norm)` that rescales `x` only when its norm
#    exceeds `max_norm`. Make it work under `jit` with `jnp.where`, then again
#    with `jax.lax.cond`.
# 3. Implement an exponential moving average over a 1-D signal with
#    `jax.lax.scan`, returning the whole smoothed sequence.
# 4. Use `scan` to run 100 gradient descent steps on `loss` above inside a
#    single compiled function, returning the final `w` and the loss curve.

# %% [markdown]
# ### Solutions

# %%
trace_count = []


@jax.jit
def f(x, n):
    trace_count.append(1)
    return x * n


f(jnp.ones(2), 1); f(jnp.ones(2), 2); f(jnp.ones(2), 2.0); f(jnp.ones(3), 2)
# int -> one trace (1 and 2 share it: the value is traced, not static),
# float -> second trace (new dtype), new shape -> third trace.
print("traces:", len(trace_count))
assert len(trace_count) == 3


@jax.jit
def clip_by_norm(x, max_norm):
    norm = jnp.linalg.norm(x)
    return jnp.where(norm > max_norm, x * max_norm / norm, x)


@jax.jit
def clip_by_norm_cond(x, max_norm):
    norm = jnp.linalg.norm(x)
    return jax.lax.cond(norm > max_norm, lambda v: v * max_norm / norm, lambda v: v, x)


vector = jnp.array([3.0, 4.0])
np.testing.assert_allclose(clip_by_norm(vector, 1.0), clip_by_norm_cond(vector, 1.0))
np.testing.assert_allclose(clip_by_norm(vector, 10.0), vector)


@jax.jit
def ema(signal, decay=0.9):
    def step(average, x):
        average = decay * average + (1.0 - decay) * x
        return average, average

    return jax.lax.scan(step, signal[0], signal)[1]


assert ema(jnp.ones(10)).shape == (10,)


@jax.jit
def fit(w, x, y, learning_rate=0.1):
    def step(w, _):
        value, grad = jax.value_and_grad(loss)(w, x, y)
        return w - learning_rate * grad, value

    return jax.lax.scan(step, w, None, length=100)


final_w, curve = fit(jnp.zeros(4), features, labels)
print("final loss:", curve[-1])
assert curve[-1] < curve[0]

# %% [markdown]
# ## References
#
# - [Just-in-time compilation](https://docs.jax.dev/en/latest/jit-compilation.html): the official tutorial on tracing, caching and when `jit` helps.
# - [Control flow and logical operators with JIT](https://docs.jax.dev/en/latest/control-flow.html): Python control flow versus `cond`, `switch`, `while_loop`, `fori_loop` and `scan`.
# - [jax.jit](https://docs.jax.dev/en/latest/_autosummary/jax.jit.html): reference, including `static_argnums` and `static_argnames`.
# - [jax.lax.scan](https://docs.jax.dev/en/latest/_autosummary/jax.lax.scan.html): reference, with the Python loop it is equivalent to.
# - [jax.lax.cond](https://docs.jax.dev/en/latest/_autosummary/jax.lax.cond.html): reference for value-dependent branching.
# - [Introduction to debugging](https://docs.jax.dev/en/latest/debugging.html): `jax.debug.print` and other tools that work inside compiled code.
# - [The jaxpr language](https://docs.jax.dev/en/latest/601/jaxpr.html): how to read the output of `jax.make_jaxpr`.
# - [Compiling machine learning programs via high-level tracing](https://mlsys.org/Conferences/doc/2018/146.pdf): Frostig, Johnson and Leary (2018), the tracing-to-XLA design behind `jit`.

# %% [markdown]
# **Next:** [04 · `vmap` and random numbers](../04_vmap_and_prng/04_vmap_and_prng.ipynb)
