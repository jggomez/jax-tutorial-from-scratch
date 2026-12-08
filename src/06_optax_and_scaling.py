# %% [markdown]
# # 06 · Optax and scaling up
#
# **Goal.** Replace hand-written update rules with Optax, build a complete
# mini-batch training loop, and take a first look at how JAX distributes work
# over several devices.
#
# **Prerequisites.** Notebooks 01 to 05.
#
# **Runtime.** CPU. The sharding section simulates four CPU devices so it runs
# anywhere; the same code targets real GPUs or TPU cores.

# %%
import os
import time

import jax

# Must run before JAX initializes its backend: split the CPU into 4 logical
# devices so the sharding section has something to distribute over.
jax.config.update("jax_num_cpu_devices", 4)

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import optax

SMOKE = os.environ.get("SMOKE") == "1"
print("jax", jax.__version__, "optax", optax.__version__)
print("cpu devices:", len(jax.devices("cpu")))

# %% [markdown]
# ## Optax in one picture
#
# In PyTorch an optimizer owns references to the parameters and mutates them
# in `step()`. An Optax optimizer owns nothing. It is a pair of pure
# functions:
#
# ```python
# opt_state = optimizer.init(params)
# updates, opt_state = optimizer.update(grads, opt_state, params)
# params = optax.apply_updates(params, updates)
# ```
#
# `opt_state` is a pytree (Adam moments, step count), so it travels through
# `jit` and `scan` like any other state.

# %%
def init_mlp(key, sizes):
    keys = jax.random.split(key, len(sizes) - 1)
    return [
        {"w": jax.random.normal(k, (m, n)) * jnp.sqrt(2.0 / m), "b": jnp.zeros(n)}
        for k, m, n in zip(keys, sizes[:-1], sizes[1:])
    ]


def forward(params, x):
    for layer in params[:-1]:
        x = jax.nn.relu(x @ layer["w"] + layer["b"])
    return x @ params[-1]["w"] + params[-1]["b"]


def loss_fn(params, x, y):
    logits = forward(params, x)
    loss = optax.softmax_cross_entropy_with_integer_labels(logits, y).mean()
    return loss, jnp.mean(jnp.argmax(logits, axis=-1) == y)


def make_train_step(optimizer):
    """Build a compiled training step for a given optimizer."""

    @jax.jit
    def train_step(params, opt_state, x, y):
        (loss, accuracy), grads = jax.value_and_grad(loss_fn, has_aux=True)(params, x, y)
        updates, opt_state = optimizer.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        return params, opt_state, {"loss": loss, "accuracy": accuracy}

    return train_step


params = init_mlp(jax.random.key(0), [20, 64, 64, 4])
optimizer = optax.adam(learning_rate=1e-3)
opt_state = optimizer.init(params)
train_step = make_train_step(optimizer)


# %% [markdown]
# `optax.softmax_cross_entropy_with_integer_labels` is the equivalent of
# `nn.CrossEntropyLoss`. Optax losses return **one value per example**; you
# apply the reduction yourself.
#
# The step is built by a factory so that the optimizer is an explicit input
# rather than a global read at trace time (the trap from notebook 03).
#
# ## A dataset and a mini-batch loop
#
# JAX has no `DataLoader`. Data loading is ordinary Python or NumPy code that
# hands arrays to the jitted step. Here is the smallest useful loader;
# notebook 08 replaces it with Grain.

# %%
def make_dataset(key, examples, features=20, classes=4):
    key_x, key_w = jax.random.split(key)
    x = jax.random.normal(key_x, (examples, features))
    hidden = jnp.tanh(x @ jax.random.normal(key_w, (features, classes)))
    return np.asarray(x), np.asarray(jnp.argmax(hidden, axis=-1))


def batches(x, y, batch_size, rng):
    """Shuffled mini-batches. Drops the last partial batch to keep shapes fixed."""
    order = rng.permutation(len(x))
    for start in range(0, len(x) - batch_size + 1, batch_size):
        index = order[start : start + batch_size]
        yield x[index], y[index]


all_x, all_y = make_dataset(jax.random.key(1), 2048 if SMOKE else 10240)
split = len(all_x) * 4 // 5
train_x, train_y = all_x[:split], all_y[:split]
test_x, test_y = all_x[split:], all_y[split:]

rng = np.random.default_rng(0)
epochs = 2 if SMOKE else 10
adam_losses = []                      # one entry per step, plotted further down
for epoch in range(epochs):
    for x, y in batches(train_x, train_y, 128, rng):
        params, opt_state, metrics = train_step(params, opt_state, x, y)
        adam_losses.append(float(metrics["loss"]))
    print(f"epoch {epoch}  loss {metrics['loss']:.4f}  accuracy {metrics['accuracy']:.3f}")

# %% [markdown]
# Dropping the last partial batch is deliberate: a different batch size would
# be a new input shape and trigger a recompilation (notebook 03).

# %% [markdown]
# ## Composing optimizers with `chain`
#
# Optax optimizers are built from small **gradient transformations** that you
# chain. Gradient clipping, weight decay and the learning-rate schedule are
# not optimizer options; they are links in the chain.

# %%
total_steps = epochs * (len(train_x) // 128)
schedule = optax.warmup_cosine_decay_schedule(
    init_value=0.0,
    peak_value=3e-3,
    warmup_steps=max(1, total_steps // 10),
    decay_steps=total_steps,
    end_value=1e-5,
)

optimizer = optax.chain(
    optax.clip_by_global_norm(1.0),
    optax.adamw(learning_rate=schedule, weight_decay=1e-4),
)

print("learning rate at steps 0, warmup end, last:",
      [float(schedule(s)) for s in (0, max(1, total_steps // 10), total_steps)])

# %% [markdown]
# Because the schedule is just a function, you can evaluate it on every step
# and plot it before training anything. The learning rate climbs linearly
# from 0 to the peak during warmup, then follows half a cosine down to the
# end value.

# %%
schedule_steps = jnp.arange(total_steps + 1)

plt.figure(figsize=(6, 3.5))
plt.plot(schedule_steps, schedule(schedule_steps))
plt.axvline(max(1, total_steps // 10), color="gray", linestyle="--", label="end of warmup")
plt.xlabel("optimizer step")
plt.ylabel("learning rate")
plt.title("warmup_cosine_decay_schedule")
plt.legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# A schedule is a function from the step number to a value, and it can be
# passed anywhere a learning rate is expected. There is no separate scheduler
# object to `step()`.
#
# `adamw` is itself a chain: `scale_by_adam`, then `add_decayed_weights`, then
# `scale_by_learning_rate`. Knowing that lets you assemble variants yourself.

# %%
handmade_adamw = optax.chain(
    optax.scale_by_adam(),
    optax.add_decayed_weights(1e-4),
    optax.scale_by_learning_rate(schedule),
)
print(type(handmade_adamw).__name__)

# %% [markdown]
# ### Weight decay on weights only
#
# Decaying biases and normalization parameters is usually undesirable. Pass a
# `mask`: a pytree of booleans with the same structure as the parameters.

# %%
decay_mask = [{"w": True, "b": False} for _ in params]
optimizer = optax.chain(
    optax.clip_by_global_norm(1.0),
    optax.adamw(learning_rate=schedule, weight_decay=1e-4, mask=decay_mask),
)

# %% [markdown]
# ### Different treatment for different parameters
#
# `optax.multi_transform` routes each parameter to a transformation by label.
# This is how you **freeze layers** for transfer learning (notebook 11) or
# give a pretrained backbone a smaller learning rate than a new head.

# %%
labels = [{"w": "frozen", "b": "frozen"}] + [{"w": "train", "b": "train"} for _ in params[1:]]
partial_optimizer = optax.multi_transform(
    {"train": optax.adam(1e-3), "frozen": optax.set_to_zero()},
    labels,
)

frozen_before = params[0]["w"]
state = partial_optimizer.init(params)
_, grads = jax.value_and_grad(loss_fn, has_aux=True)(params, train_x[:128], train_y[:128])
updates, state = partial_optimizer.update(grads, state, params)
stepped = optax.apply_updates(params, updates)

print("first layer changed:", bool(jnp.any(stepped[0]["w"] != frozen_before)))
print("last layer changed: ", bool(jnp.any(stepped[-1]["w"] != params[-1]["w"])))

# %% [markdown]
# ### Gradient accumulation
#
# When the batch you want does not fit in memory, `optax.MultiSteps`
# accumulates gradients over several small batches and applies one update.

# %%
accumulating = optax.MultiSteps(optax.adam(1e-3), every_k_schedule=4)
print(type(accumulating.init(params)).__name__)

# %% [markdown]
# ## Training with the full recipe

# %%
params = init_mlp(jax.random.key(0), [20, 64, 64, 4])
opt_state = optimizer.init(params)
train_step = make_train_step(optimizer)


@jax.jit
def eval_step(params, x, y):
    loss, accuracy = loss_fn(params, x, y)
    return {"loss": loss, "accuracy": accuracy}


history = []
recipe_losses = []
for epoch in range(epochs):
    for x, y in batches(train_x, train_y, 128, rng):
        params, opt_state, metrics = train_step(params, opt_state, x, y)
        recipe_losses.append(float(metrics["loss"]))
    test_metrics = eval_step(params, test_x, test_y)
    history.append(float(test_metrics["accuracy"]))
    print(f"epoch {epoch}  train loss {metrics['loss']:.4f}  test accuracy {test_metrics['accuracy']:.3f}")

assert history[-1] > (0.3 if SMOKE else 0.8)

# %% [markdown]
# The training loss at every step for the two runs so far: plain Adam with a
# constant learning rate of 1e-3, and the full recipe. Both start from the
# same initial parameters. Each point is the loss on one mini-batch, so the
# curves are noisy. Compare how fast each curve falls: the schedule peaks at
# three times Adam's constant rate, so after the short warmup the recipe
# takes larger steps, and near the end of training much smaller ones.

# %%
plt.figure(figsize=(6, 3.5))
plt.plot(adam_losses, label="adam, constant 1e-3")
plt.plot(recipe_losses, label="clip + adamw + warmup-cosine")
plt.xlabel("optimizer step")
plt.ylabel("training loss (per mini-batch)")
plt.title("Two optimizers, same model and data")
plt.legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Scaling to several devices
#
# PyTorch scales with `DistributedDataParallel`: one process per GPU and
# explicit gradient synchronization. JAX takes a different route. You describe
# **how each array is laid out across devices**, and the compiler works out
# the distributed program. The model code does not change.
#
# Three concepts:
#
# - a **mesh** names the axes of your device grid, for example 4 devices along
#   an axis called `"data"`;
# - a **sharding** says which array dimension is split along which mesh axis;
# - `jit` propagates shardings through the computation.
#
# The older `jax.pmap` API is in maintenance mode. New code uses sharding.

# %%
from jax.sharding import NamedSharding, PartitionSpec as P

mesh = jax.make_mesh((4,), ("data",), devices=jax.devices("cpu"))
print(mesh)

# Split the batch dimension across the "data" axis; replicate the parameters.
data_sharding = NamedSharding(mesh, P("data"))
replicated = NamedSharding(mesh, P())

x_sharded = jax.device_put(train_x[:128], data_sharding)
y_sharded = jax.device_put(train_y[:128], data_sharding)
params_replicated = jax.device_put(params, replicated)

print("batch:", x_sharded.shape, "->", x_sharded.sharding.spec)
jax.debug.visualize_array_sharding(x_sharded)

# %% [markdown]
# Each device holds a quarter of the batch. Now call the **same** `loss_fn`
# used above. Inside `jax.set_mesh`, `jit` compiles a program in which every
# device processes its own shard and the mean is combined across devices.

# %%
with jax.set_mesh(mesh):
    grad_fn = jax.jit(jax.grad(lambda p, x, y: loss_fn(p, x, y)[0]))
    sharded_grads = grad_fn(params_replicated, x_sharded, y_sharded)

single_device_grads = jax.grad(lambda p, x, y: loss_fn(p, x, y)[0])(
    params, train_x[:128], train_y[:128]
)
jax.tree.map(
    lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-5),
    sharded_grads,
    single_device_grads,
)
print("gradient sharding:", sharded_grads[0]["w"].sharding.spec)
print("sharded and single-device gradients match")

# %% [markdown]
# The gradient comes back replicated (spec `P(None, None)`): every device
# holds the full gradient, already averaged over the whole batch. A data-
# parallel training step is therefore the ordinary step, called with sharded
# inputs.

# %%
sharded_step = make_train_step(optimizer)
state = optimizer.init(params_replicated)
with jax.set_mesh(mesh):
    new_params, state, metrics = sharded_step(params_replicated, state, x_sharded, y_sharded)
print("loss on 4 devices:", float(metrics["loss"]))

# %% [markdown]
# Things to know before using this for real:
#
# - The batch size must be divisible by the number of devices on the axis.
# - On one GPU there is nothing to shard. Sharding matters on multi-GPU
#   machines and on TPUs, where a single accelerator exposes several cores.
#   The Kaggle TPU used later in the course has 8.
# - Splitting the **batch** is data parallelism. For models too large for one
#   device, you also shard the **parameters** along a second mesh axis. Tunix
#   does this for you: you will pass it a mesh and it handles the rest.
# - `jax.shard_map` exists for when you want to write the per-device code
#   yourself instead of letting the compiler decide.

# %% [markdown]
# ## Measuring performance
#
# Three habits cover most performance work in JAX.
#
# 1. Separate compile time from run time, and wait for results.
# 2. Check that you are not recompiling.
# 3. Look at where time goes across a whole step, data loading included.

# %%
step = make_train_step(optax.adam(1e-3))
state = optax.adam(1e-3).init(params)
batch_x, batch_y = train_x[:128], train_y[:128]

start = time.perf_counter()
jax.block_until_ready(step(params, state, batch_x, batch_y))
first_call = time.perf_counter() - start

start = time.perf_counter()
for _ in range(50):
    out = step(params, state, batch_x, batch_y)
jax.block_until_ready(out)
steady = (time.perf_counter() - start) / 50

print(f"first call (compile + run): {first_call * 1e3:8.1f} ms")
print(f"steady state per step:      {steady * 1e3:8.3f} ms")
print("compiled variants in cache:", step._cache_size())

# %% [markdown]
# The same two measurements on a log scale. The first call is dominated by
# compilation and is paid once. Every later call with the same shapes costs
# only the steady-state time, which is the number that determines how long
# training takes.

# %%
plt.figure(figsize=(6, 3.5))
plt.bar(["first call\n(compile + run)", "steady state\n(per step)"], [first_call * 1e3, steady * 1e3])
plt.yscale("log")
plt.ylabel("wall time (ms)")
plt.title("One training step: compile once, run many times")
plt.tight_layout()
plt.show()

# %% [markdown]
# `_cache_size()` counts how many times the function was compiled. If it grows
# during training, some input shape or dtype is changing. For a louder signal,
# set `jax.config.update("jax_log_compiles", True)` and every compilation is
# logged.

# %% [markdown]
# ## Common pitfalls
#
# - **Forgetting to reduce the loss.** Optax losses are per-example; `grad`
#   needs a scalar.
# - **Passing `params` to `update` only sometimes.** Transformations with
#   weight decay need it. Always pass it.
# - **Recreating the optimizer state.** Calling `optimizer.init` inside the
#   loop resets Adam's moments every step.
# - **Wrong order in `chain`.** Clipping goes before the optimizer; the
#   learning-rate scaling goes last.
# - **Mask or label tree with the wrong structure.** It must mirror the
#   parameter pytree exactly.
# - **A ragged final batch.** It recompiles the step, and with sharding it may
#   not divide evenly across devices.
# - **`jax_num_cpu_devices` set too late.** It only takes effect before the
#   first JAX operation.

# %% [markdown]
# ## Exercises
#
# 1. Train the MLP with `optax.sgd` with momentum, `optax.adam` and
#    `optax.adamw` under the same schedule and compare final test accuracy.
# 2. Build a "linear probe" optimizer with `multi_transform` that trains only
#    the last layer, and confirm the other layers do not move after 10 steps.
# 3. Write your own gradient transformation with
#    `optax.GradientTransformation(init_fn, update_fn)` that adds Gaussian
#    noise to the gradients, and chain it before Adam.
# 4. Rewrite the epoch loop so a whole epoch runs inside one `jax.lax.scan`
#    over pre-batched arrays of shape `(num_batches, batch_size, features)`.

# %% [markdown]
# ### Solutions

# %%
def train(optimizer, epochs=epochs, seed=0, losses=None):
    params = init_mlp(jax.random.key(0), [20, 64, 64, 4])
    state = optimizer.init(params)
    step = make_train_step(optimizer)
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        for x, y in batches(train_x, train_y, 128, rng):
            params, state, metrics = step(params, state, x, y)
            if losses is not None:                 # optional per-step record for plotting
                losses.append(float(metrics["loss"]))
    return params, float(eval_step(params, test_x, test_y)["accuracy"])


loss_curves = {}
for name, candidate in {
    "sgd+momentum": optax.sgd(schedule, momentum=0.9),
    "adam": optax.adam(schedule),
    "adamw": optax.adamw(schedule, weight_decay=1e-4),
}.items():
    loss_curves[name] = []
    print(f"{name:13s} test accuracy {train(candidate, losses=loss_curves[name])[1]:.3f}")

# Same initial parameters, same batch order (seed), same schedule: only the
# update rule differs between the curves. adamw is drawn dashed because a
# weight decay of 1e-4 can leave it very close to adam; the printed gap says
# how close.
adam_gap = np.max(np.abs(np.array(loss_curves["adam"]) - np.array(loss_curves["adamw"])))
print(f"largest adam vs adamw loss difference: {adam_gap:.1e}")

plt.figure(figsize=(6, 3.5))
for name, curve in loss_curves.items():
    plt.plot(curve, label=name, linestyle="--" if name == "adamw" else "-")
plt.xlabel("optimizer step")
plt.ylabel("training loss (per mini-batch)")
plt.title("Exercise 1: three optimizers, one schedule")
plt.legend()
plt.tight_layout()
plt.show()

# Exercise 2: linear probe.
probe_labels = [{"w": "frozen", "b": "frozen"} for _ in params[:-1]] + [{"w": "train", "b": "train"}]
probe = optax.multi_transform({"train": optax.adam(1e-2), "frozen": optax.set_to_zero()}, probe_labels)
start_params = init_mlp(jax.random.key(0), [20, 64, 64, 4])
probed, _ = train(probe, epochs=1)
assert all(bool(jnp.all(a["w"] == b["w"])) for a, b in zip(probed[:-1], start_params[:-1]))
assert bool(jnp.any(probed[-1]["w"] != start_params[-1]["w"]))


# Exercise 3: a custom gradient transformation.
def add_gradient_noise(stddev, seed=0):
    def init_fn(params):
        return jax.random.key(seed)

    def update_fn(updates, state, params=None):
        state, noise_key = jax.random.split(state)
        leaves, structure = jax.tree.flatten(updates)
        keys = jax.random.split(noise_key, len(leaves))
        noisy = [leaf + stddev * jax.random.normal(k, leaf.shape) for leaf, k in zip(leaves, keys)]
        return jax.tree.unflatten(structure, noisy), state

    return optax.GradientTransformation(init_fn, update_fn)


print(f"noisy adam    test accuracy {train(optax.chain(add_gradient_noise(1e-3), optax.adam(schedule)))[1]:.3f}")


# Exercise 4: one epoch as a single scan.
def make_epoch_fn(optimizer):
    @jax.jit
    def run_epoch(params, opt_state, xs, ys):
        def body(carry, batch):
            params, opt_state = carry
            (loss, _), grads = jax.value_and_grad(loss_fn, has_aux=True)(params, *batch)
            updates, opt_state = optimizer.update(grads, opt_state, params)
            return (optax.apply_updates(params, updates), opt_state), loss

        return jax.lax.scan(body, (params, opt_state), (xs, ys))

    return run_epoch


num_batches = len(train_x) // 128
xs = jnp.asarray(train_x[: num_batches * 128]).reshape(num_batches, 128, -1)
ys = jnp.asarray(train_y[: num_batches * 128]).reshape(num_batches, 128)
adam = optax.adam(1e-3)
scan_params = init_mlp(jax.random.key(0), [20, 64, 64, 4])
(scan_params, _), losses = make_epoch_fn(adam)(scan_params, adam.init(scan_params), xs, ys)
print(f"scan epoch: first loss {losses[0]:.3f}, last loss {losses[-1]:.3f}")
assert losses[-1] < losses[0]

# %% [markdown]
# ## References
#
# - [Optax: getting started](https://optax.readthedocs.io/en/latest/getting_started.html): the `init` / `update` / `apply_updates` loop on a small example.
# - [Optax: combining optimizers](https://optax.readthedocs.io/en/latest/api/combining_optimizers.html): reference for `chain` and `multi_transform`.
# - [Optax: optimizer schedules](https://optax.readthedocs.io/en/latest/api/optimizer_schedules.html): reference for `warmup_cosine_decay_schedule` and the other schedules.
# - [Optax: optimizer wrappers](https://optax.readthedocs.io/en/latest/api/optimizer_wrappers.html): reference for `MultiSteps` and masking.
# - [Optax: losses](https://optax.readthedocs.io/en/latest/api/losses.html): reference for `softmax_cross_entropy_with_integer_labels` and the rest.
# - [Distributed arrays and automatic parallelization](https://docs.jax.dev/en/latest/parallel.html): the official guide to meshes, `NamedSharding` and `shard_map`.
# - [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980): Kingma and Ba (2014).
# - [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101): Loshchilov and Hutter (2017), the AdamW paper.

# %% [markdown]
# **Next:** Part 2 starts with [07 · Flax NNX basics](../07_nnx_basics_mlp_mnist/07_nnx_basics_mlp_mnist.ipynb)
