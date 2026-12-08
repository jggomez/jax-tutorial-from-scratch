# %% [markdown]
# # 05 · Pytrees and state
#
# **Goal.** Understand pytrees, the data structure every JAX library uses for
# parameters and state, and use them to train a neural network written in
# pure JAX with explicit state.
#
# **Prerequisites.** Notebooks 01 to 04.
#
# **Runtime.** CPU.

# %%
import os
from dataclasses import dataclass, field
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

SMOKE = os.environ.get("SMOKE") == "1"
print("jax", jax.__version__)

# %% [markdown]
# ## What is a pytree
#
# A **pytree** is any nesting of Python containers (dicts, lists, tuples,
# `NamedTuple`s, `None`) whose **leaves** are arrays or scalars. JAX
# transformations accept pytrees anywhere they accept arrays: as arguments to
# `grad`, `jit`, `vmap`, and as carried state in `scan`.
#
# A PyTorch `state_dict` is a flat mapping from names to tensors. A pytree is
# the same idea without the flatness, and it is a plain value: you can build
# it, copy it and transform it without any module object.

# %%
tree = {
    "encoder": [
        {"w": jnp.ones((3, 4)), "b": jnp.zeros(4)},
        {"w": jnp.ones((4, 4)), "b": jnp.zeros(4)},
    ],
    "head": (jnp.ones((4, 2)), jnp.zeros(2)),
    "step": 0,
}

leaves = jax.tree.leaves(tree)
print("number of leaves:", len(leaves))
print("leaf shapes:", [jnp.shape(leaf) for leaf in leaves])
print("structure:", jax.tree.structure(tree))

# %% [markdown]
# ## The `jax.tree` toolbox
#
# | Function | Purpose |
# |---|---|
# | `jax.tree.map(f, tree, *rest)` | apply `f` to each leaf (or to matching leaves of several trees) |
# | `jax.tree.leaves(tree)` | list of leaves |
# | `jax.tree.flatten(tree)` / `unflatten` | leaves plus a structure descriptor, and back |
# | `jax.tree.reduce(f, tree)` | fold over leaves |
# | `jax.tree.map_with_path(f, tree)` | like `map`, with the path to each leaf |
#
# Older code uses `jax.tree_map` and `jax.tree_util.tree_map`. The top-level
# `jax.tree_map` aliases were removed; `jax.tree.map` is the current spelling.

# %%
arrays_only = {"encoder": tree["encoder"], "head": tree["head"]}

doubled = jax.tree.map(lambda leaf: leaf * 2.0, arrays_only)
shapes = jax.tree.map(jnp.shape, arrays_only)
parameter_count = sum(leaf.size for leaf in jax.tree.leaves(arrays_only))

print(shapes)
print("parameters:", parameter_count)

# Several trees with the same structure: the SGD update from notebook 02.
grads_like = jax.tree.map(jnp.ones_like, arrays_only)
updated = jax.tree.map(lambda p, g: p - 0.1 * g, arrays_only, grads_like)
print(updated["head"][1])

# %% [markdown]
# `flatten` and `unflatten` are useful when an algorithm needs a single flat
# vector, for example an optimizer from SciPy or a Hessian-vector product.

# %%
flat_leaves, structure = jax.tree.flatten(arrays_only)
rebuilt = jax.tree.unflatten(structure, [leaf + 1.0 for leaf in flat_leaves])
print(jax.tree.structure(rebuilt) == structure)

from jax.flatten_util import ravel_pytree

flat_vector, unravel = ravel_pytree(arrays_only)
print("flat vector:", flat_vector.shape, "-> restored leaves:", len(jax.tree.leaves(unravel(flat_vector))))

# %% [markdown]
# `map_with_path` lets you treat leaves differently by name, for example to
# apply weight decay to weights but not to biases.

# %%
def decay_weights_only(path, leaf):
    is_weight = any(getattr(key, "key", None) == "w" for key in path)
    return leaf * 0.9 if is_weight else leaf


decayed = jax.tree.map_with_path(decay_weights_only, {"layer": {"w": jnp.ones(2), "b": jnp.ones(2)}})
print(decayed)

# %% [markdown]
# ## Your own classes as pytrees
#
# Dicts become hard to read as a model grows. A `NamedTuple` is a pytree out
# of the box and gives you attribute access.

# %%
class LinearParams(NamedTuple):
    weight: jax.Array
    bias: jax.Array


layer = LinearParams(weight=jnp.ones((3, 2)), bias=jnp.zeros(2))
print(jax.tree.map(lambda leaf: leaf.shape, layer))

# %% [markdown]
# For a regular class, register it as a dataclass pytree and say which fields
# are data (leaves, seen by `grad`) and which are metadata (static
# configuration, part of the compilation cache key).

# %%
@jax.tree_util.register_dataclass
@dataclass
class Dense:
    weight: jax.Array
    bias: jax.Array
    activation: str = "relu"

    def __call__(self, x):
        y = x @ self.weight + self.bias
        return jax.nn.relu(y) if self.activation == "relu" else y


dense = Dense(weight=jnp.ones((3, 2)) * 0.1, bias=jnp.zeros(2))
print("leaves seen by JAX:", len(jax.tree.leaves(dense)))

# %% [markdown]
# That printed 3, which is a problem: the string `activation` is being treated
# as a leaf, and `jax.grad` or `jax.jit` would reject it as "not a valid JAX
# type". Mark configuration fields as static with dataclass metadata.

# %%
@jax.tree_util.register_dataclass
@dataclass
class DenseLayer:
    weight: jax.Array
    bias: jax.Array
    activation: str = field(default="relu", metadata=dict(static=True))

    def __call__(self, x):
        y = x @ self.weight + self.bias
        return jax.nn.relu(y) if self.activation == "relu" else y


dense = DenseLayer(weight=jnp.ones((3, 2)) * 0.1, bias=jnp.zeros(2))
print("leaves seen by JAX:", len(jax.tree.leaves(dense)))

# The object itself can now be differentiated and jitted.
grad_of_layer = jax.grad(lambda layer, x: layer(x).sum())(dense, jnp.ones(3))
print(type(grad_of_layer).__name__, grad_of_layer.weight.shape)

# %% [markdown]
# This "the model is a pytree" idea is exactly how Equinox works and, since
# version 0.11, how Flax NNX modules behave as well.

# %% [markdown]
# ## State without mutation
#
# Parameters are one kind of state. A model usually has more: optimizer
# moments, batch-norm running statistics, a step counter, a random key. In
# JAX all of it travels through the function explicitly.
#
# The pattern is to bundle everything that changes into one pytree and write
#
# ```python
# new_state, metrics = train_step(state, batch)
# ```

# %%
class TrainState(NamedTuple):
    params: list
    velocity: list        # momentum buffers, same structure as params
    step: jax.Array
    key: jax.Array


def init_mlp(key, sizes):
    keys = jax.random.split(key, len(sizes) - 1)
    return [
        {"w": jax.random.normal(k, (m, n)) * jnp.sqrt(2.0 / m), "b": jnp.zeros(n)}
        for k, m, n in zip(keys, sizes[:-1], sizes[1:])
    ]


def forward(params, x, key=None, dropout_rate=0.0):
    for index, layer in enumerate(params[:-1]):
        x = jax.nn.relu(x @ layer["w"] + layer["b"])
        if key is not None:
            keep = jax.random.bernoulli(jax.random.fold_in(key, index), 1.0 - dropout_rate, x.shape)
            x = jnp.where(keep, x / (1.0 - dropout_rate), 0.0)
    return x @ params[-1]["w"] + params[-1]["b"]


def cross_entropy(params, key, x, y, dropout_rate):
    logits = forward(params, x, key, dropout_rate)
    log_probs = jax.nn.log_softmax(logits)
    loss = -jnp.mean(jnp.take_along_axis(log_probs, y[:, None], axis=1))
    return loss, jnp.mean(jnp.argmax(logits, axis=1) == y)


@jax.jit
def train_step(state: TrainState, x, y, learning_rate=0.05, momentum=0.9, dropout_rate=0.1):
    key, dropout_key = jax.random.split(state.key)
    (loss, accuracy), grads = jax.value_and_grad(cross_entropy, has_aux=True)(
        state.params, dropout_key, x, y, dropout_rate
    )
    velocity = jax.tree.map(lambda v, g: momentum * v + g, state.velocity, grads)
    params = jax.tree.map(lambda p, v: p - learning_rate * v, state.params, velocity)
    new_state = TrainState(params=params, velocity=velocity, step=state.step + 1, key=key)
    return new_state, {"loss": loss, "accuracy": accuracy}


# %% [markdown]
# Everything that changes is in `TrainState`, and `train_step` is pure, so the
# whole step compiles. Now train it on a problem a linear model cannot solve.

# %%
def make_spirals(key, points_per_class=200, classes=3):
    keys = jax.random.split(key, classes)
    xs, ys = [], []
    for label in range(classes):
        radius = jnp.linspace(0.1, 1.0, points_per_class)
        angle = jnp.linspace(label * 4.0, (label + 1) * 4.0, points_per_class)
        angle = angle + jax.random.normal(keys[label], (points_per_class,)) * 0.2
        xs.append(jnp.stack([radius * jnp.sin(angle), radius * jnp.cos(angle)], axis=1))
        ys.append(jnp.full(points_per_class, label))
    return jnp.concatenate(xs), jnp.concatenate(ys)


data_key, init_key, train_key = jax.random.split(jax.random.key(0), 3)
features, labels = make_spirals(data_key)

# %% [markdown]
# The dataset: three interleaved spiral arms, one per class. No straight line
# separates them.

# %%
plt.figure(figsize=(4.5, 4.5))
for label in range(3):
    plt.scatter(*features[labels == label].T, s=8, label=f"class {label}")
plt.xlabel("feature 1")
plt.ylabel("feature 2")
plt.title("Spiral dataset")
plt.legend()
plt.axis("equal")
plt.tight_layout()
plt.show()

# %% [markdown]
# The model is an MLP stored as a list of dicts. The pytree tools from the
# first half of the notebook answer "where are the parameters?" directly:
# `jax.tree.leaves_with_path` yields every leaf with its path. The scale is
# logarithmic because the middle weight matrix holds most of the parameters.

# %%
params = init_mlp(init_key, [2, 64, 64, 3])

leaf_names = [jax.tree_util.keystr(path) for path, _ in jax.tree.leaves_with_path(params)]
leaf_sizes = [leaf.size for leaf in jax.tree.leaves(params)]
print(dict(zip(leaf_names, leaf_sizes)), "total", sum(leaf_sizes))

plt.figure(figsize=(6, 3.5))
plt.bar(leaf_names, leaf_sizes)
plt.yscale("log")
plt.xlabel("leaf path in the params pytree")
plt.ylabel("number of parameters")
plt.title("Parameters per leaf")
plt.tight_layout()
plt.show()

# %% [markdown]
# Now bundle the parameters with the rest of the state and train.

# %%
state = TrainState(
    params=params,
    velocity=jax.tree.map(jnp.zeros_like, params),
    step=jnp.array(0),
    key=train_key,
)

steps = 200 if SMOKE else 2000
loop_history = {"loss": [], "accuracy": []}
for _ in range(steps):
    state, metrics = train_step(state, features, labels)
    loop_history["loss"].append(float(metrics["loss"]))
    loop_history["accuracy"].append(float(metrics["accuracy"]))
    if state.step % (steps // 5) == 0:
        print(f"step {int(state.step):5d}  loss {metrics['loss']:.4f}  accuracy {metrics['accuracy']:.3f}")

_, eval_accuracy = cross_entropy(state.params, None, features, labels, 0.0)
print(f"accuracy without dropout: {eval_accuracy:.3f}")
assert eval_accuracy > (0.6 if SMOKE else 0.9)

# %% [markdown]
# On the left, the metrics recorded at every step. They are measured with
# dropout active, so the curves are a little noisy. On the right, the class
# the trained network predicts at each point of the plane (background) with
# the training data on top. The regions are curved: the network has learned
# boundaries a linear model cannot represent.

# %%
figure, (left, right) = plt.subplots(1, 2, figsize=(10, 4))

left.plot(loop_history["loss"], label="loss")
left.plot(loop_history["accuracy"], label="accuracy")
left.set_xlabel("training step")
left.set_ylabel("value")
left.set_title("Training metrics (with dropout)")
left.legend()

axis_values = jnp.linspace(-1.2, 1.2, 150)
grid_x, grid_y = jnp.meshgrid(axis_values, axis_values)
grid_points = jnp.stack([grid_x.ravel(), grid_y.ravel()], axis=1)
grid_classes = jnp.argmax(forward(state.params, grid_points), axis=1).reshape(grid_x.shape)
right.contourf(grid_x, grid_y, grid_classes, levels=[-0.5, 0.5, 1.5, 2.5],
               colors=["C0", "C1", "C2"], alpha=0.25)
for label in range(3):
    right.scatter(*features[labels == label].T, s=6, label=f"class {label}")
right.set_xlabel("feature 1")
right.set_ylabel("feature 2")
right.set_title(f"Predicted class regions after {steps} steps")
right.legend(loc="upper right", fontsize=8)

plt.tight_layout()
plt.show()

# %% [markdown]
# ## Running the whole loop on the device
#
# Since the state is a pytree and the step is pure, the training loop itself
# can be a `scan`. No Python runs between steps, which matters when each step
# is small. This is the trick behind very fast JAX reinforcement learning
# code.

# %%
@partial(jax.jit, static_argnames="num_steps")   # scan length must be known at trace time
def train_many(state, x, y, num_steps):
    def body(state, _):
        return train_step(state, x, y)

    return jax.lax.scan(body, state, None, length=num_steps)


fresh = TrainState(
    params=params,
    velocity=jax.tree.map(jnp.zeros_like, params),
    step=jnp.array(0),
    key=train_key,
)
final_state, history = train_many(fresh, features, labels, 100 if SMOKE else 1000)
print("steps taken:", int(final_state.step), " last loss:", float(history["loss"][-1]))

# %% [markdown]
# `history` is a pytree too: each metric was stacked along a new leading axis
# by `scan`.
#
# The scan started from the same parameters and the same key as the Python
# loop above, and it calls the same `train_step`. Its loss curve therefore
# lies on top of the first steps of the Python loop's curve. Moving the loop
# onto the device changed where it runs, not what it computes.

# %%
scan_steps = len(history["loss"])
loss_gap = np.max(np.abs(np.asarray(history["loss"]) - np.array(loop_history["loss"][:scan_steps])))
print(f"largest loss difference between the two loops over {scan_steps} steps: {loss_gap:.1e}")

plt.figure(figsize=(6, 3.5))
plt.plot(loop_history["loss"][:scan_steps], linewidth=4, alpha=0.4, label="Python loop")
plt.plot(history["loss"], linewidth=1.2, label="lax.scan")
plt.xlabel("training step")
plt.ylabel("cross-entropy loss")
plt.title("Same training run, two ways to loop")
plt.legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Saving a pytree
#
# Because parameters are plain nested containers of arrays, a checkpoint is
# just those arrays written to disk. Here is the minimal version; notebook 08
# uses Orbax, which adds versioning, async writes and partial restore.

# %%
import tempfile

leaves, structure = jax.tree.flatten(final_state.params)
with tempfile.TemporaryDirectory() as directory:
    path = os.path.join(directory, "params.npz")
    np.savez(path, *[np.asarray(leaf) for leaf in leaves])
    with np.load(path) as stored:
        restored = jax.tree.unflatten(structure, [jnp.asarray(stored[name]) for name in stored.files])

jax.tree.map(np.testing.assert_array_equal, restored, final_state.params)
print("checkpoint round trip ok")

# %% [markdown]
# ## Common pitfalls
#
# - **Mismatched structures in `tree.map`.** All trees must have identical
#   structure; a list where a tuple is expected is an error.
# - **Non-array leaves.** Strings and other objects in a pytree break `grad`
#   and `jit`. Mark them static or keep them out of the tree.
# - **Changing structure inside `scan` or `cond`.** The carried pytree must
#   keep the same structure, shapes and dtypes.
# - **`None` is an empty subtree, not a leaf.** `tree.map` skips it.
# - **Mutating a dict in place inside a jitted function.** Build and return a
#   new one.
# - **Forgetting to return the new key.** If `TrainState.key` is not updated,
#   every step uses the same dropout mask.

# %% [markdown]
# ## Exercises
#
# 1. Write `global_norm(tree)` and `clip_by_global_norm(tree, max_norm)` using
#    `jax.tree` functions only.
# 2. Write `count_parameters(tree)` that returns a dict mapping each top-level
#    key to its parameter count.
# 3. Add L2 weight decay to `train_step` that applies to `"w"` leaves but not
#    `"b"` leaves.
# 4. Extend `TrainState` with an exponential moving average of the parameters
#    and update it in `train_step`. Evaluate with the averaged parameters.

# %% [markdown]
# ### Solutions

# %%
def global_norm(tree):
    return jnp.sqrt(sum(jnp.sum(leaf**2) for leaf in jax.tree.leaves(tree)))


def clip_by_global_norm(tree, max_norm):
    scale = jnp.minimum(1.0, max_norm / (global_norm(tree) + 1e-9))
    return jax.tree.map(lambda leaf: leaf * scale, tree)


clipped = clip_by_global_norm(state.params, 1.0)
assert global_norm(clipped) <= 1.0 + 1e-4


def count_parameters(tree):
    return {name: sum(leaf.size for leaf in jax.tree.leaves(sub)) for name, sub in tree.items()}


print(count_parameters(arrays_only))


def weight_decay_grads(params, grads, decay=1e-4):
    return [
        {"w": g["w"] + decay * p["w"], "b": g["b"]} for p, g in zip(params, grads)
    ]


class EmaState(NamedTuple):
    train: TrainState
    ema_params: list


@jax.jit
def ema_step(state: EmaState, x, y, decay=0.99):
    train, metrics = train_step(state.train, x, y)
    ema = jax.tree.map(lambda e, p: decay * e + (1.0 - decay) * p, state.ema_params, train.params)
    return EmaState(train=train, ema_params=ema), metrics


ema_state = EmaState(train=fresh, ema_params=params)
for _ in range(50 if SMOKE else 500):
    ema_state, _ = ema_step(ema_state, features, labels)
print("EMA accuracy:", cross_entropy(ema_state.ema_params, None, features, labels, 0.0)[1])

# %% [markdown]
# ## References
#
# - [Pytrees](https://docs.jax.dev/en/latest/pytrees.html): the official guide, including custom node registration and common gotchas.
# - [jax.tree module](https://docs.jax.dev/en/latest/jax.tree.html): reference for `map`, `leaves`, `flatten`, `unflatten`, `reduce` and `map_with_path`.
# - [jax.tree_util.register_dataclass](https://docs.jax.dev/en/latest/_autosummary/jax.tree_util.register_dataclass.html): reference for data fields versus static metadata fields.
# - [jax.flatten_util.ravel_pytree](https://docs.jax.dev/en/latest/_autosummary/jax.flatten_util.ravel_pytree.html): reference for flattening a pytree into one vector.
# - [Stateful computations](https://docs.jax.dev/en/latest/stateful-computations.html): the official tutorial on carrying state through pure functions.
# - [jax.lax.scan](https://docs.jax.dev/en/latest/_autosummary/jax.lax.scan.html): reference for the loop used by `train_many`.
# - [Equinox: neural networks in JAX via callable PyTrees and filtered transformations](https://arxiv.org/abs/2111.00254): Kidger and Garcia (2021), the "model is a pytree" design.

# %% [markdown]
# **Next:** [06 · Optax and scaling up](../06_optax_and_scaling/06_optax_and_scaling.ipynb)
