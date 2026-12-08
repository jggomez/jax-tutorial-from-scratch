# %% [markdown]
# # 07 · Flax NNX basics: an MLP on MNIST
#
# **Goal.** Learn the Flax NNX workflow end to end on the simplest possible
# problem: define a module, train it, evaluate it, save it. Every later
# notebook, and Tunix itself, uses these same pieces.
#
# **Prerequisites.** Part 1 (notebooks 01 to 06).
#
# **Runtime.** CPU or T4. Trains in under a minute.

# %% [markdown]
# ## Setup
#
# This course uses the current NNX API, which changed in Flax 0.11 and 0.12.
# The cell below upgrades Flax if the runtime ships an older version.

# %%
import importlib.metadata as metadata
import os
import subprocess
import sys

from packaging.version import Version

if Version(metadata.version("flax")) < Version("0.12.5"):
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-U", "flax>=0.12.5", "optax", "datasets"])
    print("Flax was upgraded. Restart the runtime (Runtime > Restart session) and run this cell again.")

# %%
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import optax
from flax import nnx

SMOKE = os.environ.get("SMOKE") == "1"
print("jax", jax.__version__, "| flax", metadata.version("flax"), "| optax", optax.__version__)
print("devices", jax.devices())

# %% [markdown]
# ## Why NNX
#
# Part 1 kept parameters in dicts and threaded every piece of state by hand.
# That is the foundation, but it gets verbose for real models. Flax NNX gives
# you back a familiar object-oriented API:
#
# - a model is a Python object with layers as attributes, like `torch.nn.Module`;
# - layers hold their own parameters;
# - you call `optimizer.update(model, grads)` and the model changes.
#
# Underneath, NNX converts the object to a pytree, runs a pure JAX function,
# and writes the results back. You get PyTorch ergonomics and JAX
# transformations together.
#
# | PyTorch | Flax NNX |
# |---|---|
# | `class Net(torch.nn.Module)` | `class Net(nnx.Module)` |
# | `nn.Linear(784, 128)` | `nnx.Linear(784, 128, rngs=rngs)` |
# | `forward(self, x)` | `__call__(self, x)` |
# | `torch.optim.Adam(model.parameters())` | `nnx.Optimizer(model, optax.adam(...), wrt=nnx.Param)` |
# | `loss.backward(); opt.step(); opt.zero_grad()` | `grads = nnx.grad(loss_fn)(model, ...); optimizer.update(model, grads)` |
# | `model.train()` / `model.eval()` | `nnx.view(model, deterministic=False)` / `nnx.view(model, deterministic=True)` |
# | `torch.compile` | `@nnx.jit` |
# | `model.state_dict()` | `nnx.state(model)` |
#
# Two differences to notice straight away: layers take their **input size**
# explicitly (shapes are never inferred lazily), and creating a layer needs an
# `rngs` argument, because parameter initialization is random and JAX has no
# global generator.

# %% [markdown]
# ## Defining a module

# %%
class MLP(nnx.Module):
    def __init__(self, in_features, hidden, classes, *, dropout_rate=0.1, rngs: nnx.Rngs):
        self.linear1 = nnx.Linear(in_features, hidden, rngs=rngs)
        self.linear2 = nnx.Linear(hidden, hidden, rngs=rngs)
        self.out = nnx.Linear(hidden, classes, rngs=rngs)
        self.dropout = nnx.Dropout(dropout_rate)

    def __call__(self, x, rngs: nnx.Rngs | None = None):
        x = x.reshape(x.shape[0], -1)
        x = self.dropout(nnx.relu(self.linear1(x)), rngs=rngs)
        x = self.dropout(nnx.relu(self.linear2(x)), rngs=rngs)
        return self.out(x)


model = MLP(784, 256, 10, rngs=nnx.Rngs(0))
print(model(jnp.zeros((2, 28, 28)), rngs=nnx.Rngs(1)).shape)

# A new module is in training mode: dropout is active and needs keys.
try:
    model(jnp.zeros((2, 28, 28)))
except ValueError as error:
    print("ValueError:", error)

# %% [markdown]
# `nnx.Rngs(0)` is a small object that hands out fresh keys: each layer that
# asks for randomness gets a different one. It is the `key, subkey = split(key)`
# idiom from notebook 04, packaged.
#
# ### Looking inside
#
# Parameters are `nnx.Param` objects. Index with `[...]` to get the array.

# %%
print(type(model.linear1.kernel).__name__, model.linear1.kernel.shape)
print(model.linear1.bias[...][:5])

params = nnx.state(model, nnx.Param)
print("parameter count:", sum(leaf.size for leaf in jax.tree.leaves(params)))
print(jax.tree.map(jnp.shape, nnx.to_pure_dict(params)))

# %% [markdown]
# `nnx.state(model, nnx.Param)` extracts the trainable parameters as a pytree,
# and `nnx.to_pure_dict` turns that into the plain nested dict from Part 1.
# The object-oriented view and the functional view are the same data.
#
# `nnx.Param` is one kind of `nnx.Variable`. Others exist for state that is
# not trained by gradients, such as `nnx.BatchStat` for batch-norm statistics
# (notebook 08). The optimizer is told which kind to update with `wrt=`.

# %% [markdown]
# ## Data
#
# MNIST from the Hugging Face Hub, converted once to NumPy arrays. The loader
# is the small generator from notebook 06.

# %%
from datasets import load_dataset


def load_mnist(split, limit=None):
    dataset = load_dataset("ylecun/mnist", split=split).with_format("numpy")
    data = dataset[:]                       # materialize every row as NumPy arrays
    images = data["image"].astype(np.float32) / 255.0
    labels = data["label"].astype(np.int32)
    return (images[:limit], labels[:limit]) if limit else (images, labels)


train_images, train_labels = load_mnist("train", 4096 if SMOKE else None)
test_images, test_labels = load_mnist("test", 1024 if SMOKE else None)
print(train_images.shape, train_labels.shape, test_images.shape)


def batches(images, labels, batch_size, rng=None):
    order = rng.permutation(len(images)) if rng is not None else np.arange(len(images))
    for start in range(0, len(images) - batch_size + 1, batch_size):
        index = order[start : start + batch_size]
        yield images[index], labels[index]


# %% [markdown]
# Look at the data before training on it. Each image is a 28 x 28 array of
# values between 0 and 1; the title is its label.

# %%
figure, axes = plt.subplots(2, 8, figsize=(8, 3))
for axis, image, label in zip(axes.flat, train_images, train_labels):
    axis.imshow(image, cmap="gray", vmin=0.0, vmax=1.0)
    axis.set_title(int(label), fontsize=10)
    axis.axis("off")
figure.suptitle("MNIST training samples and their labels")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Optimizer and metrics

# %%
optimizer = nnx.Optimizer(model, optax.adamw(1e-3), wrt=nnx.Param)
metrics = nnx.MultiMetric(
    loss=nnx.metrics.Average("loss"),
    accuracy=nnx.metrics.Accuracy(),
)

# %% [markdown]
# `nnx.Optimizer` wraps any Optax optimizer and stores its state. Everything
# from notebook 06 (`chain`, schedules, `multi_transform`) plugs in here
# unchanged.
#
# `wrt=nnx.Param` is required: it names the variables the optimizer owns
# state for. Older tutorials omit it and call `optimizer.update(grads)`; both
# fail on current Flax.

# %% [markdown]
# ## The training step

# %%
def loss_fn(model, images, labels, rngs=None):
    logits = model(images, rngs)
    loss = optax.softmax_cross_entropy_with_integer_labels(logits, labels).mean()
    return loss, logits


@nnx.jit
def train_step(model, optimizer, metrics, rngs, images, labels):
    grad_fn = nnx.value_and_grad(loss_fn, has_aux=True)
    (loss, logits), grads = grad_fn(model, images, labels, rngs)
    optimizer.update(model, grads)
    metrics.update(loss=loss, logits=logits, labels=labels)


@nnx.jit
def eval_step(model, metrics, images, labels):
    loss, logits = loss_fn(model, images, labels)
    metrics.update(loss=loss, logits=logits, labels=labels)


# %% [markdown]
# Compare this with the pure JAX step from notebook 06:
#
# - `nnx.value_and_grad` differentiates with respect to the **model object**
#   (its `nnx.Param` variables) and returns gradients as a matching pytree.
# - `optimizer.update(model, grads)` updates the model **in place**. Nothing
#   is returned.
# - `nnx.jit` is `jax.jit` extended to understand NNX objects. It tracks the
#   in-place changes to `model`, `optimizer`, `metrics` and `rngs` and applies
#   them to the real objects after the compiled call.
#
# The `nnx.*` transformations (`nnx.jit`, `nnx.grad`, `nnx.vmap`, `nnx.scan`)
# are the ones to use on functions that take NNX objects. Plain `jax.jit`
# would not propagate the updates.

# %% [markdown]
# ## Train and eval modes
#
# Dropout must be active in training and off in evaluation. `nnx.view` returns
# a **view** of the model with the mode attributes set. Both views share the
# same parameters, so training through one is visible through the other.

# %%
train_model = nnx.view(model, deterministic=False)
eval_model = nnx.view(model, deterministic=True)

print("shared parameters:", train_model.linear1.kernel is eval_model.linear1.kernel)

# %% [markdown]
# ## The loop

# %%
rngs = nnx.Rngs(1)                # keys for dropout
shuffle = np.random.default_rng(0)
epochs = 1 if SMOKE else 5
history = {"train loss": [], "test loss": [], "train accuracy": [], "test accuracy": []}

for epoch in range(epochs):
    for images, labels in batches(train_images, train_labels, 128, shuffle):
        train_step(train_model, optimizer, metrics, rngs, images, labels)
    train_result = metrics.compute()
    metrics.reset()

    for images, labels in batches(test_images, test_labels, 256):
        eval_step(eval_model, metrics, images, labels)
    test_result = metrics.compute()
    metrics.reset()

    for split, result in (("train", train_result), ("test", test_result)):
        history[f"{split} loss"].append(float(result["loss"]))
        history[f"{split} accuracy"].append(float(result["accuracy"]))

    print(
        f"epoch {epoch}  train loss {train_result['loss']:.4f}  "
        f"train acc {train_result['accuracy']:.4f}  test acc {test_result['accuracy']:.4f}"
    )

assert test_result["accuracy"] > (0.8 if SMOKE else 0.97)

# %% [markdown]
# `rngs` is passed into the step and advanced inside it, so every step gets a
# new dropout mask. Evaluation passes no `rngs` and uses the deterministic
# view.
#
# The loop stored the metrics of every epoch in `history`. Plot them: the loss
# on the left, the accuracy on the right, one point per epoch.

# %%
epoch_numbers = np.arange(1, epochs + 1)
figure, (loss_axis, accuracy_axis) = plt.subplots(1, 2, figsize=(9, 3.5))
for split in ("train", "test"):
    loss_axis.plot(epoch_numbers, history[f"{split} loss"], marker="o", label=split)
    accuracy_axis.plot(epoch_numbers, history[f"{split} accuracy"], marker="o", label=split)
loss_axis.set(xlabel="epoch", ylabel="cross-entropy loss", title="Loss per epoch")
accuracy_axis.set(xlabel="epoch", ylabel="accuracy", title="Accuracy per epoch")
for axis in (loss_axis, accuracy_axis):
    axis.set_xticks(epoch_numbers)
    axis.legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# Two things to look for. The gap between the train and test curves tells you
# about overfitting. And the train numbers are measured with dropout on and
# averaged while the weights were still changing during the epoch, while the
# test numbers use the weights at the end of the epoch with dropout off, so
# the test curve can sit above the train curve in accuracy.

# %% [markdown]
# ## Predicting

# %%
@nnx.jit
def predict(model, images):
    return jnp.argmax(model(images), axis=-1)


sample_images, sample_labels = test_images[:10], test_labels[:10]
print("predicted:", predict(eval_model, sample_images))
print("actual:   ", sample_labels)

# %% [markdown]
# The mistakes are more informative than the hits. The grid below shows test
# digits the model gets right in the top row and digits it gets wrong in the
# bottom row, with the title `predicted (actual)`.

# %%
grid_images, grid_labels = test_images[:1024], test_labels[:1024]
grid_predicted = np.asarray(predict(eval_model, grid_images))
is_wrong = grid_predicted != grid_labels
print(f"wrong on {int(is_wrong.sum())} of the first {len(grid_labels)} test images")

figure, axes = plt.subplots(2, 8, figsize=(8, 2.8))
for row, (indices, colour) in enumerate(((np.flatnonzero(~is_wrong), "green"), (np.flatnonzero(is_wrong), "red"))):
    for column, axis in enumerate(axes[row]):
        axis.axis("off")
        if column < len(indices):                 # there may be fewer than 8 mistakes
            index = indices[column]
            axis.imshow(grid_images[index], cmap="gray", vmin=0.0, vmax=1.0)
            axis.set_title(f"{grid_predicted[index]} ({grid_labels[index]})", color=colour, fontsize=10)
figure.suptitle("Top: correct predictions. Bottom: mistakes. Title: predicted (actual)", fontsize=10)
plt.tight_layout()
plt.show()

# %% [markdown]
# Check the bottom row for digits you would also hesitate on, and for pairs
# that repeat (exercise 3 counts them with a confusion matrix).

# %% [markdown]
# ## Saving and restoring
#
# A checkpoint is the model state as a plain dict of arrays. To restore, build
# the model with the same architecture and load the dict into it.

# %%
import tempfile

state = nnx.to_pure_dict(nnx.state(model))
flat, structure = jax.tree.flatten(state)

with tempfile.TemporaryDirectory() as directory:
    path = os.path.join(directory, "mlp.npz")
    np.savez(path, *[np.asarray(leaf) for leaf in flat])

    restored_model = MLP(784, 256, 10, rngs=nnx.Rngs(123))   # different random init
    with np.load(path) as stored:
        restored_state = jax.tree.unflatten(structure, [jnp.asarray(stored[k]) for k in stored.files])
    target = nnx.state(restored_model)
    nnx.replace_by_pure_dict(target, restored_state)
    nnx.update(restored_model, target)

restored_eval = nnx.view(restored_model, deterministic=True)
np.testing.assert_array_equal(predict(restored_eval, sample_images), predict(eval_model, sample_images))
print("restored model reproduces the predictions")

# %% [markdown]
# Notebook 08 does this with Orbax, the checkpointing library used across the
# JAX ecosystem and by Tunix.

# %% [markdown]
# ## Under the hood: the functional bridge
#
# `nnx.split` separates a module into a static **graph definition** and a
# **state** pytree; `nnx.merge` puts them back together. This is what
# `nnx.jit` does around your function, and it is how you hand an NNX model to
# a library that expects pure JAX.

# %%
graphdef, state = nnx.split(eval_model)


@jax.jit
def pure_forward(state, images):
    model = nnx.merge(graphdef, state)
    return model(images)


np.testing.assert_allclose(pure_forward(state, sample_images), eval_model(sample_images), rtol=1e-5)
print("pure function over (graphdef, state) matches the module call")

# %% [markdown]
# Modules are also pytrees themselves, so `jax.tree.map` works directly on a
# model:

# %%
print("leaves in the model pytree:", len(jax.tree.leaves(model)))

# %% [markdown]
# ## Common pitfalls
#
# - **`TypeError: Optimizer.__init__() missing 'wrt'`.** Pass `wrt=nnx.Param`.
# - **`optimizer.update(grads)`.** The current signature is
#   `optimizer.update(model, grads)`.
# - **Using `jax.jit` on a function that mutates a module.** Use `nnx.jit`.
# - **Dropout that never changes, or an error about a missing key.** Pass
#   `rngs` to the model in training and use the `deterministic=False` view.
# - **Evaluating with dropout on.** Use the `deterministic=True` view.
# - **Keeping layers in a plain Python list.** Use `nnx.List([...])`, or the
#   layers are not registered (notebook 08 shows this).
# - **Forgetting `metrics.reset()`.** Metrics accumulate across epochs.
# - **Following an old tutorial.** Anything using `flax.linen`, `model.init`,
#   `model.apply` or `TrainState` is the previous API.

# %% [markdown]
# ## Exercises
#
# 1. Add a learning-rate schedule (warmup plus cosine decay) and gradient
#    clipping to the optimizer using `optax.chain`.
# 2. Write a `Block` module (linear, activation, dropout) and rebuild the MLP
#    from a configurable number of blocks. Store them in an `nnx.List`.
# 3. Compute a confusion matrix on the test set with a jitted function.
# 4. Freeze `linear1` using `optax.multi_transform` and verify after one epoch
#    that its kernel did not change.

# %% [markdown]
# ### Solutions

# %%
class Block(nnx.Module):
    def __init__(self, in_features, out_features, dropout_rate, *, rngs: nnx.Rngs):
        self.linear = nnx.Linear(in_features, out_features, rngs=rngs)
        self.dropout = nnx.Dropout(dropout_rate)

    def __call__(self, x, rngs=None):
        return self.dropout(nnx.relu(self.linear(x)), rngs=rngs)


class DeepMLP(nnx.Module):
    def __init__(self, in_features, hidden, classes, depth, *, dropout_rate=0.1, rngs: nnx.Rngs):
        sizes = [in_features] + [hidden] * depth
        self.blocks = nnx.List(
            [Block(m, n, dropout_rate, rngs=rngs) for m, n in zip(sizes[:-1], sizes[1:])]
        )
        self.out = nnx.Linear(hidden, classes, rngs=rngs)

    def __call__(self, x, rngs=None):
        x = x.reshape(x.shape[0], -1)
        for block in self.blocks:
            x = block(x, rngs)
        return self.out(x)


deep = DeepMLP(784, 128, 10, depth=3, rngs=nnx.Rngs(0))
steps_per_epoch = len(train_images) // 128
schedule = optax.warmup_cosine_decay_schedule(0.0, 2e-3, steps_per_epoch // 10 + 1, steps_per_epoch)
deep_optimizer = nnx.Optimizer(
    deep, optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(schedule)), wrt=nnx.Param
)
deep_train = nnx.view(deep, deterministic=False)
for images, labels in batches(train_images, train_labels, 128, shuffle):
    train_step(deep_train, deep_optimizer, metrics, rngs, images, labels)
print("deep MLP after one epoch:", {k: round(float(v), 4) for k, v in metrics.compute().items()})
metrics.reset()


@nnx.jit
def confusion_matrix(model, images, labels):
    predicted = jnp.argmax(model(images), axis=-1)
    return jnp.zeros((10, 10), jnp.int32).at[labels, predicted].add(1)


matrix = confusion_matrix(eval_model, test_images[:1024], test_labels[:1024])
print("confusion matrix diagonal:", jnp.diag(matrix))

# Exercise 4: freeze linear1.
frozen_model = MLP(784, 256, 10, rngs=nnx.Rngs(0))

def label_parameters(params):
    """Label every parameter by its path. Optax calls this with the optimizer's own tree."""
    return jax.tree.map_with_path(
        lambda path, _: "frozen" if "linear1" in jax.tree_util.keystr(path) else "train", params
    )


frozen_optimizer = nnx.Optimizer(
    frozen_model,
    optax.multi_transform({"train": optax.adam(1e-3), "frozen": optax.set_to_zero()}, label_parameters),
    wrt=nnx.Param,
)
kernel_before = np.asarray(frozen_model.linear1.kernel[...])
out_before = np.asarray(frozen_model.out.kernel[...])
frozen_train = nnx.view(frozen_model, deterministic=False)
for images, labels in list(batches(train_images, train_labels, 128, shuffle))[:20]:
    train_step(frozen_train, frozen_optimizer, metrics, rngs, images, labels)
metrics.reset()
np.testing.assert_array_equal(kernel_before, frozen_model.linear1.kernel[...])
assert not np.array_equal(out_before, frozen_model.out.kernel[...])
print("linear1 stayed frozen while the output layer trained")

# %% [markdown]
# ## References
#
# - [Flax basics](https://flax.readthedocs.io/en/latest/nnx_basics.html): the official introduction to modules, state and transformations in NNX.
# - [Flax MNIST tutorial](https://flax.readthedocs.io/en/latest/mnist_tutorial.html): the same workflow on a CNN, from the Flax team.
# - [Flax guide: Model Views](https://flax.readthedocs.io/en/latest/guides/view.html): how `nnx.view` sets train and eval modes.
# - [`nnx.Optimizer`](https://flax.readthedocs.io/en/latest/api_reference/flax.nnx/training/optimizer.html) and [`nnx.metrics`](https://flax.readthedocs.io/en/latest/api_reference/flax.nnx/training/metrics.html): API reference for the optimizer wrapper and the metric objects.
# - [Optax documentation](https://optax.readthedocs.io/en/latest/): optimizers, schedules and losses.
# - [Dropout: A Simple Way to Prevent Neural Networks from Overfitting](https://jmlr.org/papers/v15/srivastava14a.html): Srivastava et al., 2014.
# - [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101): Loshchilov and Hutter, the AdamW paper.
# - [MNIST on the Hugging Face Hub](https://huggingface.co/datasets/ylecun/mnist): the dataset card for the data loaded here.

# %% [markdown]
# **Next:** [08 · A CNN training pipeline](../08_cnn_cifar10_pipeline/08_cnn_cifar10_pipeline.ipynb)
