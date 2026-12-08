# %% [markdown]
# # 08 · A CNN training pipeline: CIFAR-10 with Grain and Orbax
#
# **Goal.** Build the pieces of a real training pipeline around a
# convolutional network: batch normalization, an input pipeline with
# augmentation (Grain), a learning-rate schedule, checkpointing and resuming
# (Orbax), and model inspection.
#
# **Prerequisites.** Notebook 07.
#
# **Runtime.** T4 GPU. About 5 minutes for the full run. It also runs on CPU,
# slowly.

# %%
import importlib.metadata as metadata
import os
import subprocess
import sys

from packaging.version import Version

if Version(metadata.version("flax")) < Version("0.12.5"):
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-U", "flax>=0.12.5", "optax"])
    print("Flax was upgraded. Restart the runtime (Runtime > Restart session) and run this cell again.")

for package in ("grain", "orbax-checkpoint", "datasets"):
    try:
        metadata.version(package)
    except metadata.PackageNotFoundError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", package])

# %%
import tempfile
import time

import grain
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import optax
import orbax.checkpoint as ocp
from flax import nnx

SMOKE = os.environ.get("SMOKE") == "1"
print("jax", jax.__version__, "| flax", metadata.version("flax"), "| grain", metadata.version("grain"),
      "| orbax", metadata.version("orbax-checkpoint"))
print("devices", jax.devices())

# %% [markdown]
# ## The model: a small ResNet
#
# Three things are new compared with the MLP.
#
# **Channels-last.** JAX and Flax use `NHWC` image layout, the same as Keras.
# PyTorch uses `NCHW`. Images are `(batch, height, width, channels)`.
#
# **Batch normalization has non-trainable state.** The running mean and
# variance are `nnx.BatchStat` variables, not `nnx.Param`. The optimizer
# (`wrt=nnx.Param`) ignores them; they are updated by the forward pass.
#
# The running averages use `momentum=0.9`, the equivalent of PyTorch's default
# `momentum=0.1` (the two libraries define it as opposite weights). Flax's own
# default is 0.99, which needs many more steps to warm up.
#
# **Lists of layers need `nnx.List`.** Since Flax 0.12 a plain Python list
# assigned to an attribute raises an error, because layers hidden in a list
# would silently be skipped by the optimizer.

# %%
class ResidualBlock(nnx.Module):
    def __init__(self, in_channels, out_channels, stride, *, rngs: nnx.Rngs):
        self.conv1 = nnx.Conv(in_channels, out_channels, (3, 3), strides=stride, use_bias=False, rngs=rngs)
        self.norm1 = nnx.BatchNorm(out_channels, momentum=0.9, rngs=rngs)
        self.conv2 = nnx.Conv(out_channels, out_channels, (3, 3), use_bias=False, rngs=rngs)
        self.norm2 = nnx.BatchNorm(out_channels, momentum=0.9, rngs=rngs)
        self.needs_projection = stride != 1 or in_channels != out_channels
        if self.needs_projection:
            self.shortcut = nnx.Conv(in_channels, out_channels, (1, 1), strides=stride, use_bias=False, rngs=rngs)
            self.shortcut_norm = nnx.BatchNorm(out_channels, momentum=0.9, rngs=rngs)

    def __call__(self, x):
        residual = x
        x = nnx.relu(self.norm1(self.conv1(x)))
        x = self.norm2(self.conv2(x))
        if self.needs_projection:
            residual = self.shortcut_norm(self.shortcut(residual))
        return nnx.relu(x + residual)


class SmallResNet(nnx.Module):
    def __init__(self, classes=10, widths=(32, 64, 128), *, dropout_rate=0.1, rngs: nnx.Rngs):
        self.stem = nnx.Conv(3, widths[0], (3, 3), use_bias=False, rngs=rngs)
        self.stem_norm = nnx.BatchNorm(widths[0], momentum=0.9, rngs=rngs)
        blocks, channels = [], widths[0]
        for index, width in enumerate(widths):
            blocks.append(ResidualBlock(channels, width, stride=1 if index == 0 else 2, rngs=rngs))
            blocks.append(ResidualBlock(width, width, stride=1, rngs=rngs))
            channels = width
        self.blocks = nnx.List(blocks)
        self.dropout = nnx.Dropout(dropout_rate)
        self.head = nnx.Linear(channels, classes, rngs=rngs)

    def __call__(self, x, rngs=None):
        x = nnx.relu(self.stem_norm(self.stem(x)))
        for block in self.blocks:
            x = block(x)
        x = x.mean(axis=(1, 2))                      # global average pooling
        return self.head(self.dropout(x, rngs=rngs))


model = SmallResNet(rngs=nnx.Rngs(0))

# %% [markdown]
# What happens with a plain list:

# %%
class Broken(nnx.Module):
    def __init__(self, rngs):
        self.layers = [nnx.Linear(4, 4, rngs=rngs) for _ in range(2)]


try:
    Broken(nnx.Rngs(0))
except Exception as error:   # noqa: BLE001 - show whatever Flax raises
    print(type(error).__name__ + ":", str(error).splitlines()[0][:200])

# %% [markdown]
# ### Inspecting the model
#
# Count variables by kind. `nnx.state(model, Kind)` filters by variable type.

# %%
def count(tree):
    return sum(leaf.size for leaf in jax.tree.leaves(tree))


print(f"trainable parameters (nnx.Param):     {count(nnx.state(model, nnx.Param)):,}")
print(f"batch statistics     (nnx.BatchStat): {count(nnx.state(model, nnx.BatchStat)):,}")

# %% [markdown]
# For an interactive, collapsible view of the whole module tree with shapes,
# use `nnx.display(model)`, which renders with Treescope in a notebook.

# %%
if not SMOKE:
    nnx.display(model.blocks[0])

# %% [markdown]
# ## Data with Grain
#
# Grain is the data-loading library of the JAX ecosystem. It has no
# TensorFlow dependency and works on any object with `__len__` and
# `__getitem__`, which makes it close in spirit to a PyTorch `Dataset`.
#
# | PyTorch | Grain |
# |---|---|
# | `Dataset` with `__getitem__` | any random-access source |
# | `DataLoader(shuffle=True)` | `MapDataset.source(src).shuffle(seed)` |
# | transform in `__getitem__` | `.map(fn)` or `.random_map(fn)` |
# | `batch_size=...` | `.batch(n, drop_remainder=True)` |
# | `num_workers=...` | `.to_iter_dataset().mp_prefetch(...)` |
#
# A `MapDataset` is a lazy, indexable chain of transformations. Because it is
# deterministic given the seed, a run can be resumed at an exact position.

# %%
from datasets import load_dataset

CIFAR_MEAN = np.array([0.4914, 0.4822, 0.4465], np.float32)
CIFAR_STD = np.array([0.2470, 0.2435, 0.2616], np.float32)


def load_cifar(split, limit=None):
    selection = f"{split}[:{limit}]" if limit else split
    data = load_dataset("uoft-cs/cifar10", split=selection).with_format("numpy")[:]
    images = (data["img"].astype(np.float32) / 255.0 - CIFAR_MEAN) / CIFAR_STD
    return images, data["label"].astype(np.int32)


train_images, train_labels = load_cifar("train", 2000 if SMOKE else None)
test_images, test_labels = load_cifar("test", 500 if SMOKE else None)
print(train_images.shape, train_images.dtype, test_images.shape)


class ArraySource:
    """Random-access source over in-memory arrays."""

    def __init__(self, images, labels):
        self.images, self.labels = images, labels

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        return {"image": self.images[index], "label": self.labels[index]}


def augment(example, rng: np.random.Generator):
    """Random crop with 4-pixel padding and random horizontal flip."""
    image = np.pad(example["image"], ((4, 4), (4, 4), (0, 0)), mode="reflect")
    top, left = rng.integers(0, 9, size=2)
    image = image[top : top + 32, left : left + 32]
    if rng.random() < 0.5:
        image = image[:, ::-1]
    return {"image": np.ascontiguousarray(image), "label": example["label"]}


BATCH_SIZE = 64 if SMOKE else 128


def train_dataset(epoch_seed):
    return (
        grain.MapDataset.source(ArraySource(train_images, train_labels))
        .shuffle(seed=epoch_seed)
        .random_map(augment, seed=epoch_seed)
        .batch(BATCH_SIZE, drop_remainder=True)
    )


test_dataset = grain.MapDataset.source(ArraySource(test_images, test_labels)).batch(
    BATCH_SIZE * 2, drop_remainder=False
)

first_batch = train_dataset(0)[0]
print({name: (value.shape, value.dtype) for name, value in first_batch.items()})
print("train batches per epoch:", len(train_dataset(0)), "| test batches:", len(test_dataset))

# %% [markdown]
# `random_map` gives the function a NumPy generator derived from the seed and
# the example position, so augmentation is random and reproducible.
#
# The test set keeps its last partial batch, because every example must be
# evaluated. That costs one extra compilation of the eval step, once.
#
# Always look at what the pipeline produces. The top row below shows training
# images as stored; the bottom row shows the same images after `augment`. The
# normalization is undone for display only.

# %%
CLASS_NAMES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")


def to_display(image):
    """Undo the normalization: back to RGB values in [0, 1]."""
    return np.clip(image * CIFAR_STD + CIFAR_MEAN, 0.0, 1.0)


source = ArraySource(train_images, train_labels)
figure, axes = plt.subplots(2, 8, figsize=(10, 3))
for column in range(8):
    example = source[column]
    augmented = augment(example, np.random.default_rng(column))
    axes[0, column].imshow(to_display(example["image"]))
    axes[0, column].set_title(CLASS_NAMES[int(example["label"])], fontsize=9)
    axes[1, column].imshow(to_display(augmented["image"]))
for axis in axes.flat:
    axis.set_xticks([])
    axis.set_yticks([])
axes[0, 0].set_ylabel("original")
axes[1, 0].set_ylabel("augmented")
figure.suptitle("CIFAR-10 training images before and after augmentation")
plt.tight_layout()
plt.show()

# %% [markdown]
# Look for shifted framing, mirrored borders where the crop went past the edge
# (that is the reflect padding), and left-right flips. The object must still
# be recognizable: an augmentation that destroys the label hurts training.

# %% [markdown]
# ## Optimizer, schedule and metrics

# %%
EPOCHS = 1 if SMOKE else 8
steps_per_epoch = len(train_dataset(0))
total_steps = EPOCHS * steps_per_epoch

schedule = optax.warmup_cosine_decay_schedule(
    init_value=0.0, peak_value=2e-3, warmup_steps=max(1, total_steps // 20), decay_steps=total_steps
)
optimizer = nnx.Optimizer(
    model,
    optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(schedule, weight_decay=5e-4)),
    wrt=nnx.Param,
)
metrics = nnx.MultiMetric(loss=nnx.metrics.Average("loss"), accuracy=nnx.metrics.Accuracy())

# %% [markdown]
# A schedule is a function from the step number to a learning rate, so it can
# be plotted before training anything.

# %%
schedule_steps = np.arange(total_steps)
learning_rates = np.asarray(jax.vmap(schedule)(jnp.asarray(schedule_steps)))

figure, axis = plt.subplots(figsize=(6, 3.2))
axis.plot(schedule_steps, learning_rates)
for boundary in range(steps_per_epoch, total_steps, steps_per_epoch):
    axis.axvline(boundary, color="gray", linewidth=0.5, linestyle=":")
axis.set(xlabel="training step", ylabel="learning rate", title="Warmup followed by cosine decay")
plt.tight_layout()
plt.show()
print(f"peak learning rate {learning_rates.max():.1e} at step {int(learning_rates.argmax())} of {total_steps}")

# %% [markdown]
# The rate climbs linearly during warmup, peaks, and follows a cosine down to
# zero at the last step. Dotted vertical lines mark epoch boundaries when
# there is more than one epoch.

# %% [markdown]
# ## Train and eval steps
#
# Batch norm adds a second mode flag. In training it normalizes with the
# statistics of the current batch and updates the running averages; in
# evaluation it uses the running averages. `nnx.view` sets both flags at once.

# %%
train_model = nnx.view(model, deterministic=False, use_running_average=False)
eval_model = nnx.view(model, deterministic=True, use_running_average=True)


def loss_fn(model, images, labels, rngs=None):
    logits = model(images, rngs)
    loss = optax.softmax_cross_entropy_with_integer_labels(logits, labels).mean()
    return loss, logits


@nnx.jit
def train_step(model, optimizer, metrics, rngs, images, labels):
    (loss, logits), grads = nnx.value_and_grad(loss_fn, has_aux=True)(model, images, labels, rngs)
    optimizer.update(model, grads)
    metrics.update(loss=loss, logits=logits, labels=labels)


@nnx.jit
def eval_step(model, metrics, images, labels):
    loss, logits = loss_fn(model, images, labels)
    metrics.update(loss=loss, logits=logits, labels=labels)


def evaluate(model):
    metrics.reset()
    for batch in test_dataset:
        eval_step(model, metrics, batch["image"], batch["label"])
    result = {name: float(value) for name, value in metrics.compute().items()}
    metrics.reset()
    return result


# %% [markdown]
# The batch-statistics update is a side effect of the forward pass inside
# `loss_fn`. `nnx.value_and_grad` and `nnx.jit` carry it out to the real
# model. In pure JAX you would have to return the new statistics explicitly;
# this is the main convenience NNX buys you.

# %%
stat_before = np.asarray(model.stem_norm.mean[...]).copy()
train_step(train_model, optimizer, metrics, nnx.Rngs(0), first_batch["image"], first_batch["label"])
metrics.reset()
print("running mean changed after one step:", not np.allclose(stat_before, model.stem_norm.mean[...]))

# %% [markdown]
# ## Checkpointing with Orbax
#
# Orbax is the checkpointing library used across the JAX ecosystem. A
# `CheckpointManager` saves a pytree per step, keeps the most recent or the
# best few, and restores the latest.
#
# What to save for an exact resume: the model state (parameters **and** batch
# statistics), the optimizer state, and the step counter.

# %%
checkpoint_dir = tempfile.mkdtemp(prefix="jax_course_08_")   # a new, empty directory for every run

manager = ocp.CheckpointManager(
    checkpoint_dir,
    options=ocp.CheckpointManagerOptions(max_to_keep=2, best_fn=lambda m: m["accuracy"], best_mode="max"),
)


def save_checkpoint(step, model, optimizer, eval_metrics):
    state = {"model": nnx.state(model), "optimizer": nnx.state(optimizer)}
    manager.save(step, args=ocp.args.StandardSave(state), metrics=eval_metrics)


def restore_checkpoint(model, optimizer, step=None):
    """Load a checkpoint into existing objects. Returns the restored step."""
    step = manager.latest_step() if step is None else step
    template = {"model": nnx.state(model), "optimizer": nnx.state(optimizer)}
    restored = manager.restore(step, args=ocp.args.StandardRestore(template))
    nnx.update(model, restored["model"])
    nnx.update(optimizer, restored["optimizer"])
    return step


# %% [markdown]
# The template passed to `StandardRestore` tells Orbax the structure and types
# to rebuild. You always restore **into** an object created with the same
# architecture.

# %% [markdown]
# ## The training loop

# %%
rngs = nnx.Rngs(1)
global_step = 0
history = []
curves = {"train loss": [], "test loss": [], "train accuracy": [], "test accuracy": []}

for epoch in range(EPOCHS):
    start = time.perf_counter()
    for batch in train_dataset(epoch_seed=epoch):
        train_step(train_model, optimizer, metrics, rngs, batch["image"], batch["label"])
        global_step += 1
    train_result = {name: float(value) for name, value in metrics.compute().items()}
    test_result = evaluate(eval_model)
    history.append(test_result["accuracy"])
    for split, result in (("train", train_result), ("test", test_result)):
        curves[f"{split} loss"].append(result["loss"])
        curves[f"{split} accuracy"].append(result["accuracy"])
    save_checkpoint(global_step, model, optimizer, test_result)
    print(
        f"epoch {epoch}  train loss {train_result['loss']:.3f} acc {train_result['accuracy']:.3f}  "
        f"test loss {test_result['loss']:.3f} acc {test_result['accuracy']:.3f}  "
        f"({time.perf_counter() - start:.0f} s)"
    )

manager.wait_until_finished()
print("checkpoints kept:", manager.all_steps())
assert history[-1] > (0.05 if SMOKE else 0.80)

# %% [markdown]
# The loop kept the train and test metrics of every epoch in `curves`.

# %%
epoch_numbers = np.arange(1, EPOCHS + 1)
figure, (loss_axis, accuracy_axis) = plt.subplots(1, 2, figsize=(9, 3.5))
for split in ("train", "test"):
    loss_axis.plot(epoch_numbers, curves[f"{split} loss"], marker="o", label=split)
    accuracy_axis.plot(epoch_numbers, curves[f"{split} accuracy"], marker="o", label=split)
loss_axis.set(xlabel="epoch", ylabel="cross-entropy loss", title="Loss per epoch")
accuracy_axis.set(xlabel="epoch", ylabel="accuracy", title="Accuracy per epoch")
for axis in (loss_axis, accuracy_axis):
    axis.set_xticks(epoch_numbers)
    axis.legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# Read the two panels together. Train and test moving in step means the model
# is still learning general features; a train curve that keeps improving
# while the test curve stalls is overfitting. The train numbers are measured
# on augmented images with dropout and batch statistics, so they are not
# directly comparable with the test numbers, and the first epoch in
# particular averages over weights that were changing quickly.
#
# One accuracy number hides which classes are hard. Predict the whole test
# set once and split the accuracy by class.

# %%
@nnx.jit
def predict(model, images):
    return jnp.argmax(model(images), axis=-1)


predicted = np.concatenate([np.asarray(predict(eval_model, batch["image"])) for batch in test_dataset])
is_correct = predicted == test_labels
np.testing.assert_allclose(is_correct.mean(), history[-1], atol=1e-5)      # same number as the metric

examples_per_class = np.bincount(test_labels, minlength=10)
class_accuracy = np.bincount(test_labels[is_correct], minlength=10) / np.maximum(examples_per_class, 1)

figure, axis = plt.subplots(figsize=(7, 3.2))
axis.bar(CLASS_NAMES, class_accuracy)
axis.axhline(is_correct.mean(), color="black", linestyle="--", label="overall accuracy")
axis.set(ylabel="test accuracy", ylim=(0.0, 1.0), title="Test accuracy per class")
axis.tick_params(axis="x", rotation=45)
axis.legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# Compare each bar with the dashed line. Classes far below it are the ones the
# model confuses; check whether they are the pairs you would expect to look
# alike at 32 x 32 pixels.

# %% [markdown]
# ## Restoring into a fresh model
#
# Simulate a new session: build a new model and optimizer, restore, and check
# that evaluation reproduces the saved accuracy.

# %%
new_model = SmallResNet(rngs=nnx.Rngs(999))
new_optimizer = nnx.Optimizer(
    new_model,
    optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(schedule, weight_decay=5e-4)),
    wrt=nnx.Param,
)
new_eval = nnx.view(new_model, deterministic=True, use_running_average=True)

print("before restore:", evaluate(new_eval))
restored_step = restore_checkpoint(new_model, new_optimizer)
after = evaluate(new_eval)
print(f"after restore (step {restored_step}):", after)
np.testing.assert_allclose(after["accuracy"], history[-1], atol=1e-6)

# %% [markdown]
# Because the optimizer state was restored too, training can continue from
# here with the learning-rate schedule and Adam moments exactly where they
# stopped.

# %%
new_train = nnx.view(new_model, deterministic=False, use_running_average=False)
resume_batch = train_dataset(epoch_seed=EPOCHS)[0]
train_step(new_train, new_optimizer, metrics, rngs, resume_batch["image"], resume_batch["label"])
print("resumed one step, loss:", float(metrics.compute()["loss"]))
metrics.reset()

# %% [markdown]
# ## Faster input: prefetching
#
# On a GPU this model is fast enough that Python-side augmentation becomes the
# bottleneck. Grain can run the pipeline in worker processes:
#
# ```python
# iterator = (
#     train_dataset(epoch)
#     .to_iter_dataset()
#     .mp_prefetch(grain.MultiprocessingOptions(num_workers=2))
# )
# ```
#
# Measure before adding workers: time one epoch of iterating the dataset
# alone, then one epoch of training, and compare.

# %%
start = time.perf_counter()
for _ in train_dataset(0):
    pass
print(f"data pipeline alone: {time.perf_counter() - start:.2f} s per epoch")

# %% [markdown]
# ## Common pitfalls
#
# - **Evaluating with batch statistics.** Forgetting
#   `use_running_average=True` makes test accuracy depend on batch size and
#   composition.
# - **Saving only `nnx.Param`.** The batch statistics are part of the model.
#   Save `nnx.state(model)`, not `nnx.state(model, nnx.Param)`.
# - **`NCHW` inputs.** Flax convolutions expect channels last.
# - **Plain lists of layers.** Use `nnx.List`.
# - **Applying weight decay to normalization parameters.** Pass a `mask` to
#   `optax.adamw` if it matters for your model (notebook 06).
# - **Restoring into a different architecture.** The template must match the
#   saved structure.
# - **A ragged last training batch.** Use `drop_remainder=True` for training.

# %% [markdown]
# ## Exercises
#
# 1. Add label smoothing with `optax.smooth_labels` and
#    `optax.softmax_cross_entropy`. Compare test accuracy.
# 2. Add mixup or cutout to `augment`.
# 3. Exclude batch-norm scales, biases and all bias vectors from weight decay
#    using a mask built with `jax.tree.map_with_path`.
# 4. Keep an exponential moving average of the parameters in a second model
#    and evaluate it each epoch.
# 5. Use `mp_prefetch` on a GPU runtime and measure the change in epoch time.

# %% [markdown]
# ### Solution sketches

# %%
def smoothed_loss_fn(model, images, labels, rngs=None, smoothing=0.1):
    logits = model(images, rngs)
    targets = optax.smooth_labels(jax.nn.one_hot(labels, logits.shape[-1]), smoothing)
    return optax.softmax_cross_entropy(logits, targets).mean(), logits


def decay_mask(params):
    """True for convolution and linear kernels only."""
    return jax.tree.map_with_path(lambda path, _: "kernel" in jax.tree_util.keystr(path), params)


mask = decay_mask(nnx.state(model, nnx.Param))
kernels = sum(bool(leaf) for leaf in jax.tree.leaves(mask))
print(f"{kernels} of {len(jax.tree.leaves(mask))} parameter arrays receive weight decay")
masked_optimizer = optax.adamw(schedule, weight_decay=5e-4, mask=decay_mask)


@nnx.jit
def update_ema(ema_model, model, decay=0.999):
    ema_state = jax.tree.map(
        lambda e, p: decay * e + (1.0 - decay) * p, nnx.state(ema_model), nnx.state(model)
    )
    nnx.update(ema_model, ema_state)


ema_model = SmallResNet(rngs=nnx.Rngs(0))
nnx.update(ema_model, nnx.state(model))
update_ema(ema_model, model)
print("EMA model accuracy:", evaluate(nnx.view(ema_model, deterministic=True, use_running_average=True))["accuracy"])

# %% [markdown]
# ## References
#
# - [Flax API: Normalization](https://flax.readthedocs.io/en/latest/api_reference/flax.nnx/nn/normalization.html): `nnx.BatchNorm` and its `momentum` and `use_running_average` arguments.
# - [Grain: Dataset basics](https://google-grain.readthedocs.io/en/latest/tutorials/dataset_basic_tutorial.html): `MapDataset`, `IterDataset` and prefetching.
# - [Orbax: Checkpointing PyTrees of Arrays](https://orbax.readthedocs.io/en/latest/guides/checkpoint/checkpointing_pytrees.html) and [`CheckpointManager`](https://orbax.readthedocs.io/en/latest/api_reference/checkpoint.checkpoint_manager.html): saving, keeping the best, restoring.
# - [Optax: Optimizer Schedules](https://optax.readthedocs.io/en/latest/api/optimizer_schedules.html): `warmup_cosine_decay_schedule` and the other schedules.
# - [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385): He et al., the ResNet paper.
# - [Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift](https://arxiv.org/abs/1502.03167): Ioffe and Szegedy.
# - [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101): Loshchilov and Hutter, the AdamW paper.
# - [SGDR: Stochastic Gradient Descent with Warm Restarts](https://arxiv.org/abs/1608.03983): Loshchilov and Hutter, the origin of cosine learning-rate decay.
# - [The CIFAR-10 dataset](https://www.cs.toronto.edu/~kriz/cifar.html): Krizhevsky's dataset page, with the [technical report](https://www.cs.toronto.edu/~kriz/learning-features-2009-TR.pdf).

# %% [markdown]
# **Next:** [09 · A character-level LSTM text generator](../09_char_lstm_text_generator/09_char_lstm_text_generator.ipynb)
