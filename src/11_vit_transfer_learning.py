# %% [markdown]
# # 11 · Transfer learning with a Vision Transformer
#
# **Goal.** Take a Vision Transformer pretrained on ImageNet-21k, load its
# weights into a Flax NNX model you wrote yourself, and adapt it to a new
# image classification task in three ways: a linear probe, full fine-tuning,
# and LoRA. Compare accuracy and the number of trained parameters.
#
# **Prerequisites.** Notebooks 07, 08 and 10.
#
# **Runtime.** L4 GPU, around 10 minutes. The smoke configuration uses a tiny
# ViT and a handful of images and runs on CPU.

# %%
import importlib.metadata as metadata
import os
import subprocess
import sys

from packaging.version import Version

if Version(metadata.version("flax")) < Version("0.12.5"):
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-U", "flax>=0.12.5", "optax"])
    print("Flax was upgraded. Restart the runtime (Runtime > Restart session) and run this cell again.")

for package in ("datasets", "huggingface_hub", "safetensors", "pillow"):
    try:
        metadata.version(package)
    except metadata.PackageNotFoundError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", package])

# %%
import json
import time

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
# ## Where pretrained JAX vision models come from
#
# There is no `torchvision.models` for JAX, and the Flax model classes that
# used to ship in Hugging Face `transformers` were removed in version 5. What
# works today:
#
# 1. **Write the architecture in NNX and load the published weights.** Model
#    weights on the Hugging Face Hub are stored as `safetensors` files: plain
#    named arrays, readable without PyTorch. This is what this notebook does,
#    and it is the skill that transfers to any model.
# 2. **Keras 3 with the JAX backend** and KerasHub presets, if you prefer a
#    high-level API.
# 3. **Research codebases** such as `big_vision` (SigLIP, PaliGemma).
#
# The plan:
#
# ```
# safetensors checkpoint -> NNX ViT (verified against PyTorch) -> new head -> three ways to train
# ```

# %% [markdown]
# ## The Vision Transformer
#
# A ViT is the transformer of notebook 10 applied to images.
#
# - The image is cut into 16 x 16 **patches**; each patch is linearly projected
#   to a vector. A convolution with kernel 16 and stride 16 does both at once.
# - A learned **class token** is prepended. Its final representation
#   summarises the image.
# - Learned position embeddings are added, then the sequence goes through
#   standard transformer blocks. Attention is **not** causal: every patch sees
#   every other patch.
#
# The layer names below follow the Hugging Face checkpoint so that loading
# weights is a direct mapping.

# %%
class Attention(nnx.Module):
    def __init__(self, width, heads, *, rngs: nnx.Rngs):
        self.heads = heads
        self.query = nnx.Linear(width, width, rngs=rngs)
        self.key = nnx.Linear(width, width, rngs=rngs)
        self.value = nnx.Linear(width, width, rngs=rngs)
        self.out = nnx.Linear(width, width, rngs=rngs)

    def __call__(self, x):
        batch, tokens, width = x.shape

        def split_heads(t):
            return t.reshape(batch, tokens, self.heads, width // self.heads).transpose(0, 2, 1, 3)

        q, k, v = split_heads(self.query(x)), split_heads(self.key(x)), split_heads(self.value(x))
        weights = jax.nn.softmax(q @ k.swapaxes(-1, -2) / jnp.sqrt(width // self.heads), axis=-1)
        return self.out((weights @ v).transpose(0, 2, 1, 3).reshape(batch, tokens, width))


class Block(nnx.Module):
    def __init__(self, width, heads, mlp_width, epsilon, *, rngs: nnx.Rngs):
        self.norm1 = nnx.LayerNorm(width, epsilon=epsilon, rngs=rngs)
        self.attention = Attention(width, heads, rngs=rngs)
        self.norm2 = nnx.LayerNorm(width, epsilon=epsilon, rngs=rngs)
        self.fc1 = nnx.Linear(width, mlp_width, rngs=rngs)
        self.fc2 = nnx.Linear(mlp_width, width, rngs=rngs)

    def __call__(self, x):
        x = x + self.attention(self.norm1(x))
        return x + self.fc2(jax.nn.gelu(self.fc1(self.norm2(x)), approximate=False))


class ViT(nnx.Module):
    def __init__(self, *, width, layers, heads, mlp_width, classes, image_size=224, patch=16,
                 epsilon=1e-12, rngs: nnx.Rngs):
        patches = (image_size // patch) ** 2
        self.patch_embed = nnx.Conv(3, width, (patch, patch), strides=patch, padding="VALID", rngs=rngs)
        self.cls_token = nnx.Param(jnp.zeros((1, 1, width)))
        self.position_embed = nnx.Param(jnp.zeros((1, patches + 1, width)))
        self.blocks = nnx.List([Block(width, heads, mlp_width, epsilon, rngs=rngs) for _ in range(layers)])
        self.norm = nnx.LayerNorm(width, epsilon=epsilon, rngs=rngs)
        # New task head, initialised to zero so training starts from the pretrained features.
        self.head = nnx.Linear(width, classes, kernel_init=nnx.initializers.zeros_init(), rngs=rngs)

    def features(self, images):
        """images: (batch, height, width, 3). Returns the class-token representation."""
        x = self.patch_embed(images)                              # (batch, 14, 14, width)
        x = x.reshape(x.shape[0], -1, x.shape[-1])                # (batch, 196, width)
        cls = jnp.broadcast_to(self.cls_token[...], (x.shape[0], 1, x.shape[-1]))
        x = jnp.concatenate([cls, x], axis=1) + self.position_embed[...]
        for block in self.blocks:
            x = block(x)
        return self.norm(x)[:, 0]

    def __call__(self, images):
        return self.head(self.features(images))


# %% [markdown]
# ## Loading the pretrained weights
#
# Download two files from the Hub: `config.json` for the architecture sizes
# and `model.safetensors` for the weights.

# %%
from huggingface_hub import hf_hub_download
from safetensors.numpy import load_file

CHECKPOINT = "WinKawaks/vit-tiny-patch16-224" if SMOKE else "google/vit-base-patch16-224-in21k"

with open(hf_hub_download(CHECKPOINT, "config.json")) as file:
    hf_config = json.load(file)
with open(hf_hub_download(CHECKPOINT, "preprocessor_config.json")) as file:
    preprocessing = json.load(file)

raw = load_file(hf_hub_download(CHECKPOINT, "model.safetensors"))
weights = {name.removeprefix("vit."): array for name, array in raw.items()}   # some checkpoints prefix names

print("checkpoint:", CHECKPOINT)
print({key: hf_config[key] for key in ("hidden_size", "num_hidden_layers", "num_attention_heads", "intermediate_size")})
print("arrays:", len(weights), "| parameters:", f"{sum(a.size for a in weights.values()):,}")
for name in list(weights)[:6]:
    print(f"  {name:60s} {weights[name].shape}")

# %% [markdown]
# ### Layout conventions
#
# The checkpoint was saved from PyTorch, which stores some arrays differently
# from Flax. Converting means reordering axes.
#
# | Layer | PyTorch shape | Flax shape | Conversion |
# |---|---|---|---|
# | Linear weight | `(out, in)` | kernel `(in, out)` | transpose |
# | Conv weight | `(out, in, height, width)` | kernel `(height, width, in, out)` | `transpose(2, 3, 1, 0)` |
# | LayerNorm | `weight`, `bias` | `scale`, `bias` | rename |
# | Images | `(batch, channels, height, width)` | `(batch, height, width, channels)` | transpose the input |
#
# Getting one of these wrong does not raise an error when the shapes happen to
# be square. That is why the conversion is verified numerically below.

# %%
def assign(variable, array):
    """Copy a NumPy array into an NNX variable, refusing shape mismatches."""
    assert variable.shape == array.shape, f"shape mismatch: {variable.shape} vs {array.shape}"
    variable[...] = jnp.asarray(array)


def load_linear(layer, prefix):
    assign(layer.kernel, weights[f"{prefix}.weight"].T)
    assign(layer.bias, weights[f"{prefix}.bias"])


def load_norm(layer, prefix):
    assign(layer.scale, weights[f"{prefix}.weight"])
    assign(layer.bias, weights[f"{prefix}.bias"])


def build_pretrained(classes, seed=0):
    model = ViT(
        width=hf_config["hidden_size"],
        layers=hf_config["num_hidden_layers"],
        heads=hf_config["num_attention_heads"],
        mlp_width=hf_config["intermediate_size"],
        classes=classes,
        epsilon=hf_config.get("layer_norm_eps", 1e-12),
        rngs=nnx.Rngs(seed),
    )
    assign(model.cls_token, weights["embeddings.cls_token"])
    assign(model.position_embed, weights["embeddings.position_embeddings"])
    assign(model.patch_embed.kernel, weights["embeddings.patch_embeddings.projection.weight"].transpose(2, 3, 1, 0))
    assign(model.patch_embed.bias, weights["embeddings.patch_embeddings.projection.bias"])
    for index, block in enumerate(model.blocks):
        prefix = f"encoder.layer.{index}"
        load_norm(block.norm1, f"{prefix}.layernorm_before")
        load_linear(block.attention.query, f"{prefix}.attention.attention.query")
        load_linear(block.attention.key, f"{prefix}.attention.attention.key")
        load_linear(block.attention.value, f"{prefix}.attention.attention.value")
        load_linear(block.attention.out, f"{prefix}.attention.output.dense")
        load_norm(block.norm2, f"{prefix}.layernorm_after")
        load_linear(block.fc1, f"{prefix}.intermediate.dense")
        load_linear(block.fc2, f"{prefix}.output.dense")
    load_norm(model.norm, "layernorm")
    return model


model = build_pretrained(classes=3)
print(f"NNX ViT parameters: {sum(leaf.size for leaf in jax.tree.leaves(nnx.state(model, nnx.Param))):,}")

# %% [markdown]
# ### Verifying the conversion against PyTorch
#
# Run the same random input through the original PyTorch model and through the
# NNX model and compare the class-token features. This cell needs `torch` and
# `transformers`, which Colab has; it is skipped if they are missing.

# %%
check_images = np.random.default_rng(0).normal(size=(2, 224, 224, 3)).astype(np.float32)
nnx_features = np.asarray(nnx.jit(lambda m, x: m.features(x))(model, check_images))

try:
    import torch
    from transformers import ViTModel

    reference = ViTModel.from_pretrained(CHECKPOINT, add_pooling_layer=False).eval()
    with torch.no_grad():
        pixel_values = torch.from_numpy(check_images.transpose(0, 3, 1, 2))      # NHWC -> NCHW
        torch_features = reference(pixel_values=pixel_values).last_hidden_state[:, 0].numpy()
    difference = np.abs(nnx_features - torch_features).max()
    print(f"max difference between PyTorch and NNX features: {difference:.2e}")
    assert difference < 5e-3
    del reference
except ImportError:
    print("torch/transformers not installed: skipping the cross-check")

# %% [markdown]
# A difference around `1e-4` or smaller is float32 rounding accumulated over
# the layers. A wrong transpose would give a difference of order 1.
#
# ### A look inside the pretrained weights
#
# The position embeddings are one learned vector per patch. Nothing in the
# architecture says that the 196 patches form a 14 x 14 grid; whatever the
# model knows about image layout it learned. To see it, take the embedding of
# one patch and compute its cosine similarity with the embedding of every
# other patch, then draw the result on the grid.

# %%
position = np.asarray(model.position_embed[...])[0, 1:]                 # drop the class token: (196, width)
position = position / np.linalg.norm(position, axis=-1, keepdims=True)
grid = int(np.sqrt(len(position)))
similarity = (position @ position.T).reshape(grid, grid, grid, grid)   # [row, column, other row, other column]

chosen = ((2, 2), (2, 11), (7, 7), (11, 4))
figure, axes = plt.subplots(1, len(chosen), figsize=(11, 3), constrained_layout=True)
for axis, (row, column) in zip(axes, chosen):
    image = axis.imshow(similarity[row, column], cmap="viridis", vmin=-1.0, vmax=1.0)
    axis.plot(column, row, marker="x", color="red")
    axis.set_title(f"patch at row {row}, column {column}", fontsize=10)
    axis.set_xlabel("patch column")
axes[0].set_ylabel("patch row")
figure.colorbar(image, ax=axes, label="cosine similarity", shrink=0.9)
figure.suptitle("Similarity of one position embedding with all the others")
plt.show()

# %% [markdown]
# The red cross marks the chosen patch, where the similarity is 1 by
# definition. Look at how the similarity changes with distance from the
# cross, and whether the patch's row and column stand out.

# %% [markdown]
# ## The new task: bean leaf diseases
#
# The `beans` dataset has about 1,000 training photos of bean leaves in three
# classes: two diseases and healthy. It is small enough to train on in
# minutes, which is the situation transfer learning is made for.
#
# Images are resized to 224 x 224 and normalized with the mean and standard
# deviation the checkpoint was trained with.

# %%
from datasets import load_dataset

MEAN = np.array(preprocessing["image_mean"], np.float32)
STD = np.array(preprocessing["image_std"], np.float32)


def load_split(split, limit=None):
    dataset = load_dataset("AI-Lab-Makerere/beans", split=f"{split}[:{limit}]" if limit else split)
    images = np.stack(
        [np.asarray(image.convert("RGB").resize((224, 224)), np.float32) / 255.0 for image in dataset["image"]]
    )
    return (images - MEAN) / STD, np.asarray(dataset["labels"], np.int32)


if SMOKE:
    # A slice from the start of a split holds one class only, so shuffle a small sample.
    pool_images, pool_labels = load_split("validation")
    order = np.random.default_rng(0).permutation(len(pool_images))[:72]
    train_images, train_labels = pool_images[order[:48]], pool_labels[order[:48]]
    test_images, test_labels = pool_images[order[48:]], pool_labels[order[48:]]
else:
    train_images, train_labels = load_split("train")
    test_images, test_labels = load_split("test")

CLASSES = int(train_labels.max()) + 1
print("train:", train_images.shape, "| test:", test_images.shape, "| classes:", CLASSES)
print("class counts (train):", np.bincount(train_labels, minlength=CLASSES))

# %% [markdown]
# Two training images per class. The normalization is undone for display.

# %%
CLASS_NAMES = load_dataset("AI-Lab-Makerere/beans", split="validation").features["labels"].names
shown = np.concatenate([np.flatnonzero(train_labels == label)[:2] for label in range(CLASSES)])

figure, axes = plt.subplots(1, len(shown), figsize=(2 * len(shown), 2.4))
for axis, index in zip(axes, shown):
    axis.imshow(np.clip(train_images[index] * STD + MEAN, 0.0, 1.0))
    axis.set_title(CLASS_NAMES[train_labels[index]], fontsize=9)
    axis.axis("off")
figure.suptitle("Bean leaf images, resized to 224 x 224")
plt.tight_layout()
plt.show()

# %% [markdown]
# The classes differ in the texture of small spots on the leaf, not in the
# overall shape of the object. That is a different kind of distinction from
# the object categories the backbone was pretrained on.

# %% [markdown]
# ## One training function, three strategies
#
# The three strategies differ only in **which parameters are trained**. NNX
# expresses that with a **filter**: a rule that selects variables by type or
# by path. The same filter is passed to two places:
#
# - `nnx.Optimizer(model, tx, wrt=filter)`: keep optimizer state only for the
#   selected parameters;
# - `nnx.value_and_grad(loss_fn, argnums=nnx.DiffState(0, filter))`:
#   differentiate only with respect to them.
#
# Parameters outside the filter get no gradient and no update. Nothing is
# computed for them in the backward pass, so freezing also makes steps faster
# and lighter on memory.

# %%
BATCH_SIZE = 8 if SMOKE else 32


def batches(images, labels, rng=None):
    order = rng.permutation(len(images)) if rng is not None else np.arange(len(images))
    stop = len(images) - BATCH_SIZE + 1 if rng is not None else len(images)   # keep every test image
    for start in range(0, stop, BATCH_SIZE):
        index = order[start : start + BATCH_SIZE]
        batch = images[index]
        if rng is not None and rng.random() < 0.5:
            batch = batch[:, :, ::-1]                                          # horizontal flip
        yield batch, labels[index]


def loss_fn(model, images, labels):
    logits = model(images)
    return optax.softmax_cross_entropy_with_integer_labels(logits, labels).mean()


@nnx.jit
def predict(model, images):
    return jnp.argmax(model(images), axis=-1)


def accuracy(model):
    correct = sum(int((predict(model, x) == y).sum()) for x, y in batches(test_images, test_labels))
    return correct / len(test_images)


def count(model, trainable):
    return sum(leaf.size for leaf in jax.tree.leaves(nnx.state(model, trainable)))


def fit(model, trainable, learning_rate, epochs, seed=0):
    """Train only the variables selected by `trainable`. Returns a result row."""
    steps = epochs * (len(train_images) // BATCH_SIZE)
    schedule = optax.warmup_cosine_decay_schedule(0.0, learning_rate, max(1, steps // 10), steps)
    optimizer = nnx.Optimizer(
        model, optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(schedule, weight_decay=0.01)), wrt=trainable
    )

    @nnx.jit
    def train_step(model, optimizer, images, labels):
        loss, grads = nnx.value_and_grad(loss_fn, argnums=nnx.DiffState(0, trainable))(model, images, labels)
        optimizer.update(model, grads)
        return loss

    rng = np.random.default_rng(seed)
    accuracy_per_epoch = [accuracy(model)]            # entry 0: before training
    start = time.perf_counter()
    for epoch in range(epochs):
        for images, labels in batches(train_images, train_labels, rng):
            loss = train_step(model, optimizer, images, labels)
        accuracy_per_epoch.append(accuracy(model))
        print(f"  epoch {epoch}  loss {float(loss):.4f}  test accuracy {accuracy_per_epoch[-1]:.3f}")
    return {
        "trained parameters": count(model, trainable),
        "test accuracy": accuracy(model),
        "seconds": time.perf_counter() - start,
        "accuracy per epoch": accuracy_per_epoch,
    }


EPOCHS = 1 if SMOKE else 3
results = {}
print(f"before any training (zero head): test accuracy {accuracy(model):.3f}")

# %% [markdown]
# ## Strategy 1 · Linear probe
#
# Freeze the whole backbone and train only the new classification head. This
# measures how good the pretrained features already are for the task, and it
# is cheap: a few thousand parameters.
#
# The filter selects variables whose path contains `head`.

# %%
head_only = nnx.PathContains("head")

model = build_pretrained(CLASSES)
backbone_before = np.asarray(model.blocks[0].fc1.kernel[...]).copy()
results["linear probe"] = fit(model, head_only, learning_rate=1e-2 if SMOKE else 3e-3, epochs=EPOCHS)

np.testing.assert_array_equal(backbone_before, model.blocks[0].fc1.kernel[...])
print("backbone untouched:", True)

# %% [markdown]
# ## Strategy 2 · Full fine-tuning
#
# Train every parameter. It usually gives the best accuracy when there is
# enough data, at the cost of updating and storing a full copy of the model
# per task. The learning rate must be small: large steps destroy the
# pretrained features, an effect known as catastrophic forgetting.

# %%
model = build_pretrained(CLASSES)
results["full fine-tuning"] = fit(model, nnx.Param, learning_rate=3e-5, epochs=EPOCHS)

# %% [markdown]
# ## Strategy 3 · LoRA
#
# **Low-Rank Adaptation** keeps the pretrained weight matrix $W$ frozen and
# learns a small correction next to it:
#
# $$y = xW + \frac{\alpha}{r}\, x A B, \qquad A \in \mathbb{R}^{\text{in} \times r},\; B \in \mathbb{R}^{r \times \text{out}}$$
#
# With rank $r$ much smaller than the layer width, $A$ and $B$ hold a tiny
# fraction of the parameters of $W$. $B$ starts at zero, so at the beginning
# the model is exactly the pretrained one. After training, $AB$ can be merged
# into $W$, so inference costs nothing extra.
#
# This is the technique you will use to fine-tune LLMs with Tunix in Part 3.
# Writing it by hand once shows there is no magic in it.
#
# The LoRA matrices get their own variable type, `LoRAParam`, so that a filter
# can select them by type.

# %%
class LoRAParam(nnx.Param):
    """Marks LoRA matrices so filters can pick them out."""


class LoRALinear(nnx.Module):
    """Wraps a frozen linear layer and adds a trainable low-rank update."""

    def __init__(self, base: nnx.Linear, rank, alpha, *, rngs: nnx.Rngs):
        self.base = base
        self.scale = alpha / rank
        self.lora_a = LoRAParam(jax.random.normal(rngs.params(), (base.in_features, rank)) / jnp.sqrt(rank))
        self.lora_b = LoRAParam(jnp.zeros((rank, base.out_features)))

    def __call__(self, x):
        return self.base(x) + self.scale * (x @ self.lora_a[...] @ self.lora_b[...])


def add_lora(model, rank=8, alpha=16, seed=0):
    """Replace the query and value projections of every block, in place."""
    rngs = nnx.Rngs(seed)
    for block in model.blocks:
        block.attention.query = LoRALinear(block.attention.query, rank, alpha, rngs=rngs)
        block.attention.value = LoRALinear(block.attention.value, rank, alpha, rngs=rngs)
    return model


model = build_pretrained(CLASSES)
features_before = np.asarray(nnx.jit(lambda m, x: m.features(x))(model, check_images))
model = add_lora(model)
features_after = np.asarray(nnx.jit(lambda m, x: m.features(x))(model, check_images))
np.testing.assert_allclose(features_before, features_after, atol=1e-5)
print("adding LoRA with B = 0 leaves the model output unchanged")

# %% [markdown]
# Modules are ordinary Python objects, so swapping a layer is an attribute
# assignment. Query and value projections are the conventional LoRA targets.
#
# Train the LoRA matrices and the head; everything else stays frozen.

# %%
lora_and_head = nnx.Any(LoRAParam, nnx.PathContains("head"))
results["LoRA (rank 8)"] = fit(model, lora_and_head, learning_rate=1e-3, epochs=EPOCHS)

# %% [markdown]
# ### Merging LoRA back into the weights
#
# For deployment, fold $\frac{\alpha}{r} AB$ into the frozen kernel and drop
# the extra matrices. The merged model has the original architecture and
# produces the same predictions.

# %%
def merge_lora(model):
    for block in model.blocks:
        for name in ("query", "value"):
            layer = getattr(block.attention, name)
            delta = layer.scale * (layer.lora_a[...] @ layer.lora_b[...])
            layer.base.kernel[...] = layer.base.kernel[...] + delta
            setattr(block.attention, name, layer.base)
    return model


before_merge = np.asarray(predict(model, test_images[:BATCH_SIZE]))
model = merge_lora(model)
after_merge = np.asarray(predict(model, test_images[:BATCH_SIZE]))
np.testing.assert_array_equal(before_merge, after_merge)
print("merged model: no LoRA parameters left:", count(model, LoRAParam) == 0, "| same predictions:", True)

# %% [markdown]
# ## Comparison

# %%
total = count(build_pretrained(CLASSES), nnx.Param)
print(f"{'strategy':20s} {'trained params':>15s} {'% of model':>11s} {'test accuracy':>14s} {'seconds':>8s}")
for name, row in results.items():
    share = 100 * row["trained parameters"] / total
    print(f"{name:20s} {row['trained parameters']:>15,} {share:>10.3f}% {row['test accuracy']:>14.3f} {row['seconds']:>8.0f}")

if not SMOKE:
    assert results["linear probe"]["test accuracy"] > 0.80
    assert results["full fine-tuning"]["test accuracy"] > 0.90
    assert results["LoRA (rank 8)"]["test accuracy"] > 0.90

# %% [markdown]
# `fit` also recorded the test accuracy after every epoch. Point 0 is the
# model before training, with its zero head.

# %%
figure, axis = plt.subplots(figsize=(6, 3.5))
for name, row in results.items():
    axis.plot(range(len(row["accuracy per epoch"])), row["accuracy per epoch"], marker="o", label=name)
axis.set_xticks(range(EPOCHS + 1))
axis.set(xlabel="epochs of training", ylabel="test accuracy", ylim=(0.0, 1.05), title="Three ways to adapt the same ViT")
axis.legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# All three lines start at the same point, because all three start from the
# same weights. Compare how fast each one rises and where it ends.
#
# The second figure puts cost next to result: the number of trained
# parameters on a logarithmic axis, and the final test accuracy.

# %%
names = list(results)
tick_labels = [name.replace(" ", "\n", 1) for name in names]
figure, (parameter_axis, accuracy_axis) = plt.subplots(1, 2, figsize=(9, 3.5))

bars = parameter_axis.bar(tick_labels, [results[name]["trained parameters"] for name in names])
parameter_axis.bar_label(bars, labels=[f"{results[name]['trained parameters']:,}" for name in names], fontsize=8)
parameter_axis.set_yscale("log")
parameter_axis.margins(y=0.2)
parameter_axis.set(ylabel="trained parameters (log scale)", title="Cost")

bars = accuracy_axis.bar(tick_labels, [results[name]["test accuracy"] for name in names])
accuracy_axis.bar_label(bars, fmt="%.3f", fontsize=8)
accuracy_axis.set(ylabel="test accuracy", ylim=(0.0, 1.1), title="Result")
plt.tight_layout()
plt.show()

# %% [markdown]
# How to read the table:
#
# - The **linear probe** trains a few thousand parameters and already does
#   well, which tells you the pretrained features transfer to this task.
# - **Full fine-tuning** updates everything. It is the reference for accuracy
#   and the most expensive to store: one full model per task.
# - **LoRA** trains well under 1% of the parameters and typically lands close
#   to full fine-tuning. The file you would ship per task is a few megabytes.
#
# On a dataset this small the three can be within noise of each other. The gap
# between the probe and the other two grows as the new task moves further from
# the pretraining data.

# %% [markdown]
# ## Common pitfalls
#
# - **Wrong preprocessing.** Use the mean, standard deviation and resolution
#   the checkpoint was trained with. A mismatch costs accuracy without any
#   error.
# - **Axis order.** PyTorch linear weights are `(out, in)` and images are
#   channels-first. Verify a conversion numerically, as above.
# - **A learning rate that is too high for full fine-tuning.** `1e-3` wrecks a
#   pretrained ViT; use `1e-5` to `1e-4`.
# - **Passing the filter to the optimizer but not to `value_and_grad`** (or the
#   reverse). The two must agree.
# - **Random head initialisation with a frozen backbone.** It works, but a
#   zero head starts from a neutral prediction and is more stable.
# - **Approximate GELU.** `jax.nn.gelu` defaults to the tanh approximation;
#   this checkpoint was trained with the exact form.
# - **Different input resolution.** The position embeddings are tied to
#   14 x 14 patches; other sizes need interpolation.

# %% [markdown]
# ## Exercises
#
# 1. Speed up the linear probe: compute `model.features` once for the whole
#    dataset, cache the result, and train the head on the cached features.
# 2. Try LoRA ranks 1, 4, 16 and 64 and plot accuracy against trained
#    parameters.
# 3. Apply LoRA to the MLP layers (`fc1`, `fc2`) as well.
# 4. Use **layer-wise learning-rate decay** for full fine-tuning: lower rates
#    for early blocks, with `optax.multi_transform`.
# 5. Switch to a harder dataset, such as Oxford-IIIT Pets (37 classes), and
#    see how the three strategies separate.
# 6. Replace the hand-written layer with Flax's built-in `nnx.LoRALinear`.

# %% [markdown]
# ## References
#
# - [An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale](https://arxiv.org/abs/2010.11929): Dosovitskiy et al., the ViT paper.
# - [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685): Hu et al.
# - [How to train your ViT? Data, Augmentation, and Regularization in Vision Transformers](https://arxiv.org/abs/2106.10270): Steiner et al., a study of ViT training and transfer.
# - [google/vit-base-patch16-224-in21k](https://huggingface.co/google/vit-base-patch16-224-in21k): the model card of the checkpoint loaded here.
# - [Safetensors](https://huggingface.co/docs/safetensors/index): the weight file format.
# - [beans dataset](https://huggingface.co/datasets/AI-Lab-Makerere/beans): the dataset card, and the [ibean project](https://github.com/AI-Lab-Makerere/ibean) it comes from.
# - [Flax guide: Filters](https://flax.readthedocs.io/en/latest/guides/filters_guide.html): selecting variables by type or path, as `wrt=` and `nnx.DiffState` do.
# - [Flax guide: Model surgery](https://flax.readthedocs.io/en/latest/guides/surgery.html): replacing layers and loading pretrained weights into a module.
# - [Flax API: LoRA](https://flax.readthedocs.io/en/latest/api_reference/flax.nnx/nn/lora.html): the built-in `nnx.LoRA` and `nnx.LoRALinear` for exercise 6.

# %% [markdown]
# **Next:** Part 3 starts with [12 · Tunix tour and inference](../12_tunix_tour_and_inference/12_tunix_tour_and_inference.ipynb)
