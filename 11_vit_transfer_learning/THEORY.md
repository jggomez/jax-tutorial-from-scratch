# 11 · Transfer learning with a Vision Transformer — Theory

This document is a companion to [`11_vit_transfer_learning.ipynb`](11_vit_transfer_learning.ipynb).
The notebook loads a pretrained ViT into a Flax NNX model and adapts it in three ways; this
text develops the ideas and the mathematics behind each step. Read it before the notebook or
next to it. It assumes the attention material of [lab 10](../10_transformer_minigpt/THEORY.md).

## What this document covers

- What transfer learning is and why a pretrained backbone helps on a small dataset.
- The Vision Transformer: patch embedding as a strided convolution, the class token, position embeddings, and how the encoder differs from the GPT of lab 10.
- Moving weights from a PyTorch checkpoint to Flax NNX: array layouts, name mapping, and why the conversion has to be checked numerically.
- Preprocessing, the zero-initialised head and what it implies for the first training step.
- The three strategies as one idea, "which parameters receive gradients": linear probe, full fine-tuning, LoRA.
- LoRA in detail: the low-rank update, its gradients, the initialisation, the scale $\alpha / r$ and merging.
- How to choose between the strategies.

## 1. Transfer learning, and where pretrained JAX models come from

### The idea

Training a vision model from random weights needs a lot of labelled data, because the model
has to learn everything from edges and textures up to object parts. **Transfer learning**
splits the work in two:

1. **Pretraining.** Someone trains a large model on a large, general dataset. The checkpoint
   used here was trained on ImageNet-21k, which its model card describes as 14 million images
   in 21,843 classes.
2. **Adaptation.** You keep the pretrained layers (the **backbone**), replace the output layer
   by a new one with as many outputs as your task has classes (the **head**), and train on
   your own data.

In symbols, the model is $\hat y = h_\phi(f_\theta(x))$: a feature extractor $f_\theta$ with
pretrained parameters $\theta$, and a new head $h_\phi$. The three strategies of the notebook
differ only in which of $\theta$ and $\phi$ are trained, and in whether $\theta$ is changed
directly or through a small additive correction.

Why it works: the features that separate thousands of object classes (edges, textures,
shapes, parts) are also useful for other image tasks. The closer the new task is to the
pretraining data, the more of the backbone can be reused unchanged.

### The checkpoint as a file

There is no model zoo for JAX comparable to `torchvision.models`. The route the notebook
teaches is independent of any zoo: write the architecture, then copy the numbers.

A `safetensors` file is a small JSON header (for every tensor: name, dtype, shape, byte range)
followed by the raw bytes of all tensors. Reading it needs neither PyTorch nor the code that
created the model, and, unlike a pickle-based `.pt` file, loading it cannot execute code.
`safetensors.numpy.load_file` returns a plain dictionary from names to NumPy arrays. Everything
else in the loading section is about two questions: which array goes to which variable, and in
which axis order.

```mermaid
flowchart LR
    A["Hub: config.json, preprocessor_config.json, model.safetensors"] --> B["dict of NumPy arrays (PyTorch names and layouts)"]
    B --> C["rename and reorder axes"]
    C --> D["NNX ViT with the pretrained backbone"]
    D --> E{"same features as PyTorch on a random input?"}
    E -- "no: fix the conversion" --> C
    E -- "yes" --> F["add a zero-initialised head"]
    F --> G["linear probe: train the head"]
    F --> H["full fine-tuning: train everything"]
    F --> I["LoRA: train low-rank side matrices and the head"]
```

**In the notebook:** "Where pretrained JAX vision models come from" and the first cell of "Loading the pretrained weights" (`hf_hub_download`, `load_file`).

## 2. The Vision Transformer

### From an image to a sequence

A transformer consumes a sequence of vectors. A ViT turns an image into one by cutting it into
non-overlapping square patches.

For an image of height $H$ and width $W$ with 3 channels and a patch size $P$:

$$
N = \frac{H}{P} \cdot \frac{W}{P} = \frac{224}{16} \cdot \frac{224}{16} = 14 \cdot 14 = 196 \text{ patches}
$$

Each patch holds $P \cdot P \cdot 3 = 16 \cdot 16 \cdot 3 = 768$ numbers. Flatten patch $p$ into
a vector $x_p \in \mathbb{R}^{768}$ and project it linearly to the model width $D$:

$$
z_p = x_p E + b, \qquad E \in \mathbb{R}^{768 \times D}
$$

For ViT-Base, $D = 768$ as well. That is a coincidence of this patch size, not a requirement:
the projection is a learned matrix, not a reshape.

### Why a convolution does the same thing

A convolution with kernel size $P$ and stride $P$ places its window on each patch exactly once.
For output channel $c$ at grid position $(i, j)$:

$$
z_{ij,c} = \sum_{u=0}^{P-1} \sum_{v=0}^{P-1} \sum_{k=0}^{2} K_{u,v,k,c}\; X_{Pi+u,\; Pj+v,\; k} + b_c
$$

The triple sum is the dot product between the flattened patch and the flattened kernel slice
$K_{\cdot,\cdot,\cdot,c}$. So the convolution kernel, reshaped to $(P \cdot P \cdot 3,\ D)$, is the
matrix $E$. The notebook uses
`nnx.Conv(3, width, (16, 16), strides=16, padding="VALID")`, which outputs
$(B, 14, 14, D)$, and then reshapes to $(B, 196, D)$. The reshape reads the grid row by row, so
patch index $p = 14\,i + j$.

![A synthetic 224 by 224 image with a 14 by 14 grid drawn on it and one row of six patches outlined, next to those six patches shown as small images and as columns of coloured cells, with a class token in front](figures/patch_embedding.png)

*A synthetic image (not from the dataset) cut into 196 patches. Each patch becomes one token vector; the coloured columns are illustrative values, not real embeddings. The class token is token 0, so patch $p$ is token $p + 1$.*

### Class token and position embeddings

Two learned arrays complete the input:

- The **class token** $c \in \mathbb{R}^{D}$ is prepended to the sequence. It corresponds to no
  patch. Through attention it can collect information from all patches, and its final vector
  is used as the representation of the whole image.
- The **position embeddings** $P_{\text{pos}} \in \mathbb{R}^{(N+1) \times D}$ are added, one vector
  per token, exactly like the learned position table of lab 10.

$$
h^{(0)} = [\, c;\ z_0;\ z_1;\ \dots;\ z_{195} \,] + P_{\text{pos}} \in \mathbb{R}^{197 \times D}
$$

Attention is blind to order (lab 10, section 4), so without $P_{\text{pos}}$ the model would see
a bag of patches. Note what the position table does **not** contain: any statement that the
196 patches form a 14 x 14 grid. Token 15 is directly below token 1 only because of how the
image was flattened. The model has to learn the two-dimensional layout from data. The notebook
looks for it by computing the cosine similarity

$$
\text{sim}(p, p') = \frac{P_{\text{pos}}[p] \cdot P_{\text{pos}}[p']}{\lVert P_{\text{pos}}[p] \rVert\, \lVert P_{\text{pos}}[p'] \rVert}
$$

between one patch position and all others and drawing it on the grid. The ViT paper reports,
for its own models, that nearby patches have similar embeddings and that patches in the same
row or column stand out; the notebook lets you check what this checkpoint learned.

Because the table has exactly 197 rows, the model accepts only 224 x 224 inputs as it stands.
Another resolution changes the number of patches; the usual fix is to reshape the 196 patch
rows to 14 x 14, interpolate that grid to the new size, and flatten again.

### The encoder, compared with the GPT of lab 10

The blocks are the pre-norm blocks of lab 10:

$$
u = x + \text{Attention}(\text{LN}_1(x)), \qquad y = u + \text{MLP}(\text{LN}_2(u))
$$

| | GPT (lab 10) | ViT (this lab) |
|---|---|---|
| Tokens | BPE token ids, embedded by a table | image patches, embedded by a linear projection |
| Attention mask | causal: position $t$ sees $s \leq t$ | none: every token sees every token |
| Q, K, V projections | one `Linear(D, 3D)` without bias | three `Linear(D, D)` with bias (as in the checkpoint) |
| Summary of the input | the last position | the class token |
| Output | logits over the vocabulary at every position | one vector per image, then a classification head |
| Dropout | yes | none in this notebook |
| KV cache | exact, used for generation | not applicable: the model is bidirectional |

Without a mask, the attention weights of each head form a full $197 \times 197$ matrix: 38,809
scores per head, per layer, per image. That quadratic cost is why patches are 16 pixels wide
and not 4.

A ViT has less built-in structure than a CNN. A convolution assumes that nearby pixels belong
together and that a pattern means the same thing wherever it appears. A ViT assumes neither
beyond the patch itself, so it needs more data to learn them. This is the reason ViTs are
normally used pretrained, and the reason this lab exists.

### Counting parameters

For the ViT-Base sizes that the notebook reads from `config.json` in the full configuration
(width $D = 768$, 12 layers, 12 heads of width 64, MLP width 3072):

| Part | Formula | Parameters |
|---|---|---|
| patch embedding | $16 \cdot 16 \cdot 3 \cdot D + D$ | 590,592 |
| class token | $D$ | 768 |
| position embeddings | $197\, D$ | 151,296 |
| per block: two LayerNorms | $4D$ | 3,072 |
| per block: query, key, value, out | $4(D^2 + D)$ | 2,362,368 |
| per block: MLP | $2 \cdot D \cdot 3072 + 3072 + D$ | 4,722,432 |
| 12 blocks | $12 \cdot 7{,}087{,}872$ | 85,054,464 |
| final LayerNorm | $2D$ | 1,536 |
| **backbone** | | **85,798,656** |
| new head, 3 classes | $3D + 3$ | 2,307 |

This is arithmetic on the layer shapes. The notebook prints the count of the NNX model, which
should match the sum of the last two rows, and separately the total size of all arrays in the
checkpoint file. The second number can be larger, because a checkpoint may contain arrays that
this model does not use (for example a pooling layer or the original classification head).

**In the notebook:** "The Vision Transformer" (`Attention`, `Block`, `ViT`) and "A look inside the pretrained weights" (the position-embedding similarity plot).

## 3. Loading PyTorch weights into Flax NNX

### Layout conventions

The same mathematical layer is stored with different axis orders in the two frameworks.

**Linear layers.** PyTorch computes $y = x W^\top + b$ with $W$ of shape `(out, in)`. Flax
computes $y = x K + b$ with a kernel $K$ of shape `(in, out)`. The two agree when

$$
K = W^\top
$$

**Convolutions.** PyTorch stores the weight as `(out, in, height, width)`, Flax as
`(height, width, in, out)`. The permutation `transpose(2, 3, 1, 0)` moves axis 2 (height) to
the front, then width, then in, then out. Both frameworks compute a cross-correlation (the
kernel is not flipped), so no spatial flip is needed.

**Images.** PyTorch models expect `(batch, channels, height, width)`; Flax convolutions expect
`(batch, height, width, channels)`. Nothing in the weights changes for this; the input is
transposed instead.

**LayerNorm.** Only the names differ: PyTorch `weight` is Flax `scale`.

### The silent failure

The helper `assign` asserts that the shapes match before copying. That catches a missing
transpose only when the shape changes under transposition. In this model:

- `fc1` maps 768 to 3072. Its PyTorch weight is `(3072, 768)` and the Flax kernel is
  `(768, 3072)`, so forgetting `.T` fails the assert.
- `query`, `key`, `value` and `out` are `(768, 768)`. Forgetting `.T` passes every shape check
  and computes $x W$ instead of $x W^\top$: a different linear map.
- The patch kernel must become `(16, 16, 3, 768)`. The wrong permutation `transpose(3, 2, 1, 0)`
  gives the same shape with height and width exchanged, so every patch is read mirrored along
  its diagonal.

![Left: a two by three matrix in the PyTorch layout and its three by two transpose in the Flax layout. Right: a log-scale bar chart for four square layer sizes where the output error is around one part in ten million with the correct transpose and around one without it](figures/transpose_trap.png)

*Right panel: random square layers, output of the converted layer compared with a float64 reference. With the transpose the error is float32 rounding; without it the error is as large as the output itself, and no exception is raised.*

A model with one such error still runs and still trains. It just starts from damaged features,
and the only symptom is a worse accuracy than expected.

### Mapping the names

The NNX model is written so that each checkpoint key has one obvious destination:

| Checkpoint key (after removing a `vit.` prefix) | NNX variable | Conversion |
|---|---|---|
| `embeddings.cls_token` | `cls_token` | none |
| `embeddings.position_embeddings` | `position_embed` | none |
| `embeddings.patch_embeddings.projection.weight` | `patch_embed.kernel` | `transpose(2, 3, 1, 0)` |
| `encoder.layer.{i}.layernorm_before.weight` / `.bias` | `blocks[i].norm1.scale` / `.bias` | rename |
| `encoder.layer.{i}.attention.attention.query.weight` | `blocks[i].attention.query.kernel` | `.T` (same for `key`, `value`) |
| `encoder.layer.{i}.attention.output.dense.weight` | `blocks[i].attention.out.kernel` | `.T` |
| `encoder.layer.{i}.layernorm_after.*` | `blocks[i].norm2.*` | rename |
| `encoder.layer.{i}.intermediate.dense.weight` | `blocks[i].fc1.kernel` | `.T` |
| `encoder.layer.{i}.output.dense.weight` | `blocks[i].fc2.kernel` | `.T` |
| `layernorm.*` | `norm.*` | rename |

`variable[...] = array` writes into an existing NNX variable in place. The head has no source
in the checkpoint: it is new.

### Verifying numerically

The only reliable test of a conversion is to run both models on the same input and compare
outputs. The notebook feeds a random array to the NNX model and, transposed to channels-first,
to the PyTorch `ViTModel`, and compares the class-token features. The size of the difference
tells the two outcomes apart: rounding differences between two float32 implementations are
several orders of magnitude below 1, while a structural error gives a difference of the order
of the features themselves. The notebook asserts a difference below `5e-3`.

A random input is enough. The test is about the function, not about images, and a random
input exercises every weight.

Three details that are not layout but would also fail this test:

- **GELU variant.** $\text{GELU}(x) = x\,\Phi(x)$ has an exact form and a tanh approximation.
  `jax.nn.gelu` uses the approximation unless `approximate=False`; the PyTorch reference uses
  the exact form.
- **LayerNorm epsilon.** $\text{LN}(x) = \gamma (x - \mu) / \sqrt{\sigma^2 + \epsilon} + \beta$.
  The checkpoint's config stores its own $\epsilon$, and the notebook passes it through instead
  of using the framework default.
- **Which output is compared.** `add_pooling_layer=False` makes the PyTorch model return the
  normalised class token without an extra dense layer, which is what `ViT.features` returns.

![Left: ReLU, exact GELU and the tanh approximation of GELU plotted from minus four to four, the two GELU curves indistinguishable. Right: their difference, which oscillates within about five ten-thousandths](figures/gelu_exact_vs_tanh.png)

*The two GELU variants differ by less than $5 \times 10^{-4}$ per activation. That looks negligible, but the activation is applied in every block, and a numerical cross-check is exactly where such a mismatch becomes visible.*

**In the notebook:** "Loading the pretrained weights", "Layout conventions" (`assign`, `load_linear`, `load_norm`, `build_pretrained`) and "Verifying the conversion against PyTorch".

## 4. The new task: data, preprocessing and the head

### Preprocessing is part of the model

The backbone learned its features on inputs with a specific size and value range. The
notebook reproduces them from `preprocessor_config.json`:

$$
x' = \frac{x / 255 - \text{mean}}{\text{std}}
$$

per channel, after resizing to 224 x 224. The model card of
`google/vit-base-patch16-224-in21k` gives mean and standard deviation 0.5 for all three
channels, which maps pixel values to $[-1, 1]$. Using other statistics (for example the common
ImageNet mean and standard deviation of torchvision models) shifts every input away from what
the first layer expects. Nothing fails; accuracy is lower.

The only augmentation is a horizontal flip of half of the training batches, which is safe for
leaf photographs: a mirrored leaf is still the same disease.

### A zero-initialised head

The head is `nnx.Linear(width, classes)` with a zero kernel (and the default zero bias). With
feature vector $f \in \mathbb{R}^{D}$, logits $z = f W + b$, probabilities $p = \text{softmax}(z)$
and one-hot label $y$, the cross-entropy loss $L = -\log p_y$ has gradients

$$
\frac{\partial L}{\partial z} = p - y, \qquad
\frac{\partial L}{\partial W} = f^\top (p - y), \qquad
\frac{\partial L}{\partial f} = (p - y)\, W^\top
$$

At initialisation $W = 0$ and $b = 0$, so three things hold:

- All logits are 0, the prediction is uniform, and the loss is $\ln 3 \approx 1.099$ for three
  classes. `argmax` of equal logits returns index 0, so the "before any training" accuracy that
  the notebook prints is the share of class 0 in the test set, not a sign of knowledge.
- $\partial L / \partial W = f^\top (p - y)$ is not zero: the head starts learning at once.
- $\partial L / \partial f = (p - y) W^\top = 0$: at the first step **no gradient reaches the
  backbone**. In full fine-tuning and in LoRA the pretrained features are only changed after
  the head has moved away from zero, that is, after it carries some signal. A randomly
  initialised head would instead send random gradients into the backbone from step one.

**In the notebook:** "The new task: bean leaf diseases" (`load_split`, the image grid) and the `ViT.__init__` comment on the head.

## 5. One training function, three strategies

### Freezing with a filter

In PyTorch you freeze a parameter by setting `requires_grad = False` on it. In NNX the model
is not marked; you state the selection where it is used, with a **filter**:

- `nnx.value_and_grad(loss_fn, argnums=nnx.DiffState(0, filter))` differentiates only with
  respect to the selected variables of argument 0;
- `nnx.Optimizer(model, tx, wrt=filter)` creates optimizer state only for them.

The filters of the notebook: `nnx.PathContains("head")` (by name), `nnx.Param` (every
parameter), and `nnx.Any(LoRAParam, nnx.PathContains("head"))` (by type or by name). The two
places must receive the same filter.

What freezing saves depends on **where** the trained parameters are:

- **Parameter gradients and optimizer state** are saved in proportion to what is frozen. AdamW
  keeps two extra numbers per trained parameter.
- **The backward pass through activations** stops at the earliest trained parameter. For the
  linear probe that is the head, so nothing is back-propagated through the backbone. For LoRA
  the first trained matrices are in block 0, so the backward pass still travels through all
  12 blocks; what it skips is the gradient of every frozen kernel.

### The optimizer of `fit`

All three strategies use the same recipe: AdamW with weight decay 0.01, gradient clipping at
global norm 1, and a learning rate that rises linearly during the first tenth of the steps
and then follows a cosine down to 0 (lab 10, section 6, has the formulas). Only the peak
learning rate changes, by two orders of magnitude: `3e-3` for the probe, `1e-3` for LoRA,
`3e-5` for full fine-tuning.

The reason is what each rate acts on. Adam's update is close to $\eta$ in size for every
parameter, whatever the scale of its gradient, so the learning rate is roughly the distance a
weight moves per step. With about 1,000 training images and batches of 32, three epochs are
on the order of 100 steps.

- The head and the LoRA matrix $B$ start at zero and have to travel to useful values in those
  100 steps: they need a large rate.
- The pretrained weights are already at a good point, and the weights of a trained network are
  typically small numbers (hundredths to tenths). At $\eta = 10^{-3}$, 100 steps can move each
  of them by up to 0.1, which is as large as the weights themselves. At $3 \times 10^{-5}$ the
  bound is 0.003: a small correction.

### Strategy 1: linear probe

Only $\phi = (W, b)$ is trained. Since $f_\theta$ is fixed, this is multinomial logistic
regression on the feature vectors: a convex problem with $3 \cdot 768 + 3 = 2{,}307$ parameters.
Its accuracy measures how linearly separable the classes are in the pretrained feature space,
which is why it is used as a test of the quality of a backbone.

Because the features of an image never change, they can be computed once and stored; training
then needs no forward pass through the ViT at all (exercise 1). The notebook's general `fit`
does not do this, and its random flips would make the features of a training image vary
between epochs.

### Strategy 2: full fine-tuning

All parameters are trained. This has the most capacity to adapt, and three costs:

- **Storage.** Every task needs its own copy of all 85.8 million parameters: about 343 MB in float32.
- **Forgetting.** Large updates overwrite the features that made the checkpoint valuable.
  With a small dataset the model can then fit the training set with worse features than it
  started with. The small learning rate, the warmup and the zero head all limit this.
- **Compute and memory.** Gradients and two Adam statistics for every parameter.

### Strategy 3: LoRA

**The update.** For a frozen kernel $W \in \mathbb{R}^{\text{in} \times \text{out}}$ (Flax
layout), LoRA adds a trainable product of two thin matrices:

$$
y = xW + s\, x A B, \qquad
A \in \mathbb{R}^{\text{in} \times r}, \quad B \in \mathbb{R}^{r \times \text{out}}, \quad s = \frac{\alpha}{r}
$$

This is the layer with effective kernel $W' = W + sAB$. The input is first projected to $r$
numbers ($xA$) and then expanded to the output size, so the correction $\Delta W = sAB$ has
rank at most $r$.

A tiny example with in = 3, out = 2, $r = 1$, $s = 2$:

$$
A = \begin{pmatrix} 1 \\ 0 \\ 2 \end{pmatrix}, \quad
B = \begin{pmatrix} 0.5 & -1 \end{pmatrix}, \quad
\Delta W = 2AB = \begin{pmatrix} 1 & -2 \\ 0 & 0 \\ 2 & -4 \end{pmatrix}
$$

All rows of $\Delta W$ are multiples of $B$: that is what rank 1 means. For $x = (1, 1, 1)$,
$xA = 3$ and $\Delta y = 2 \cdot 3 \cdot (0.5, -1) = (3, -6)$, the same as $x\,\Delta W$. The
six entries of $\Delta W$ are described by $3 + 2 = 5$ numbers; the saving becomes large when
the matrix is large.

**Counting.** A full matrix has $\text{in} \cdot \text{out}$ parameters; LoRA has
$r(\text{in} + \text{out})$. For a 768 x 768 projection and $r = 8$: $589{,}824$ against
$12{,}288$, which is 2.1 %. The notebook adapts the query and value projections of all 12
blocks: $12 \cdot 2 \cdot 12{,}288 = 294{,}912$ parameters, plus the head, 297,219 in total,
about 0.35 % of the model.

![Left: a log-log plot of trainable parameters against rank for a 768 by 768 matrix, a straight line that crosses the full-matrix count at rank 384, with rank 8 marked. Right: singular values of a rank-8 product dropping to numerical zero after the eighth, against a flat spectrum for an unconstrained matrix](figures/lora_low_rank.png)

*Left: LoRA is cheaper than the full matrix only while $r < d/2$. Right: the product $AB$ with $r = 8$ has exactly 8 non-zero singular values (the values near $10^{-15}$ are rounding); an unconstrained matrix uses all directions. Random matrices, for illustration.*

**Why low rank can be enough.** The assumption of LoRA is that adapting a pretrained model to
one task does not require changing each weight matrix in all its directions: a change within
a few directions is sufficient. If that holds, $r$ can be far smaller than the width with
little loss. The rank is a capacity knob: $r = d$ can express any change (and costs twice as
much as full fine-tuning for that matrix).

**Gradients and the initialisation.** Write $g = \partial L / \partial y$ for the gradient
arriving at the layer output (a row vector for one example). From $\Delta y = s\,(xA)B$:

$$
\frac{\partial L}{\partial B} = s\,(xA)^\top g, \qquad
\frac{\partial L}{\partial A} = s\, x^\top (g B^\top)
$$

The notebook initialises $A$ with random normal values divided by $\sqrt{r}$ and $B$ with
zeros. Then:

- $\Delta W = sAB = 0$: the model is exactly the pretrained model. The notebook checks that
  the features are unchanged after `add_lora`.
- $\partial L / \partial B \neq 0$ because $xA \neq 0$, so $B$ starts to learn.
- $\partial L / \partial A = 0$ at the first step because $B = 0$; $A$ starts to move once $B$
  is non-zero.

If both were zero, both gradients would be zero and nothing would ever train. If both were
random, the model would no longer start from the pretrained function.

**The scale $\alpha / r$.** The notebook uses $\alpha = 16$ and $r = 8$, so $s = 2$. Dividing by
$r$ compensates for the fact that a product with more columns produces a larger output, so
that changing the rank does not force a new search for the learning rate. $\alpha$ itself acts
like a learning-rate multiplier for the adapter.

**Why query and value.** With a fixed parameter budget one has to choose which matrices get an
adapter. The LoRA paper compared the choices for attention layers and found that adapting
$W_q$ and $W_v$ together worked best, which became the conventional default. Exercise 3 extends
it to the MLP.

**Merging.** Since the adapted layer is a linear layer with kernel $W + sAB$, the correction can
be added into the kernel once training is finished:

$$
W_{\text{merged}} = W + \frac{\alpha}{r} A B
$$

The merged model has the original architecture, no extra matrices and no extra cost at
inference, and it computes the same function up to rounding (the sum is formed in a different
order). The notebook checks that the predictions on a batch are identical and that no
`LoRAParam` is left. The opposite choice, keeping $A$ and $B$ separate, lets one frozen
backbone serve many tasks, each with an adapter file of about 1.2 MB here (297,219 float32
numbers).

```mermaid
flowchart LR
    X["x, shape (..., in)"] --> W["frozen kernel W (in, out) + bias"]
    X --> A["A (in, r), trainable, random init"]
    A --> B["B (r, out), trainable, zero init"]
    B --> S["scale by alpha / r"]
    W --> P(("+"))
    S --> P
    P --> Y["y, shape (..., out)"]
    A -. "after training: W = W + (alpha / r) A B" .-> W
```

**In the notebook:** "One training function, three strategies" (`batches`, `fit`), "Strategy 1 · Linear probe", "Strategy 2 · Full fine-tuning", "Strategy 3 · LoRA" (`LoRAParam`, `LoRALinear`, `add_lora`) and "Merging LoRA back into the weights" (`merge_lora`).

## 6. Comparing the strategies

![Left: a grid showing, for linear probe, full fine-tuning and LoRA, which parts of the ViT are frozen, trained, or frozen with a LoRA side path. Right: a log-scale bar chart of the trained parameter counts, 2,307, 85,800,963 and 297,219](figures/finetuning_strategies.png)

*What each filter selects, and the resulting number of trained parameters for ViT-B/16 with 3 classes, computed from the layer shapes. No accuracy is shown: the notebook measures it.*

| | Linear probe | Full fine-tuning | LoRA (rank 8, query and value) |
|---|---|---|---|
| Trained | head | everything | $A$, $B$ and the head |
| Trained parameters (ViT-B/16, 3 classes) | 2,307 | 85,800,963 | 297,219 |
| Backward pass through the backbone | no | yes | yes, without kernel gradients |
| Stored per task | the head | a full model | adapters and head |
| Can change the features | no | yes, without restriction | yes, within rank $r$ per adapted matrix |
| Risk of forgetting | none | highest | low |
| Typical use | quick baseline; test of a backbone | enough data, one task | many tasks, large models, little memory |

How to read a comparison such as the one the notebook prints:

- A strong linear probe means the task is close to what the backbone already represents.
  Then the other two strategies have little left to gain.
- The further the task is from the pretraining data, the more the features themselves must
  change, and the more the probe falls behind.
- With a small test set, differences of a few images are noise. One hundred test images make
  each image worth one percentage point.
- The notebook reports seconds per strategy. They include compilation of the training step,
  so with few steps they say little about steady-state speed.

**In the notebook:** "Comparison" (the results table, the accuracy-per-epoch plot, the cost and result bars).

## How it maps to PyTorch / Keras

| Concept | PyTorch | Keras 3 | This notebook (Flax NNX) |
|---|---|---|---|
| Pretrained vision models | `torchvision.models`, `timm`, `transformers` | KerasHub presets | write the module, load `safetensors` arrays |
| Linear weight layout | `(out, in)` | `(in, out)` | `(in, out)` |
| Conv weight layout | `(out, in, h, w)` | `(h, w, in, out)` | `(h, w, in, out)` |
| Image layout | channels first | channels last by default | channels last |
| Loading weights | `model.load_state_dict(...)` | `model.load_weights(...)` | `variable[...] = array`, one variable at a time |
| Freezing | `p.requires_grad = False` | `layer.trainable = False` | a filter in `wrt=` and in `nnx.DiffState` |
| Replacing the head | `model.fc = nn.Linear(...)` | new `Dense` on top of the base model | `self.head`, zero-initialised |
| Swapping a layer | attribute assignment | rebuild the model | attribute assignment (`block.attention.query = LoRALinear(...)`) |
| LoRA | `peft` with `LoraConfig(target_modules=[...])` | `layer.enable_lora(rank)` | hand-written `LoRALinear`; `nnx.LoRALinear` in exercise 6 |
| Merging LoRA | `merge_and_unload()` | merged when the weights are saved | `merge_lora` |
| Parameter groups by learning rate | `param_groups` | not built in | `optax.multi_transform` with a label function (exercise 4) |

## Common misunderstandings

- **"The shapes match, so the conversion is right."** Square matrices and symmetric kernels
  pass every shape check with the wrong axis order. Only a numerical comparison settles it.
- **"The class token is a summary computed from the patches."** It is a learned input vector,
  the same for every image. It becomes a summary only through the attention layers.
- **"A ViT knows that patches form a grid."** The architecture only sees a sequence of 197
  tokens. The grid is learned and stored in the position embeddings.
- **"The patch embedding is a small CNN."** It is one linear map applied to each patch. Writing
  it as a convolution is an implementation detail.
- **"Freezing a layer removes it from the backward pass."** It removes the gradient of its own
  parameters. If a trained parameter sits before it in the network, gradients still flow
  through it.
- **"LoRA makes the model smaller or faster."** It makes the trained part smaller. Before
  merging, the forward pass does slightly more work; after merging it does the same work as
  the original model.
- **"LoRA with zero $B$ has nothing to learn from."** The gradient of $B$ is non-zero at step
  one; only the gradient of $A$ is zero, and only until $B$ moves.
- **"Higher rank is always better."** Rank adds capacity and parameters. On a small dataset
  extra capacity may bring nothing or may overfit.
- **"The accuracy before training shows what the backbone knows."** With a zero head it shows
  how common class 0 is.
- **"Any normalisation will do."** The mean, the standard deviation and the resolution are part
  of the pretrained function.

## References

From the notebook:

- [An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale](https://arxiv.org/abs/2010.11929): Dosovitskiy et al., the ViT paper.
- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685): Hu et al.
- [How to train your ViT? Data, Augmentation, and Regularization in Vision Transformers](https://arxiv.org/abs/2106.10270): Steiner et al., a study of ViT training and transfer.
- [google/vit-base-patch16-224-in21k](https://huggingface.co/google/vit-base-patch16-224-in21k): the model card of the checkpoint loaded here.
- [Safetensors](https://huggingface.co/docs/safetensors/index): the weight file format.
- [beans dataset](https://huggingface.co/datasets/AI-Lab-Makerere/beans): the dataset card, and the [ibean project](https://github.com/AI-Lab-Makerere/ibean) it comes from.
- [Flax guide: Filters](https://flax.readthedocs.io/en/latest/guides/filters_guide.html): selecting variables by type or path, as `wrt=` and `nnx.DiffState` do.
- [Flax guide: Model surgery](https://flax.readthedocs.io/en/latest/guides/surgery.html): replacing layers and loading pretrained weights into a module.
- [Flax API: LoRA](https://flax.readthedocs.io/en/latest/api_reference/flax.nnx/nn/lora.html): the built-in `nnx.LoRA` and `nnx.LoRALinear` for exercise 6.

Added for this document:

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762): Vaswani et al., the encoder blocks that the ViT reuses.
- [Gaussian Error Linear Units (GELUs)](https://arxiv.org/abs/1606.08415): Hendrycks and Gimpel, the exact form and its approximations.
- [Parameter-Efficient Transfer Learning for NLP](https://arxiv.org/abs/1902.00751): Houlsby et al., adapter modules, the idea that precedes LoRA.
- [Overcoming catastrophic forgetting in neural networks](https://arxiv.org/abs/1612.00796): Kirkpatrick et al., on the forgetting effect named in the full fine-tuning section.
