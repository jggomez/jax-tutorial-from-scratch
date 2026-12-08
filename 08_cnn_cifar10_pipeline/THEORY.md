# 08 · A CNN training pipeline: CIFAR-10 with Grain and Orbax — Theory

This document is the companion to the notebook `08_cnn_cifar10_pipeline.ipynb`. The notebook
assembles a training pipeline around a small residual network. This text develops the ideas
the notebook only has room to name: convolution arithmetic, residual connections, the
mathematics of batch normalization and of its running averages, augmentation, the
warmup-cosine schedule, gradient clipping, and what a checkpoint must contain for an exact
resume.

## What this document covers

- Convolutions in channels-last layout: output sizes, parameter counts, what a stride does.
- Residual blocks, and why the identity path helps gradients.
- Batch normalization: the training and evaluation formulas, the running averages, the
  meaning of `momentum`, and why the statistics are state and not parameters.
- The input pipeline: normalization, random crop and flip, and why Grain's determinism matters.
- The optimizer chain: global-norm clipping, AdamW, linear warmup and cosine decay.
- Checkpointing: which state to save and how restoring works.

The pipeline as a whole:

```mermaid
flowchart LR
    S["ArraySource: images, labels"] --> SH["shuffle(seed)"]
    SH --> AU["random_map(augment, seed)"]
    AU --> BA["batch(128, drop_remainder=True)"]
    BA --> TS["train_step (nnx.jit)"]
    TS --> P["nnx.Param: updated by the optimizer"]
    TS --> BS["nnx.BatchStat: updated by the forward pass"]
    TS --> OS["optimizer state: Adam moments, step count"]
    P --> CK["Orbax CheckpointManager"]
    BS --> CK
    OS --> CK
    CK --> R["restore into a new model and optimizer"]
```

## 1. The model: a small ResNet

### Channels-last tensors

A batch of images in Flax has shape `(N, H, W, C)`: batch, height, width, channels. Keras uses
the same layout; PyTorch uses `(N, C, H, W)`. A CIFAR-10 batch is `(128, 32, 32, 3)`. Data
that comes from a PyTorch pipeline must be transposed with `x.transpose(0, 2, 3, 1)` before it
reaches a Flax convolution. A convolution kernel in Flax has shape
`(kernel_height, kernel_width, in_channels, out_channels)`.

### What a convolution computes

A convolution layer slides a small kernel over the image and, at each position, takes a
weighted sum of the pixels under it. For a kernel $K$ of size $k \times k$, an input $x$ with
$C_{in}$ channels and a stride $s$, the output at position $(i, j)$ and output channel $c$ is

$$
y_{i,j,c} = \sum_{u=0}^{k-1} \sum_{v=0}^{k-1} \sum_{d=1}^{C_{in}} K_{u,v,d,c} \; x_{s i + u, \; s j + v, \; d} \; (+ \, b_c)
$$

with the input padded so that the indices exist. Two properties make this suited to images.
The same weights are used at every position, so a feature detector learned in one corner
works everywhere (translation equivariance). And the number of weights does not depend on the
image size: it is

$$
k \cdot k \cdot C_{in} \cdot C_{out} \quad (+ \, C_{out} \text{ biases})
$$

The first convolution of the notebook, `nnx.Conv(3, 32, (3, 3), use_bias=False)`, has
$3 \cdot 3 \cdot 3 \cdot 32 = 864$ weights. A dense layer from the flattened image to the
same number of output values would need $3072 \times 32768$, about $10^8$.

**Output size.** `nnx.Conv` pads with `"SAME"` by default: enough zeros are added around the
input that the output size depends only on the stride,

$$
H_{out} = \left\lceil \frac{H_{in}}{s} \right\rceil
$$

So a stride-1 convolution keeps `32 x 32`, and a stride-2 convolution halves it to `16 x 16`.

![A synthetic 32 by 32 image, a 3 by 3 kernel with signed weights, and the filter output at stride 1 (32 by 32) and stride 2 (16 by 16)](figures/convolution.png)

*One 3 x 3 filter applied to a synthetic image. This kernel responds to horizontal changes
in brightness, so the output is non-zero only at vertical edges; the borders respond because
of the zero padding. With stride 2 the filter is evaluated at every second position and the
output has half the resolution. In a trained network the kernel values are learned.*

**Receptive field.** Each 3 x 3 convolution lets an output value depend on a neighbourhood one
pixel wider on each side, measured in the resolution of its input. Stacking convolutions and
reducing the resolution with strides is how a unit deep in the network comes to depend on a
large region of the original image.

### The architecture, shape by shape

With the default `widths=(32, 64, 128)`:

| Stage | Layers | Output shape per image |
|---|---|---|
| Input | | `32 x 32 x 3` |
| Stem | conv 3 x 3, batch norm, ReLU | `32 x 32 x 32` |
| Stage 1 | 2 residual blocks, stride 1 | `32 x 32 x 32` |
| Stage 2 | 2 residual blocks, the first with stride 2 | `16 x 16 x 64` |
| Stage 3 | 2 residual blocks, the first with stride 2 | `8 x 8 x 128` |
| Pooling | mean over height and width | `128` |
| Head | dropout, linear | `10` logits |

Each halving of the resolution comes with a doubling of the channels, the usual trade of
spatial detail for feature richness. **Global average pooling**, `x.mean(axis=(1, 2))`,
replaces the flatten-plus-dense head of older networks: it has no parameters and makes the
head independent of the input resolution.

### Residual blocks

A residual block computes a correction $F(x)$ and adds it to its input:

$$
y = \mathrm{ReLU}\big(F(x) + x\big), \qquad
F(x) = \mathrm{BN}_2\big(\mathrm{Conv}_2(\mathrm{ReLU}(\mathrm{BN}_1(\mathrm{Conv}_1(x))))\big)
$$

The reason is visible in the derivative. Ignoring the final ReLU,

$$
\frac{\partial y}{\partial x} = I + \frac{\partial F}{\partial x}
$$

In a plain stack of layers the gradient reaching an early layer is a product of the
Jacobians of all later layers, and it shrinks or grows geometrically with depth. With the
identity term, the product over blocks $\prod_l (I + \partial F_l / \partial x_l)$ expands
into a sum that includes the identity itself: there is always a path along which the
gradient reaches early layers unattenuated. A block also starts close to the identity
function, which is an easy starting point to refine.

The addition needs both operands to have the same shape. When a block changes the number of
channels or uses stride 2, the input is passed through a **projection shortcut**: a 1 x 1
convolution with the same stride, followed by its own batch norm. A 1 x 1 convolution is a
linear map applied to the channel vector of each pixel. In this network the first block of
stages 2 and 3 needs a projection; the other four blocks use the plain identity.

The convolutions are built with `use_bias=False`. A bias added before a batch norm is
removed again by the mean subtraction (next section), and the batch norm has its own bias
$\beta$, so a convolution bias would be a parameter with no effect.

### Counting the state

Parameters by kind, from the formulas above:

| Part | Calculation | Count |
|---|---|---|
| Stem conv | $9 \cdot 3 \cdot 32$ | 864 |
| Stage 1 convs | $4 \times 9 \cdot 32 \cdot 32$ | 36,864 |
| Stage 2 convs | $9 \cdot 32 \cdot 64 + 3 \times 9 \cdot 64 \cdot 64 + 32 \cdot 64$ | 131,072 |
| Stage 3 convs | $9 \cdot 64 \cdot 128 + 3 \times 9 \cdot 128 \cdot 128 + 64 \cdot 128$ | 524,288 |
| Batch-norm scale and bias | $2 \times 5 \times (32 + 64 + 128)$ | 2,240 |
| Head | $128 \cdot 10 + 10$ | 1,290 |
| Total `nnx.Param` | | 696,618 |

There are fifteen batch-norm layers: five with 32 channels (the stem and four in stage 1),
five with 64 and five with 128 (four in the blocks plus one on the projection shortcut).
Each also holds a running mean and a running variance per channel, so the `nnx.BatchStat`
count by the same arithmetic is $2 \times 1120 = 2{,}240$. The notebook prints both counts
from the model; compare them with this table.

### `nnx.List`

`self.blocks = nnx.List(blocks)` registers the blocks as part of the module. NNX finds a
module's variables by walking its attributes, and a plain Python list is not a container it
tracks. Earlier versions skipped such layers silently, which meant an optimizer that never
updated them; current Flax raises an error when a plain list of modules is assigned, and the
notebook shows it. It is the counterpart of `torch.nn.ModuleList`.

**In the notebook:** section "The model: a small ResNet", the `Broken` example and
"Inspecting the model".

## 2. Batch normalization

### Training mode

For one channel, let $x_1, \dots, x_n$ be all the values of that channel in the batch: every
image and every spatial position, so $n = N \cdot H \cdot W$. Batch norm computes the batch
mean and variance,

$$
\mu_B = \frac{1}{n} \sum_{i=1}^{n} x_i, \qquad
\sigma_B^2 = \frac{1}{n} \sum_{i=1}^{n} (x_i - \mu_B)^2
$$

normalizes, and then applies a learned scale $\gamma$ and bias $\beta$ per channel:

$$
y_i = \gamma \, \frac{x_i - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}} + \beta
$$

$\epsilon$ is a small constant that prevents division by zero. $\gamma$ starts at 1 and
$\beta$ at 0, so each channel begins with mean 0 and variance 1 whatever the scale of the
weights before it. This keeps activations in a well-conditioned range through the depth of
the network and allows larger learning rates.

Worked example: a channel with values $(1, 3, 5, 7)$ has $\mu_B = 4$ and
$\sigma_B^2 = (9 + 1 + 1 + 9)/4 = 5$. The normalized values are
$(-3, -1, 1, 3)/\sqrt{5} = (-1.342, -0.447, 0.447, 1.342)$. Adding a constant bias of 10 to
every input gives $(11, 13, 15, 17)$, $\mu_B = 14$, and exactly the same output: that is why
the convolution before a batch norm needs no bias.

In training mode the output for one image depends on the other images in the batch through
$\mu_B$ and $\sigma_B^2$. This coupling adds noise that acts as a mild regularizer, and it is
also the source of most batch-norm bugs.

### Evaluation mode and the running averages

At evaluation time a prediction must not depend on which other examples share the batch. So
during training the layer also maintains **running averages** of the batch statistics, and in
evaluation it normalizes with those instead:

$$
y_i = \gamma \, \frac{x_i - \mu_{run}}{\sqrt{\sigma_{run}^2 + \epsilon}} + \beta
$$

The running averages are exponential moving averages. With momentum $\rho$, after each
training batch:

$$
\mu_{run} \leftarrow \rho \, \mu_{run} + (1 - \rho) \, \mu_B, \qquad
\sigma_{run}^2 \leftarrow \rho \, \sigma_{run}^2 + (1 - \rho) \, \sigma_B^2
$$

In Flax, `momentum` is $\rho$, the weight of the **old** value. PyTorch's `momentum` is the
weight of the **new** value, $1 - \rho$. Flax `momentum=0.9` is therefore PyTorch
`momentum=0.1`, the PyTorch default. Flax's own default is 0.99.

How fast does the average warm up? The running mean starts at 0. If every batch mean were the
same value $\mu$, then after $t$ steps

$$
\mu_{run}^{(t)} = \mu \, (1 - \rho^t)
$$

The remaining error is the fraction $\rho^t$. With $\rho = 0.9$ it is below 1% after 44 steps
($0.9^{44} = 0.0097$). With $\rho = 0.99$ that takes 459 steps, and after 100 steps the
running mean is still at 63% of its target ($1 - 0.99^{100} = 0.634$). A short training run
evaluated with statistics that have not converged gives poor test numbers even if the weights
are fine, which is why the notebook sets `momentum=0.9`.

![A noisy series of batch means around 1.5, with the running mean for momentum 0.9 reaching it within about 50 steps and the running mean for momentum 0.99 still approaching after 400](figures/batchnorm_running_average.png)

*Running mean of one channel, started at 0, for a simulated stream of batch means with true
value 1.5. Momentum 0.9 converges in tens of steps and follows the noise more closely;
momentum 0.99 is smoother and needs hundreds of steps. Dotted lines show the expected value
$1.5 \, (1 - \rho^t)$. Simulated numbers, not statistics of the course's model.*

### Statistics are state, not parameters

$\gamma$ and $\beta$ are trained by gradient descent: they are `nnx.Param`. The running mean
and variance are not; no gradient flows into them. They are overwritten by the forward pass.
NNX stores them as `nnx.BatchStat`, a different `Variable` subclass, and that distinction
drives three things in the notebook:

- the optimizer built with `wrt=nnx.Param` neither sees nor updates them;
- `nnx.value_and_grad` differentiates with respect to `nnx.Param` only, while the update of
  the statistics, a side effect of calling the model inside `loss_fn`, is carried out of the
  transformation and written to the real model by `nnx.jit` (the split, run, merge mechanism
  of lab 07);
- a checkpoint must contain them. Saving only `nnx.state(model, nnx.Param)` produces a model
  that evaluates with initial statistics (mean 0, variance 1).

In pure JAX the forward function would have to return the new statistics as an extra output
and the training loop would have to thread them through. That bookkeeping is the main thing
NNX removes here.

### Two mode flags

`nnx.BatchNorm` has the flag `use_running_average`; `nnx.Dropout` has `deterministic`. They
are independent, and a model with both layers needs both set:

| | `deterministic` | `use_running_average` |
|---|---|---|
| Training view | `False` (dropout active) | `False` (batch statistics, averages updated) |
| Evaluation view | `True` | `True` (running averages, nothing updated) |

`nnx.view(model, deterministic=..., use_running_average=...)` builds each view; both share
the model's variables.

**In the notebook:** the three notes under "The model: a small ResNet", and section "Train
and eval steps" with the check that the running mean changes after one step.

## 3. Data: normalization, augmentation and Grain

### Per-channel normalization

Each image is scaled to $[0, 1]$ and then standardized per colour channel,
$x' = (x - \text{mean}_c) / \text{std}_c$, with the mean and standard deviation of the
CIFAR-10 training set for each of the three channels. Inputs then have roughly zero mean and
unit variance per channel, which is the scale the initialization expects. The same constants
must be applied at test time. For display the notebook inverts the transformation.

### Augmentation

CIFAR-10 has 50,000 training images, which a network of this size can memorize. Augmentation
applies random transformations that change the pixels but not the label, so the model rarely
sees exactly the same input twice.

The notebook uses the standard pair for CIFAR:

1. **Pad and random crop.** The image is padded by 4 pixels on each side to `40 x 40`, with
   `mode="reflect"` (the border is mirrored rather than filled with a constant), and a
   `32 x 32` window is cut at a random offset. The offset is drawn from
   $\{0, \dots, 8\}$ on each axis, so there are $9 \times 9 = 81$ possible crops; offset
   $(4, 4)$ returns the original. The effect is a random shift of up to 4 pixels in any
   direction.
2. **Horizontal flip** with probability 0.5.

Together that is $81 \times 2 = 162$ variants per image. A vertical flip is not used: an
upside-down ship is not a typical ship. An augmentation must preserve the label to help.

![Four panels: the original synthetic image, the reflect-padded 40 by 40 image with the original and crop windows outlined, the cropped image, and the flipped crop](figures/augmentation.png)

*The augmentation steps on a synthetic image. The crop window (solid) is offset from the
original position (dashed), so the object shifts and a strip of mirrored border enters the
frame. The final panel shows the horizontal flip.*

Augmentation is applied to the training set only. The test set is evaluated as stored.

### Why Grain, and why the seeds

A Grain `MapDataset` is a lazy, indexable chain: element $i$ of
`source.shuffle(seed).random_map(fn, seed).batch(n)` is computed on demand from the seed and
the index. `random_map` passes the function a NumPy generator derived from the seed and the
position of the example, so the augmentation of a given element is random across elements
but identical every time that element is requested. Two properties follow:

- **Reproducibility and resumption.** The data order and every augmentation are functions of
  `(seed, index)`. A run stopped at step $k$ can be resumed at the same position with the
  same data, which is the data-side half of an exact resume.
- **A new seed per epoch.** The notebook builds `train_dataset(epoch_seed=epoch)`, so every
  epoch has a different shuffle and different crops. Reusing one seed would repeat the same
  162-way choice for each image in every epoch and lose most of the benefit.

`drop_remainder=True` on the training set keeps every batch at 128 examples: 50,000 images
give $\lfloor 50000 / 128 \rfloor = 390$ steps per epoch and 80 images are left out of each
epoch. A fixed batch shape avoids a second compilation and keeps the batch statistics
comparable. The test set uses `drop_remainder=False` because every example must be scored;
its last batch is smaller and costs one extra compilation of the eval step.

**In the notebook:** section "Data with Grain" and the before-and-after augmentation grid.

## 4. Optimizer, schedule and metrics

The optimizer is a chain of two Optax transformations, applied in order to the gradient:
`optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(schedule, weight_decay=5e-4))`.

### Gradient clipping by global norm

Let $g$ be the gradient of all parameters taken as one long vector, and
$\lVert g \rVert = \sqrt{\sum_i g_i^2}$ its norm over every parameter of the model. Clipping
with threshold $c$ rescales the whole vector when it is too long:

$$
g \leftarrow g \cdot \min\left(1, \frac{c}{\lVert g \rVert}\right)
$$

Example: two parameter arrays with norms 3 and 4 have global norm $\sqrt{9 + 16} = 5$. With
$c = 1$ both are multiplied by $0.2$, to norms 0.6 and 0.8. The direction is unchanged; only
the length is capped. This differs from clipping each value separately, which changes the
direction. Clipping protects against the occasional batch with a very large gradient.

### AdamW

Adam's moment estimates and bias correction are derived in the theory document of lab 07.
The decoupled weight decay shrinks every parameter by the factor $(1 - \eta_t \lambda)$ per
step in addition to the Adam step, with $\lambda = 5 \times 10^{-4}$ here and $\eta_t$ the
current learning rate. Since the decay is multiplied by $\eta_t$, it follows the schedule
too.

By default the decay applies to all parameters, including the batch-norm scales and biases.
Shrinking a batch-norm scale towards zero is rarely what you want, so many training recipes
exclude normalization parameters and biases; exercise 3 builds that mask.

### Warmup and cosine decay

A schedule is a function from the step number $t$ to a learning rate $\eta_t$.
`optax.warmup_cosine_decay_schedule` has two phases. With peak value $\eta_{max}$, initial
value 0, final value 0, $T_w$ warmup steps and $T$ steps in total:

$$
\eta_t =
\begin{cases}
\eta_{max} \, \dfrac{t}{T_w} & t < T_w \\
\dfrac{\eta_{max}}{2} \left( 1 + \cos\left( \pi \, \dfrac{t - T_w}{T - T_w} \right) \right) & T_w \le t \le T
\end{cases}
$$

and $\eta_t$ stays at the final value for $t > T$. Note that `decay_steps` in Optax is the
total length $T$ including the warmup, not the length of the cosine phase.

- **Warmup.** At the start the weights are random, the batch-norm statistics have not
  converged and Adam's second-moment estimate rests on a few gradients. Large steps taken on
  that information can damage the run. A linear ramp gives those estimates time to settle.
- **Cosine decay.** A high rate early covers distance; a low rate late lets the weights
  settle into a minimum instead of bouncing around it. The cosine is flat at both ends and
  steepest in the middle, so the rate stays near the peak for a while and approaches zero
  gently.

With the notebook's full-size settings, $T = 8 \times 390 = 3120$ steps,
$T_w = 3120 // 20 = 156$ and $\eta_{max} = 2 \times 10^{-3}$. Some values: at $t = 78$ the
rate is $2 \times 10^{-3} \times 78/156 = 1 \times 10^{-3}$; at $t = 156$ it is the peak; at
$t = 1638$, halfway through the cosine phase, the cosine is $\cos(\pi/2) = 0$ and the rate is
$1 \times 10^{-3}$; at $t = 3120$ it is 0.

![Learning rate against training step: a linear ramp over the first 156 steps to 0.002, then a cosine curve down to zero at step 3120, with epoch boundaries marked](figures/lr_schedule.png)

*The schedule defined by the formula above with the constants of the notebook's full-size
configuration (390 steps per epoch, 8 epochs). The notebook plots the same function by
evaluating the Optax schedule.*

One consequence: any optimizer step taken after step $T$ uses a learning rate of 0, so it
leaves the parameters unchanged (the Adam moments and the batch statistics still update). To
continue training beyond the planned length you need a new schedule.

**In the notebook:** section "Optimizer, schedule and metrics" and the schedule plot.

## 5. Train and eval steps

The training step has the same three lines as in lab 07: compute loss and gradients with
`nnx.value_and_grad`, apply them with `optimizer.update(model, grads)`, update the metrics.
What is new happens inside the forward pass: every `nnx.BatchNorm` in the training view
overwrites its running mean and variance. After one call of `train_step` the notebook checks
that `model.stem_norm.mean` has changed, although no line of the step assigns to it.

The loss is the softmax cross-entropy of lab 07. With ten balanced classes, an untrained
model should start near $\ln 10 = 2.303$ and 10% accuracy.

The train and test numbers of an epoch are measured under different conditions: the train
metrics use augmented images, dropout, batch statistics, and weights that change during the
epoch; the test metrics use clean images, no dropout, running averages and the weights at the
end of the epoch. They are useful as trends, not as a like-for-like comparison.

**In the notebook:** sections "Train and eval steps" and "The training loop", with the loss
and accuracy curves and the per-class accuracy bar chart.

## 6. Checkpointing with Orbax

### What must be saved

To continue a run as if it had never stopped, every array that changes during training must
be restored:

| State | Where it lives | If it is missing after a restore |
|---|---|---|
| Weights, batch-norm $\gamma$ and $\beta$ | `nnx.Param` in the model | nothing was learned |
| Running mean and variance | `nnx.BatchStat` in the model | evaluation normalizes with the initial statistics |
| Adam moments $m$ and $v$ | optimizer state | the first steps after resuming use moments reset to zero |
| Step count | optimizer state | the schedule restarts at step 0, with a second warmup |
| Position in the data | seed and step, with a deterministic pipeline | examples are repeated or skipped |

The notebook saves `{"model": nnx.state(model), "optimizer": nnx.state(optimizer)}`.
`nnx.state(model)` without a filter contains both `Param` and `BatchStat` variables, and the
optimizer state contains the moments and the step count that drives the schedule.

### How saving and restoring work

An Orbax `CheckpointManager` writes one checkpoint per call of `save(step, ...)` into a
directory, and applies a retention policy. The notebook passes `max_to_keep=2` together with
`best_fn` and `best_mode="max"`, which makes the policy "keep the two checkpoints with the
highest test accuracy" rather than "keep the two most recent". Saving can happen in the
background; `wait_until_finished()` blocks until the files are complete.

A checkpoint stores arrays and their tree structure, not the Python classes. Restoring
therefore needs a **template**: a pytree with the target structure and types.
`ocp.args.StandardRestore(template)` uses it to rebuild the tree, and `nnx.update(model,
restored["model"])` writes the arrays into an existing object. The consequence is the same as
in lab 07: you first construct the model and the optimizer with the same architecture and
the same optimizer chain, and then restore into them. If the architecture differs, the
structures do not match and the restore fails.

The notebook's test is the right one for any checkpointing code: build a new model with a
different seed, confirm it evaluates at chance, restore, and confirm that the evaluation
reproduces the saved accuracy.

**In the notebook:** sections "Checkpointing with Orbax" and "Restoring into a fresh model".

## 7. Input speed and prefetching

A training step has two costs: producing the batch (indexing, padding, cropping, stacking, in
Python and NumPy on the CPU) and the compiled forward and backward pass. On a CPU the second
dominates. On a GPU the compiled step becomes much faster and the input pipeline can become
the bottleneck: the accelerator waits for data.

The remedy is to prepare batches in parallel with training. `to_iter_dataset()` turns the
indexable dataset into a stream and `mp_prefetch` runs the pipeline in worker processes that
fill a buffer. This only helps if the pipeline is the bottleneck, and workers cost memory and
start-up time. So measure first: time one epoch of iterating the dataset alone and compare it
with one epoch of training, as the notebook does.

**In the notebook:** section "Faster input: prefetching".

## How it maps to PyTorch / Keras

| Concept | PyTorch | Keras | Flax NNX / JAX ecosystem |
|---|---|---|---|
| Image layout | `NCHW` | `NHWC` | `NHWC` |
| Convolution | `nn.Conv2d(3, 32, 3, padding=1, bias=False)` | `Conv2D(32, 3, padding="same", use_bias=False)` | `nnx.Conv(3, 32, (3, 3), use_bias=False, rngs=rngs)` |
| Batch norm | `nn.BatchNorm2d(32, momentum=0.1)` | `BatchNormalization(momentum=0.9)` | `nnx.BatchNorm(32, momentum=0.9, rngs=rngs)` |
| Running statistics | buffers (`register_buffer`) | non-trainable weights | `nnx.BatchStat` variables |
| List of layers | `nn.ModuleList` | Python list attribute | `nnx.List` |
| Train / eval | `model.train()` / `model.eval()` | `training=` argument | views with `deterministic` and `use_running_average` |
| Dataset | `Dataset` with `__getitem__` | `tf.data` or `PyDataset` | any object with `__len__` and `__getitem__`, wrapped by `grain.MapDataset.source` |
| Loader | `DataLoader(shuffle=True, batch_size=128, drop_last=True)` | `.shuffle().batch()` | `.shuffle(seed).random_map(fn, seed).batch(128, drop_remainder=True)` |
| Workers | `num_workers=2` | `tf.data` parallelism | `.to_iter_dataset().mp_prefetch(...)` |
| Schedule | `torch.optim.lr_scheduler`, stepped by hand | schedule object in the optimizer | an Optax schedule passed as the learning rate |
| Clipping | `clip_grad_norm_` before `step` | `global_clipnorm=` | `optax.clip_by_global_norm` in the chain |
| Checkpoint | `torch.save({"model": ..., "optim": ...})` | `ModelCheckpoint` callback | Orbax `CheckpointManager` on `nnx.state(...)` |

## Common misunderstandings

- **"Batch norm does the same thing in training and evaluation."** It uses the statistics of
  the current batch in training and the running averages in evaluation. Evaluating in
  training mode makes a prediction depend on the rest of the batch.
- **"Flax and PyTorch mean the same by `momentum`."** They are complements: Flax 0.9 equals
  PyTorch 0.1.
- **"The optimizer updates everything in the model."** It updates what `wrt` selects. The
  running statistics change only through the forward pass.
- **"A checkpoint is the parameters."** For this model it is the parameters, the batch
  statistics and, for resuming, the optimizer state.
- **"`max_to_keep=2` keeps the last two checkpoints."** With `best_fn` set, it keeps the best
  two by that metric. The latest step on disk is then not necessarily the last step trained.
- **"`decay_steps` is the length of the cosine phase."** In
  `optax.warmup_cosine_decay_schedule` it is the total number of steps including warmup.
- **"Clipping by global norm clips each gradient array."** It computes one norm over all
  parameters and rescales them all by the same factor.
- **"Train and test curves of the same epoch are directly comparable."** The train metrics
  include augmentation, dropout, batch statistics and moving weights.
- **"More data workers always speed up training."** Only when the input pipeline is the
  bottleneck.

## References

All references are the ones listed in the notebook:

- [Flax API: Normalization](https://flax.readthedocs.io/en/latest/api_reference/flax.nnx/nn/normalization.html): `nnx.BatchNorm` and its `momentum` and `use_running_average` arguments.
- [Grain: Dataset basics](https://google-grain.readthedocs.io/en/latest/tutorials/dataset_basic_tutorial.html): `MapDataset`, `IterDataset` and prefetching.
- [Orbax: Checkpointing PyTrees of Arrays](https://orbax.readthedocs.io/en/latest/guides/checkpoint/checkpointing_pytrees.html) and [`CheckpointManager`](https://orbax.readthedocs.io/en/latest/api_reference/checkpoint.checkpoint_manager.html): saving, keeping the best, restoring.
- [Optax: Optimizer Schedules](https://optax.readthedocs.io/en/latest/api/optimizer_schedules.html): `warmup_cosine_decay_schedule` and the other schedules.
- [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385): He et al., the ResNet paper.
- [Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift](https://arxiv.org/abs/1502.03167): Ioffe and Szegedy.
- [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101): Loshchilov and Hutter, the AdamW paper.
- [SGDR: Stochastic Gradient Descent with Warm Restarts](https://arxiv.org/abs/1608.03983): Loshchilov and Hutter, the origin of cosine learning-rate decay.
- [The CIFAR-10 dataset](https://www.cs.toronto.edu/~kriz/cifar.html): Krizhevsky's dataset page, with the [technical report](https://www.cs.toronto.edu/~kriz/learning-features-2009-TR.pdf).
