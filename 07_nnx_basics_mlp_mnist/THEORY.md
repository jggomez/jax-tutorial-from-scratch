# 07 · Flax NNX basics: an MLP on MNIST — Theory

This document is the companion to the notebook `07_nnx_basics_mlp_mnist.ipynb`. The notebook
shows the Flax NNX workflow in code. This text explains what the code computes and why: the
mathematics of the model, the loss and the optimizer, and the mechanism that lets an object
with mutable attributes run inside JAX transformations that only accept pure functions.

## What this document covers

- What NNX adds on top of the pytrees of Part 1, and what it does not change.
- The multilayer perceptron as a function, its parameter count and its initialization.
- Softmax and cross-entropy, with the gradient derived step by step.
- Dropout, the "inverted" scaling, and why train and eval modes exist.
- AdamW: the update rule, bias correction and decoupled weight decay.
- How `nnx.jit` and `nnx.value_and_grad` turn stateful code into pure functions
  (split, run, merge), and how to do the same by hand.
- What a checkpoint contains.

## 1. Why NNX: objects on top of pytrees

Part 1 of the course trained models as pure functions: `loss(params, batch)` takes a pytree of
arrays and returns a number, `jax.grad` differentiates it, and an update step returns a new
pytree. Nothing is modified in place. That style is what makes `jit`, `grad` and `vmap`
composable, but for a real model the bookkeeping grows: parameters, optimizer state, random
keys, batch-norm statistics and metrics all have to be passed in and returned.

Flax NNX keeps that functional core and puts a thin object layer over it. A model is a Python
object whose attributes are layers; a layer holds its arrays in `nnx.Variable` objects (for
example `nnx.Param`); and calls such as `optimizer.update(model, grads)` change those
variables in place. The arrays inside are still immutable JAX arrays. What mutates is the
Python reference held by each `Variable`: an update replaces the array a variable points to.

Two consequences follow from JAX having no hidden global state:

- **Shapes are explicit.** `nnx.Linear(784, 256, rngs=rngs)` creates its `(784, 256)` kernel
  when it is constructed. There is no lazy shape inference on the first call, so the input
  size is always an argument.
- **Randomness is explicit.** Initialization draws random numbers, so every layer constructor
  takes `rngs`. An `nnx.Rngs(seed)` object holds a key and a counter; each request produces a
  new key derived from them and advances the counter. It is the `key, subkey = split(key)`
  idiom of notebook 04 packaged as an object, and because the counter is a variable, NNX can
  track it across a compiled call like any other state.

**In the notebook:** section "Why NNX" (the PyTorch comparison table).

## 2. The model: a multilayer perceptron

### The function

An image is a `28 x 28` array, flattened into a vector $x \in \mathbb{R}^{784}$. The model
applies two hidden layers and an output layer:

$$
h_1 = \mathrm{ReLU}(x W_1 + b_1), \qquad
h_2 = \mathrm{ReLU}(h_1 W_2 + b_2), \qquad
z = h_2 W_3 + b_3
$$

Here $W_1 \in \mathbb{R}^{784 \times 256}$, $W_2 \in \mathbb{R}^{256 \times 256}$ and
$W_3 \in \mathbb{R}^{256 \times 10}$ are the kernels, $b_k$ are the biases,
$\mathrm{ReLU}(a) = \max(0, a)$ is applied element by element, and $z \in \mathbb{R}^{10}$
holds the **logits**, one unnormalized score per digit. Dropout is applied to $h_1$ and $h_2$
during training (section 6).

Note the order $x W$: Flax stores a kernel with shape `(in_features, out_features)` and
multiplies the input from the left. PyTorch stores `nn.Linear.weight` as
`(out_features, in_features)` and computes $W x$. The two are transposes of each other, which
matters as soon as you copy weights between frameworks (notebook 11 does).

Without the nonlinearity the three layers would collapse into one: $((x W_1) W_2) W_3 = x (W_1 W_2 W_3)$
is a single linear map. ReLU is what lets the network represent functions that a linear
classifier cannot.

### Counting parameters

A linear layer from $m$ inputs to $n$ outputs has $m n$ kernel entries and $n$ biases.

| Layer | Kernel | Bias | Total |
|---|---|---|---|
| `linear1` (784 to 256) | 200,704 | 256 | 200,960 |
| `linear2` (256 to 256) | 65,536 | 256 | 65,792 |
| `out` (256 to 10) | 2,560 | 10 | 2,570 |
| Sum | | | 269,322 |

The notebook computes the same number from the model with
`sum(leaf.size for leaf in jax.tree.leaves(nnx.state(model, nnx.Param)))`. Dropout has no
parameters.

### Initialization

`nnx.Linear` initializes the kernel with LeCun normal and the bias with zeros. LeCun normal
draws each entry from a (truncated) normal distribution with mean 0 and variance
$1 / \text{fan-in}$, where fan-in is the number of inputs $m$.

The reason for the $1/m$ factor: if the inputs $x_j$ are independent with mean square
$\mathbb{E}[x_j^2] = q$ and the weights are independent with variance $\sigma^2$, the
pre-activation $a = \sum_{j=1}^{m} x_j w_j$ has variance

$$
\mathrm{Var}(a) = m \, \sigma^2 \, q
$$

Choosing $\sigma^2 = 1/m$ gives $\mathrm{Var}(a) = q$: the signal keeps its size through a
linear layer. A ReLU then sets the negative half to zero, which halves the mean square, so in
a deep ReLU network the signal shrinks by a factor of about $\sqrt{1/2}$ per layer under LeCun
initialization. He initialization uses $\sigma^2 = 2/m$ to compensate. With the two hidden
layers of this lab the difference is harmless; it becomes important with depth.

![RMS activation against depth for four kernel scales in a ReLU MLP: too small decays fast, LeCun normal decays slowly, He normal stays flat, too large grows](figures/init_scale.png)

*Size of the activations in a random ReLU MLP of width 256 as layers are stacked, for four
kernel standard deviations. He normal keeps the size constant; LeCun normal, the `nnx.Linear`
default, loses a constant factor per ReLU layer. Simulation with random inputs, not a trained
model.*

### Variables and state

Every array of the model lives in an `nnx.Variable`. `nnx.Param` is the subclass for arrays
trained by gradients; notebook 08 adds `nnx.BatchStat` for arrays updated by the forward
pass. Indexing with `[...]` returns the raw array. `nnx.state(model, nnx.Param)` collects the
variables of one kind into a nested `State` pytree whose paths are the attribute names
(`linear1.kernel`, `linear1.bias`, ...), and `nnx.to_pure_dict` strips the wrappers and
leaves a plain nested dict of arrays, the same structure as the hand-written parameter dicts
of Part 1.

**In the notebook:** section "Defining a module" and its subsection "Looking inside".

## 3. Data: batches and epochs

Each pixel is divided by 255 so that inputs lie in $[0, 1]$. Inputs of order 1 are what the
initialization analysis above assumes.

Training uses **minibatch** gradient descent. The loss of a batch $B$ is the mean of the
per-example losses, and its gradient is an unbiased estimate of the gradient over the whole
training set. An **epoch** is one pass over a random permutation of the data. With 60,000
training images and a batch size of 128, the generator in the notebook yields
$\lfloor 60000 / 128 \rfloor = 468$ full batches per epoch and drops the last 96 images of
the permutation; a different 96 are dropped each epoch.

Keeping every batch the same shape is not only a convenience. A jitted function is compiled
for the shapes it is first called with, and a batch of a different size triggers a new
compilation (notebook 03).

The same generator is used for evaluation with a batch size of 256 and no shuffling. It
drops the incomplete last batch there too: $\lfloor 10000 / 256 \rfloor = 39$ batches cover
9,984 of the 10,000 test images, so the test metrics of this notebook are computed on those
9,984 images. Notebook 08 keeps the partial test batch instead.

**In the notebook:** section "Data" (`load_mnist`, `batches`, the sample grid).

## 4. Optimizer and metrics

### From SGD to Adam

Plain stochastic gradient descent updates every parameter with the same step size $\eta$:
$\theta \leftarrow \theta - \eta \, g$, where $g$ is the minibatch gradient. If the loss is
much more curved in some directions than in others, one step size cannot suit all of them: a
value that is stable in the steep direction is slow in the flat one.

Adam keeps two running averages per parameter. At step $t$, with gradient $g_t$:

$$
m_t = \beta_1 m_{t-1} + (1 - \beta_1) \, g_t, \qquad
v_t = \beta_2 v_{t-1} + (1 - \beta_2) \, g_t^2
$$

$m_t$ is an average of recent gradients (momentum) and $v_t$ an average of their squares;
the usual defaults are $\beta_1 = 0.9$ and $\beta_2 = 0.999$. Both start at zero, which
biases them towards zero in the first steps. If the gradient were a constant $g$, unrolling
the recursion gives $m_t = (1 - \beta_1^t) \, g$, so dividing by $1 - \beta_1^t$ recovers
$g$. That is the **bias correction**:

$$
\hat m_t = \frac{m_t}{1 - \beta_1^t}, \qquad
\hat v_t = \frac{v_t}{1 - \beta_2^t}
$$

The update divides one by the square root of the other:

$$
\theta_t = \theta_{t-1} - \eta \, \frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon}
$$

Worked example for the first step, with $g_1 = 0.5$ for some parameter:
$m_1 = 0.1 \times 0.5 = 0.05$ and $\hat m_1 = 0.05 / 0.1 = 0.5$;
$v_1 = 0.001 \times 0.25 = 0.00025$ and $\hat v_1 = 0.00025 / 0.001 = 0.25$; the step is
$\eta \times 0.5 / 0.5 = \eta$. With $g_1 = 0.005$ the step is again $\eta$. The first Adam
step has size $\eta$ for every parameter regardless of the gradient scale, and later steps
stay of that order. This is why a learning rate around $10^{-3}$ works across very different
models, and why the notebook uses `1e-3` without tuning.

![Left: paths of SGD and Adam on an elongated quadratic bowl; right: loss against step for both](figures/adam_vs_sgd.png)

*SGD and Adam on a quadratic whose curvature is 40 times larger in one direction. SGD
oscillates across the steep direction and creeps along the flat one. Adam moves a similar
distance per step in both coordinates, reaches the neighbourhood of the minimum sooner, and
overshoots and circles it because its step size does not shrink with the gradient. A
two-parameter illustration, not a result of this course.*

### Weight decay, decoupled

L2 regularization adds $\frac{\lambda}{2} \lVert \theta \rVert^2$ to the loss, which adds
$\lambda \theta$ to the gradient. In SGD that is the same as shrinking the weights a little at
every step. In Adam it is not: the term $\lambda \theta$ passes through the division by
$\sqrt{\hat v_t}$, so parameters with large gradients are regularized less. **AdamW** applies
the shrinkage outside the adaptive scaling:

$$
\theta_t = \theta_{t-1} - \eta \left( \frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon} + \lambda \, \theta_{t-1} \right)
$$

`optax.adamw(1e-3)` in the notebook is this rule with Optax's default decay coefficient.

### The optimizer object

`nnx.Optimizer(model, optax.adamw(1e-3), wrt=nnx.Param)` does two things. It calls the Optax
transformation's `init` on the model's `nnx.Param` state, so it holds $m$, $v$ and the step
count as its own variables. And it records with `wrt` which kind of variable it updates.
`optimizer.update(model, grads)` then runs the Optax `update`, adds the result to the model's
parameters and stores the new optimizer state, all in place.

### Metrics

`nnx.metrics.Average("loss")` keeps a running total and a count; `nnx.metrics.Accuracy`
keeps the number of correct predictions and the number seen, where a prediction is the
argmax of the logits. `compute()` returns total divided by count, and `reset()` zeroes both.
The epoch loss is therefore the mean over all batches of the epoch. Because the totals
persist until `reset()`, forgetting to reset makes each reported number an average over
every epoch so far.

**In the notebook:** section "Optimizer and metrics".

## 5. The training step

### Softmax and cross-entropy

The logits $z \in \mathbb{R}^{K}$ ($K = 10$ classes) are turned into probabilities with the
softmax:

$$
p_k = \frac{e^{z_k}}{\sum_{j=1}^{K} e^{z_j}}
$$

For an example whose correct class is $y$, the **cross-entropy** loss is the negative log
probability given to that class:

$$
L = -\ln p_y = -z_y + \ln \sum_{j=1}^{K} e^{z_j}
$$

Minimizing the mean of $L$ over the data is maximum likelihood for a categorical model. The
second form is how it is computed in practice (a log-sum-exp), which is why
`optax.softmax_cross_entropy_with_integer_labels` takes **logits**, not probabilities:
computing the softmax first and its logarithm afterwards loses precision when a probability
underflows.

Worked example with three classes, $z = (2.0, 1.0, 0.1)$ and $y$ the first class. The
exponentials are $(7.389, 2.718, 1.105)$ with sum $11.212$, so
$p = (0.659, 0.242, 0.099)$ and $L = -\ln 0.659 = 0.417$.

Two reference values are worth remembering. A model that outputs equal logits gives
$p_y = 1/K$ and $L = \ln K$; for ten classes that is $\ln 10 = 2.303$, the loss an untrained
classifier should start near. And $L \to 0$ only as $p_y \to 1$.

![Left: the curve minus log p against p with three marked points; right: loss against logit margin for ten classes, crossing ln 10 at margin zero](figures/cross_entropy.png)

*Left: the loss of one example as a function of the probability given to the correct class.
Right: the same loss as a function of the margin between the correct logit and nine equal
wrong logits. Confidently wrong predictions cost a loss that grows linearly with the margin;
correct ones approach zero exponentially.*

### The gradient with respect to the logits

Differentiate $L = -z_y + \ln \sum_j e^{z_j}$ with respect to one logit $z_k$. The first term
contributes $-1$ if $k = y$ and $0$ otherwise. The second contributes
$e^{z_k} / \sum_j e^{z_j} = p_k$. So

$$
\frac{\partial L}{\partial z_k} = p_k - \mathbb{1}[k = y]
$$

The gradient is the predicted distribution minus the one-hot target. In the worked example it
is $(0.659 - 1, \; 0.242, \; 0.099) = (-0.341, 0.242, 0.099)$: the correct logit is pushed up
and the others down, each in proportion to the error. The entries sum to zero. Backpropagation
then carries this vector through $W_3$, the ReLUs and the earlier layers by the chain rule;
`nnx.value_and_grad` does that automatically.

### `nnx.value_and_grad`

`nnx.value_and_grad(loss_fn, has_aux=True)` differentiates `loss_fn` with respect to its
first argument, the model, and by default with respect to the model's `nnx.Param` variables.
The gradients come back as a `State` pytree with the same paths as the parameters, which is
the structure `optimizer.update` expects. `has_aux=True` tells it that `loss_fn` returns
`(loss, extra)` and that only `loss` is differentiated; the logits are passed out as the
extra value so the metrics can use them without a second forward pass.

### `nnx.jit`: split, run, merge

`jax.jit` compiles pure functions of arrays. `train_step` is not one: it takes objects and
changes them. `nnx.jit` bridges the gap in three steps.

```mermaid
flowchart TD
    A["train_step(model, optimizer, metrics, rngs, images, labels)"] --> B["nnx.split: graph definition (static) + state pytree (arrays)"]
    B --> C["jax.jit compiles a pure function: (state, images, labels) -> new state"]
    C --> D["inside: nnx.merge rebuilds temporary objects, your Python code runs on them"]
    D --> E["value_and_grad -> optimizer.update -> metrics.update mutate the temporary objects"]
    E --> F["the state of the temporary objects is split again and returned"]
    F --> G["nnx.update writes the new arrays into the real model, optimizer, metrics, rngs"]
```

The **graph definition** records the structure: classes, attribute names, which variables are
shared. It is static, hashable, and part of the compilation cache key. The **state** is a
pytree of arrays and is the traced input. After the compiled call, the returned state is
written back into the original objects, which is why the caller sees the model change even
though the compiled code was pure.

This explains two rules of the notebook. First, plain `jax.jit` on a function that mutates a
module would trace the mutation once and never propagate it to the real object, so the
`nnx.*` transformations must be used for functions that take NNX objects. Second, `rngs` is
an argument of the step: its counter is state, it advances inside the compiled function, and
the new value is written back, so the next call draws a different dropout mask.

**In the notebook:** section "The training step" (`loss_fn`, `train_step`, `eval_step`).

## 6. Train and eval modes: dropout

Dropout with rate $r$ multiplies each activation by an independent random mask during
training. Flax uses the "inverted" form: with $m_j \sim \mathrm{Bernoulli}(1 - r)$,

$$
\tilde h_j = \frac{m_j}{1 - r} \, h_j
$$

A unit is zeroed with probability $r$ and otherwise scaled up by $1/(1-r)$. The scaling makes
the expected value unchanged:

$$
\mathbb{E}[\tilde h_j] = \frac{(1 - r) \cdot h_j + r \cdot 0}{1 - r} = h_j
$$

So at evaluation time dropout can simply be switched off, with no rescaling of the weights.
With the notebook's rate $r = 0.1$, about one activation in ten is zeroed and the rest are
multiplied by $1/0.9 \approx 1.11$. The effect is regularization: the network cannot rely on
any single hidden unit, and the noisy forward passes behave like training an ensemble of
thinned networks that share weights.

![Left: sixteen activations before and after one dropout mask with rate 0.25; right: histogram of the layer mean over 20,000 masks centred on the mean without dropout](figures/dropout.png)

*Left: one dropout mask on sixteen activations (rate 0.25 so that several units are visibly
dropped; the notebook uses 0.1). Surviving units are divided by 0.75. Right: the layer mean
under 20,000 random masks. Individual masks vary, but their average equals the mean without
dropout.*

Dropout needs a random key in training and none in evaluation, and it must know which of the
two it is in. In NNX that is the `deterministic` attribute of the `nnx.Dropout` layer.
`nnx.view(model, deterministic=True)` returns a second module object with that attribute set
on every layer that has it, **sharing the same variables** as the original. The notebook
checks `train_model.linear1.kernel is eval_model.linear1.kernel`. There is no global switch to
remember to flip back, as with `model.train()` and `model.eval()` in PyTorch: you keep both
views and pass the right one to each step.

A newly built module is in training mode. Calling it without `rngs` raises a `ValueError`,
because dropout is active and has no key.

**In the notebook:** section "Train and eval modes".

## 7. The loop, and reading its curves

One epoch runs the 468 training steps, reads the accumulated metrics, resets them, runs the
evaluation steps with the deterministic view, and reads and resets again.

The train and test numbers of one epoch are not measured under the same conditions:

- the train metrics are computed with dropout on, the test metrics with dropout off;
- the train metrics average over the whole epoch, during which the weights were changing,
  while the test metrics use the weights at the end of the epoch.

Both effects make the train numbers look worse than the model at the end of the epoch really
is. A test accuracy above the train accuracy in early epochs is therefore expected and is not
a sign of an error.

**In the notebook:** section "The loop" and the loss and accuracy plot after it.

## 8. Predicting

The predicted class is $\arg\max_k z_k$. Softmax is monotonic, so the argmax of the logits
equals the argmax of the probabilities and the softmax can be skipped at prediction time.
Probabilities are only needed when you want a confidence value or want to sample.

**In the notebook:** section "Predicting" (`predict`, the grid of correct and wrong digits).

## 9. Saving and restoring

A model's learned content is its state: a pytree of arrays. The notebook saves it in three
steps: `nnx.to_pure_dict(nnx.state(model))` gives a nested dict; `jax.tree.flatten` turns
that into a list of leaves plus a structure description; `np.savez` writes the leaves.

Restoring runs the steps backwards, with one requirement: the code that defines the
architecture must build a model of the same structure first. The file holds arrays, not
code. The restored arrays are placed into the state of the new model with
`nnx.replace_by_pure_dict` and written into the object with `nnx.update`. The model the
notebook restores into is created with a different seed, so reproducing the predictions
proves that the values came from the file.

For an exact resume of training you would also save the optimizer state (section 4); notebook
08 does that with Orbax.

**In the notebook:** section "Saving and restoring".

## 10. The functional bridge by hand

`graphdef, state = nnx.split(model)` and `nnx.merge(graphdef, state)` are the two halves of
what `nnx.jit` does. Used directly, they give a pure function of a pytree:

```python
graphdef, state = nnx.split(eval_model)

@jax.jit
def pure_forward(state, images):
    return nnx.merge(graphdef, state)(images)
```

`pure_forward` is ordinary JAX: `state` can be passed to `jax.grad`, `jax.vmap`, Optax or any
library that knows nothing about Flax. The graph definition is closed over as a constant.
This is the form to use when you hand an NNX model to code that expects `(params, inputs)`.

**In the notebook:** section "Under the hood: the functional bridge".

## How it maps to PyTorch / Keras

| Concept | PyTorch | Keras | Flax NNX |
|---|---|---|---|
| Model class | `torch.nn.Module`, `forward` | `keras.Model`, `call` | `nnx.Module`, `__call__` |
| Dense layer | `nn.Linear(784, 256)`, weight `(out, in)` | `Dense(256)`, shape inferred | `nnx.Linear(784, 256, rngs=rngs)`, kernel `(in, out)` |
| Initialization randomness | global generator | global or per-layer seed | explicit `nnx.Rngs` |
| Trainable arrays | `nn.Parameter` | `trainable_weights` | `nnx.Param` |
| Gradients | `loss.backward()` fills `.grad` | `GradientTape` | `nnx.value_and_grad(loss_fn)(model, ...)` returns them |
| Optimizer step | `opt.step(); opt.zero_grad()` | `optimizer.apply(...)` | `optimizer.update(model, grads)` |
| Train / eval mode | `model.train()` / `model.eval()` | `training=True/False` argument | two views from `nnx.view(model, deterministic=...)` |
| Compilation | `torch.compile` | `jit_compile=True` | `@nnx.jit` |
| State for a checkpoint | `model.state_dict()` | `model.get_weights()` | `nnx.state(model)` |
| Dropout randomness | global generator | global generator | key drawn from the `rngs` passed to the call |

There is no `zero_grad` because gradients are returned as values and never accumulate in the
parameters.

## Common misunderstandings

- **"NNX modules are mutable, so JAX's purity rules no longer apply."** They apply inside
  every transformation. NNX satisfies them for you by splitting objects into state before the
  pure function and writing the new state back after it.
- **"`jax.jit` and `nnx.jit` are interchangeable."** `jax.jit` on a function that mutates a
  module does not propagate the mutation. Use `nnx.jit`, or split and merge by hand.
- **"The loss function should receive probabilities."** The Optax cross-entropy functions
  take logits and apply the log-softmax themselves. Applying a softmax first gives a wrong
  and less stable loss.
- **"A test accuracy above the train accuracy means a bug."** With dropout and epoch
  averaging it is the expected picture early in training (section 7).
- **"`nnx.view` copies the model."** The view shares every variable with the original.
  Training through one view changes what the other computes.
- **"Weight decay in AdamW is L2 regularization."** It is applied outside the adaptive
  scaling; the two coincide for SGD and differ for Adam.
- **"The first Adam step depends on the size of the gradient."** After bias correction it has
  size $\eta$ for every parameter; only its sign depends on the gradient.
- **"Dropout rescales at evaluation time."** Inverted dropout rescales during training, so
  evaluation is the plain network.

## References

From the notebook:

- [Flax basics](https://flax.readthedocs.io/en/latest/nnx_basics.html): the official introduction to modules, state and transformations in NNX.
- [Flax MNIST tutorial](https://flax.readthedocs.io/en/latest/mnist_tutorial.html): the same workflow on a CNN, from the Flax team.
- [Flax guide: Model Views](https://flax.readthedocs.io/en/latest/guides/view.html): how `nnx.view` sets train and eval modes.
- [`nnx.Optimizer`](https://flax.readthedocs.io/en/latest/api_reference/flax.nnx/training/optimizer.html) and [`nnx.metrics`](https://flax.readthedocs.io/en/latest/api_reference/flax.nnx/training/metrics.html): API reference for the optimizer wrapper and the metric objects.
- [Optax documentation](https://optax.readthedocs.io/en/latest/): optimizers, schedules and losses.
- [Dropout: A Simple Way to Prevent Neural Networks from Overfitting](https://jmlr.org/papers/v15/srivastava14a.html): Srivastava et al., 2014.
- [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101): Loshchilov and Hutter, the AdamW paper.
- [MNIST on the Hugging Face Hub](https://huggingface.co/datasets/ylecun/mnist): the dataset card for the data loaded here.

Added for this document:

- [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980): Kingma and Ba, the moment estimates and the bias correction of section 4.
- [Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification](https://arxiv.org/abs/1502.01852): He et al., the variance argument for initializing ReLU networks used in section 2.
