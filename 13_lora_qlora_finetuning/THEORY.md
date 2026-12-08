# 13 · LoRA and QLoRA fine-tuning — Theory

This is the companion to the notebook `13_lora_qlora_finetuning.ipynb`. The notebook
teaches a small chat model to turn coffee orders into JSON with one exact schema, by
training LoRA adapters with Tunix's `PeftTrainer`, and then repeats the exercise on
4-bit base weights (QLoRA). This document develops the mathematics behind each step:
the objective, the low-rank update and its gradients, the parameter counts, the masked
loss, and NF4 quantization.

## What this document covers

- Supervised fine-tuning as maximum likelihood, and why the metric is not the loss.
- Fixed shapes: choosing `MAX_LENGTH` and what padding costs.
- LoRA: the update $W + \frac{\alpha}{r} A B$, why $B$ starts at zero, the gradients,
  what the rank and $\alpha$ control, and which modules to adapt.
- How Qwix attaches adapters to an existing model, and what the trainer then trains.
- Parameter counts, with worked numbers for Qwen2.5-0.5B.
- The completion-masked loss, derived from the default loss, including the one-position
  shift.
- The optimizer chain the notebook uses: clipping, AdamW, warmup and cosine decay.
- NF4 quantization and QLoRA: the levels, the scale per tile, the error, and what the
  memory saving really is.
- Saving an adapter, and merging it into the base weights.

## 1. Supervised fine-tuning

### The objective

A language model assigns a probability to the next token given the tokens before it
(notebook 12, theory section 2). **Supervised fine-tuning (SFT)** starts from pretrained
weights $\theta_0$ and continues training on pairs (prompt, answer) with the same
objective as pretraining: maximise the log-probability of the text you want. For one
sequence $x_1, \dots, x_L$ made of a prompt followed by an answer, the per-token loss at
position $t$ is the negative log-likelihood of the next token,

$$
\ell_t(\theta) = -\log p_\theta(x_{t+1} \mid x_1, \dots, x_t) ,
$$

and the training loss is a weighted average of the $\ell_t$. Which positions get weight
is the subject of section 5.

Nothing else changes with respect to the training loop of notebook 10. What is new is
*which parameters move*. Full fine-tuning updates all of $\theta$; parameter-efficient
fine-tuning (PEFT) freezes $\theta_0$ and trains a small set of new parameters $\phi$
that modify the model's behaviour. LoRA is one way to define $\phi$.

### Loss and metric are different questions

The loss averages $-\log p$ over answer tokens. It tells you how training is going. It
does not tell you whether the output is usable: an answer whose every token has
probability 0.95 except for one wrong key name has a low loss and is still wrong for a
program that parses it. The notebook therefore measures the task directly, with greedy
generation followed by two strict checks: the text parses as a JSON object (*valid
JSON*), and the parsed object equals the target (*exact match*). Exact match is
all-or-nothing per example, so it moves late and sharply, after the loss has already
fallen a long way.

The evaluation orders are disjoint from the training orders. That is what lets a high
exact match be read as "learned the mapping" and not "memorised strings".

**In the notebook:** sections "The pieces", "The task: coffee orders to JSON" and "The
metric, and the model before training".

## 2. Fixed shapes and `MAX_LENGTH`

JAX compiles the training step for one array shape (notebook 03). Every batch must
therefore be `[BATCH_SIZE, MAX_LENGTH]`, and shorter examples are padded. The choice of
`MAX_LENGTH` has two failure modes:

- **Too small.** An example longer than `MAX_LENGTH` has to be truncated. If the cut
  falls inside the answer, the model is trained to produce answers without their ending,
  including without the end-of-turn token.
- **Too large.** Padding positions are computed and then masked out. Self-attention cost
  grows with the square of the length, the rest of the model linearly, so a `MAX_LENGTH`
  twice the necessary size costs between two and four times the compute per step for
  nothing.

The notebook tokenizes the whole dataset first, plots the three length distributions
(prompt, answer, total) and asserts that the longest total fits. Do this before
choosing the number, not after a confusing training run.

The training text for one example is the templated prompt, then the answer, then
`<|im_end|>`. That final token is part of the answer on purpose: the model learns to
stop only if stopping is in the training data.

**In the notebook:** the length histogram at the end of "The task: coffee orders to
JSON".

## 3. LoRA: a low-rank update next to a frozen matrix

### The reparameterisation

Take one weight matrix of the pretrained model, $W \in \mathbb{R}^{n \times m}$, used as
$y = xW$ for a row vector $x \in \mathbb{R}^{1 \times n}$ (the Flax convention: a
`Linear` kernel has shape `(in, out)`, so $n$ is the input size and $m$ the output
size). Full fine-tuning would learn an update $\Delta W$ of the same shape and use
$W + \Delta W$.

LoRA restricts the update to a product of two thin matrices:

$$
\Delta W = \frac{\alpha}{r}  A B, \qquad A \in \mathbb{R}^{n \times r}, \quad B \in \mathbb{R}^{r \times m}, \quad r \ll \min(n, m) ,
$$

so that the layer computes

$$
y = xW + \frac{\alpha}{r}  (xA)B .
$$

$W$ is frozen. Only $A$ and $B$ are trained. The symbols:

- $r$ is the **rank**. $AB$ is a product through an $r$-dimensional space, so
  $\operatorname{rank}(AB) \le r$: every row of $\Delta W$ is a combination of the $r$
  rows of $B$.
- $\alpha$ is a fixed scalar. Only the ratio $s = \alpha / r$ enters the computation.

The adapter is a bottleneck beside the layer: $xA$ compresses the input to $r$ numbers
and $B$ expands them to the output size.

```mermaid
flowchart LR
    X["input x (n values)"] --> W["frozen W (n x m), optionally stored as NF4 codes"]
    X --> A["A (n x r), trained"]
    A --> B["B (r x m), trained, starts at zero"]
    B --> S["multiply by alpha / r"]
    W --> ADD(("+"))
    S --> ADD
    ADD --> Y["output y (m values)"]
```

![Heatmaps of a 12 by 2 matrix A, a 2 by 16 matrix B and their 12 by 16 product, next to a bar chart of singular values showing that the product has only two non-zero ones](figures/low_rank_update.png)

*A rank-2 update of a 12 by 16 matrix. The product has 192 entries but only two non-zero
singular values, and it is fully described by the 56 numbers in $A$ and $B$.*

### Why a low rank can be enough

A pretrained model already represents language; the fine-tuning task asks for a small
change of behaviour. The hypothesis behind LoRA, supported by the experiments in the
paper and by earlier work on the *intrinsic dimension* of fine-tuning, is that the
useful $\Delta W$ lies close to a low-dimensional subspace. If that holds, forcing
$\Delta W$ to have rank $r$ loses little. It is a hypothesis about the task, not a
theorem: a task far from what the model knows may need a higher rank or more modules.

### Initialisation: the model starts unchanged

$A$ is initialised with random values and $B$ with zeros. Then $AB = 0$ and the adapted
model computes exactly what the base model computes. Training starts from the pretrained
function, not from a perturbed one. The notebook checks this by comparing logits of the
base and the adapted model before training.

Both cannot be zero. To see why, compute the gradients. Let $g = \partial L / \partial y \in \mathbb{R}^{1 \times m}$
be the gradient of the loss with respect to the layer's
output and $s = \alpha / r$. From $y = xW + s(xA)B$:

$$
\frac{\partial L}{\partial B} = s  (xA)^\top g \in \mathbb{R}^{r \times m}, \qquad
\frac{\partial L}{\partial A} = s  x^\top (g B^\top) \in \mathbb{R}^{n \times r} .
$$

At initialisation $B = 0$, so $\partial L / \partial A = 0$ while
$\partial L / \partial B = s(xA)^\top g$ is generally not zero, because $A$ is random.
The first step moves only $B$; once $B \ne 0$, $A$ receives gradient too. With
$A = B = 0$ both gradients would vanish and nothing would ever move.

### A worked example

Take $n = 3$, $m = 2$, $r = 1$, $\alpha = 2$ (so $s = 2$), with

$$
x = \begin{pmatrix} 1 & 2 & 0 \end{pmatrix}, \qquad
A = \begin{pmatrix} 0.5 \\ -1 \\ 2 \end{pmatrix}, \qquad
B = \begin{pmatrix} 0 & 0 \end{pmatrix} .
$$

Before training, $xA = 0.5 - 2 + 0 = -1.5$ and $(xA)B = (0, 0)$: the output is $xW$.
Suppose training moves $B$ to $(0.2, -0.1)$. Then the adapter contributes

$$
s  (xA) B = 2 \times (-1.5) \times \begin{pmatrix} 0.2 & -0.1 \end{pmatrix} = \begin{pmatrix} -0.6 & 0.3 \end{pmatrix} .
$$

The equivalent weight update is

$$
\Delta W = s  A B = \begin{pmatrix} 0.2 & -0.1 \\ -0.4 & 0.2 \\ 0.8 & -0.4 \end{pmatrix} ,
$$

and $x  \Delta W = (0.2 - 0.8,  -0.1 + 0.4) = (-0.6, 0.3)$, the same result. Every
row of $\Delta W$ is a multiple of $B$: that is what rank 1 means. Three plus two
numbers describe a six-entry update.

### Rank and alpha

The **rank** sets the capacity of the update and its cost, which is linear in $r$
(section 4). Typical values are between 4 and 64.

**Alpha** sets the scale. Since only $s = \alpha / r$ matters, $\alpha$ behaves like a
multiplier on the adapter's learning rate: doubling $\alpha$ doubles the effect of a
given $A$, $B$ on the output and doubles both gradients above. The division by $r$ is
there so that changing the rank does not, to first order, force you to retune the
learning rate: with more rank-one terms in the sum $AB$, each is scaled down. The
notebook uses $\alpha = 2r$, that is $s = 2$, for every rank it tries. The setting is a
convention, not a derived optimum; what to remember is that $\alpha$ and the learning
rate are not independent knobs.

### Which modules to adapt

Each transformer block of Qwen2 has seven weight tensors: the attention projections
`q_proj`, `k_proj`, `v_proj`, `o_proj` and the MLP's `gate_proj`, `up_proj`,
`down_proj`. Any subset can receive an adapter.

- The LoRA paper studied the attention projections and found that, for a fixed parameter
  budget, adapting the query and value projections with a small rank worked well.
- The QLoRA paper found that adapting **all** linear layers of the block, MLP included,
  was needed to match full fine-tuning in its experiments.

The notebook's main run adapts all seven and its parameter plot compares "attention
only" with "attention + MLP". The trade is capacity against trainable parameters and
adapter file size; exercise 2 asks you to measure the effect on exact match.

### What Qwix does

In notebook 11 you replaced layers by hand with LoRA versions. Qwix reaches the same
result without editing the model:

1. `qwix.LoraProvider(module_path=..., rank=..., alpha=...)` holds the settings.
   `module_path` is a regular expression matched against the path of each module.
2. `qwix.apply_lora_to_model(model, provider, rngs=..., **model.get_model_input())`
   runs the model once on a small dummy input, intercepts the matrix products inside the
   modules whose path matches, and attaches the LoRA variables next to the weight they
   adapt. It returns a **new model**; the base model is untouched.
3. The new variables are named after the weight: `w_lora_a` and `w_lora_b` beside the
   `w` of an attention projection, `kernel_lora_a` and `kernel_lora_b` beside the
   `kernel` of a `Linear`. Their type is `nnx.LoRAParam`, a subclass of `nnx.Param`.

The type is what makes freezing work. `PeftTrainer` trains only the `LoRAParam`
variables when the model has any, and every `Param` otherwise. This is the filter
mechanism of notebook 11 applied for you.

Two consequences are worth knowing before they bite:

- A `module_path` that matches nothing raises no error. You get a model without
  adapters, and the trainer then trains all parameters. Check
  `sft_utils.is_lora_enabled(model)` and the trainable count.
- The interception happens at the model's top-level call. Calling a submodule of the
  adapted model directly returns its output without the adapter.

**In the notebook:** section "Adding LoRA with Qwix" and the logit check that follows.

## 4. How many parameters are trained

For a matrix with $n$ inputs and $m$ outputs, the adapter has

$$
\underbrace{n r}_{A} + \underbrace{r m}_{B} = r(n + m)
$$

values, against $n m$ for the matrix. The ratio is

$$
\frac{r(n + m)}{n m} = r \left( \frac{1}{m} + \frac{1}{n} \right) ,
$$

linear in $r$ and smaller for larger matrices. LoRA is cheapest, in relative terms,
exactly where the model is biggest.

Worked numbers for Qwen2.5-0.5B (embedding width 896, MLP hidden width 4864, 24
layers) at rank 16:

| Matrix | Shape | Full | Adapter $16(n + m)$ | Ratio |
|---|---|---|---|---|
| `gate_proj`, `up_proj` | $896 \times 4864$ | 4,358,144 | 92,160 | 2.1% |
| `down_proj` | $4864 \times 896$ | 4,358,144 | 92,160 | 2.1% |

The three MLP adapters of one layer hold $3 \times 92{,}160 = 276{,}480$ values, and the
24 layers together 6,635,520. That is 2.1% of the 313.8 million MLP weights and about
1.3% of the whole model (494 million parameters).

The attention projections are stored as three-dimensional tensors (for example
`embed_dim x num_heads x head_dim` for `q_proj`), and the size of their adapters depends
on how Qwix factorises such a tensor. If each is treated as the equivalent
two-dimensional matrix ($896 \times 896$ for `q_proj` and `o_proj`, $896 \times 128$ for
`k_proj` and `v_proj`), the formula gives $16 \times (1792 + 1024 + 1024 + 1792) = 90{,}112$
per layer and about 2.2 million in total. Treat that as an estimate: the
notebook prints the actual shapes of the LoRA variables of the first layer and counts
the trainable parameters exactly.

![Left: adapter size as a percentage of the adapted matrix against rank, on log axes, for three matrix shapes. Right: number of trainable values for one 896 by 4864 matrix, full and at ranks 64, 16 and 4](figures/lora_parameter_cost.png)

*Left: $r(n+m)/(nm)$ for three matrix shapes that occur in this model. The small
$896 \times 128$ matrix reaches 100% near rank 128: beyond $r = nm/(n+m)$ an adapter has
more values than the matrix it adapts. Right: counts for one MLP projection.*

**In the notebook:** subsection "How many parameters are trained".

## 5. The completion-masked loss

### The default loss

`PeftTrainer`'s default loss is the next-token cross-entropy over every non-padding
token. With an input mask $m_t \in \lbrace 0, 1 \rbrace$ (1 for real tokens) and the
per-token loss $\ell_t$ of section 1:

$$
L_{\text{default}} = \frac{\sum_{t=1}^{L-1} m_{t+1}  \ell_t}{\sum_{t=1}^{L-1} m_{t+1}} .
$$

For instruction data this includes the prompt: the model is also trained to predict the
system message and the user's order. Those tokens are given at inference time, so
predicting them is not the skill you want, and they can be most of the sequence. If a
prompt has $P$ tokens and the answer $C$, only a share of roughly $C / (P + C)$ of the
loss terms concern the answer. The gradient is spent accordingly. (Exercise 1 measures
this share on a real batch.)

### Counting only the answer

Define a second mask $c_t$ that is 1 only on the answer tokens, end-of-turn token
included, and average over those:

$$
L_{\text{completion}} = \frac{\sum_{t=1}^{L-1} c_{t+1}  \ell_t}{\sum_{t=1}^{L-1} c_{t+1}} .
$$

The index shift is the detail to get right. The logits at position $t$ predict the token
at position $t + 1$, so the weight of $\ell_t$ is the mask value of the *target*,
$c_{t+1}$. In array terms: `logits[:, :-1]` against labels `input_tokens[:, 1:]`,
weighted by `completion_mask[:, 1:]`. Two edge cases follow:

- The **last prompt position** has weight 1. It is the position that predicts the first
  answer token, and it is the most important prediction of all: it decides how the
  answer starts.
- The **end-of-turn token** has $c = 1$ as a target, so the model is trained to emit it.
  As an input position it has weight 0, because what follows it is padding.

![A strip of schematic tokens with three rows of zeros and ones: the input mask, the completion mask, and the loss weight per position, which is the completion mask shifted left by one](figures/completion_mask.png)

*The three masks for one padded example. The loss weight at position $t$ is the
completion mask at $t + 1$.*

The prompt is not ignored by the model. It still passes through every layer and the
answer tokens attend to it; gradients flow back through those attention paths. The mask
only removes the prompt tokens as *targets*.

Dividing by $\sum c$ and not by the batch size or the sequence length keeps the loss a
per-answer-token average, comparable between batches whose answers have different
lengths, and directly readable: $e^{L}$ is the perplexity on answer tokens.

### How the trainer is wired

`PeftTrainer` accepts any pytree as a batch. Two hooks connect it to the model:

- `with_gen_model_input_fn(fn)`: `fn(batch)` returns the keyword arguments of the loss.
  This is where positions and the `[B, L, L]` causal attention mask are built from the
  input mask (notebook 12, theory section 4).
- `with_loss_fn(fn)`: `fn(model, **those_arguments)` returns the loss, here the
  completion loss.

**In the notebook:** section "Batches and the loss".

## 6. The optimizer chain

The notebook builds its optimizer from three Optax pieces (notebook 06):

1. **Global-norm clipping** at 1.0. If the norm $\lVert g \rVert$ of the whole gradient
   exceeds 1, the gradient is rescaled to $g / \lVert g \rVert$. It guards against the
   occasional very large step early in training.
2. **AdamW** with weight decay 0.01. Only the adapter variables are being updated, so
   the decay acts on $A$ and $B$, not on the frozen weights.
3. A **warmup and cosine decay schedule**. With peak rate $\eta$, warmup length $w$ and
   total length $T$:

$$
\eta_t = \begin{cases} \eta  t / w & t < w \\ \dfrac{\eta}{2} \left( 1 + \cos \dfrac{\pi (t - w)}{T - w} \right) & w \le t \le T \end{cases}
$$

The full-size run uses $\eta = 2 \times 10^{-4}$, $T = 300$ and $w = 30$. Warmup matters
for LoRA for a specific reason: at step 0, $B = 0$ and Adam's moment estimates are
empty, so the first updates are the least reliable ones.

The trainer evaluates every `eval_every_n_steps`, and its first evaluation runs before
any training step. That first point is the loss of the unmodified model, the baseline
of the curve.

**In the notebook:** section "Training with `PeftTrainer`".

## 7. QLoRA: adapters on a 4-bit base model

### The idea

LoRA makes the *trainable* part small. The frozen part still has to be in memory, and
for large models it is what fills the GPU. QLoRA stores the frozen matrices in 4 bits
per weight and trains ordinary full-precision adapters on top:

$$
y = x  \widetilde{W} + \frac{\alpha}{r}  (xA)B, \qquad \widetilde{W} = \operatorname{dequant}\big(\operatorname{quant}(W)\big) .
$$

$\widetilde{W}$ is close to $W$ but not equal. No gradient is needed for it, since it is
frozen, so the fact that rounding is not differentiable causes no difficulty. The
adapters are trained on the quantized model and can absorb part of the error that
quantization introduced.

### Quantizing with a codebook

A 4-bit code can name $2^4 = 16$ values. Quantizing a block of weights means choosing a
scale $c$ for the block and replacing each weight by the nearest of 16 levels
$q_0 < \dots < q_{15}$ in $[-1, 1]$:

$$
\text{code}_i = \arg\min_j \left\lvert \frac{w_i}{c} - q_j \right\rvert, \qquad \widetilde{w}_i = c  q_{\text{code}_i} .
$$

The simplest choice of scale, used in the QLoRA paper, is the largest absolute value in
the block, $c = \max_i \lvert w_i \rvert$, so that $w_i / c \in [-1, 1]$. What is stored
is one 4-bit code per weight and one scale per block.

Where to put the 16 levels is the design question. Evenly spaced levels are optimal for
uniformly distributed values. Trained weights are not uniform: they are concentrated
around zero, approximately like a normal distribution. **NF4** ("4-bit NormalFloat")
places the levels at quantiles of a standard normal, rescaled to $[-1, 1]$, so that each
level is used about equally often when the weights are normal. The levels are dense near
zero, where most weights are, and sparse in the tails. The construction also keeps an
exact zero among the levels.

![Left: a bell-shaped weight density with the 16 NF4 levels drawn as lines that crowd near zero, and 16 evenly spaced levels below for comparison. Right: the two staircase functions that map a normalised weight to its stored value](figures/nf4_levels.png)

*The NF4 levels published with the QLoRA paper's reference implementation, against 16
evenly spaced levels. NF4 has small steps near zero and large steps in the tails.*

### A worked example

Quantize the block $w = (0.031, -0.012, 0.004, -0.050)$.

1. Scale: $c = 0.050$. Normalised: $(0.62, -0.24, 0.08, -1.00)$.
2. Nearest NF4 levels: $0.62 \to 0.5626$ (the neighbours are $0.5626$ and $0.7230$);
   $-0.24 \to -0.2844$ (neighbours $-0.2844$ and $-0.1848$); $0.08 \to 0.0796$;
   $-1.00 \to -1.0$.
3. Restored: $(0.0281, -0.0142, 0.0040, -0.0500)$.

The errors are $(-0.0029, -0.0022, 0.0000, 0)$. The weight that defines the scale is
exact, small weights are represented finely, and the mid-range weight $0.031$ takes the
largest error because the levels are sparse there.

### The tile size

`tile_size` in Qwix is the number of weights that share one scale. It is a trade:

- A **small tile** adapts the scale to local magnitudes. One outlier weight then
  stretches the levels for only a few neighbours.
- A **large tile** has a larger maximum, so all its weights are normalised by a bigger
  number and land on a coarser grid relative to their typical size. In exchange there
  are fewer scales to store.

![Left: relative rounding error against tile size for NF4 and for evenly spaced 4-bit levels on synthetic normal weights; both grow with tile size and NF4 grows more slowly. Right: bits per weight including the scales, falling towards 4 as the tile grows](figures/nf4_tile_size.png)

*Left: rounding error on synthetic normally distributed numbers, not on model weights.
With maximum-based scaling the error grows with the tile size, and NF4 degrades more
slowly than evenly spaced levels because the stretched tails cost it less. Right: the
storage overhead of the scales, here assuming one 16-bit scale per tile.*

The notebook uses `tile_size=256` at full size.

### What the memory saving really is

Counting bits, 4-bit codes are 4 times smaller than 16-bit weights and 8 times smaller
than 32-bit weights. The notebook measures the arrays as JAX holds them and reports a
smaller ratio, for a reason worth understanding: each 4-bit code occupies one byte in
memory. The saving is therefore about 2 times against 16-bit weights and about 4 times
against 32-bit weights, minus the scales. The notebook prints the ratio for the dtype
your model was loaded with.

It also prints the largest change in the logits caused by quantization alone, before
any training. That number is not zero. QLoRA is a trade of a small error in the base
model for memory, and for a 0.5 billion parameter model on a 24 GB GPU the trade is not
needed. It starts to matter when the base model alone fills most of the memory.

### A limitation of Tunix 0.1.8

With Qwen2, NF4 works only on the MLP projections. They are standard `nnx.Linear`
layers, which Qwix handles. The attention projections are a custom `Einsum` module that
casts its weight with `jnp.astype` before using it; a quantized weight is not a plain
array, so the cast raises a `TypeError` at the first forward pass (the model itself
builds without error). The notebook demonstrates the failure and then uses two rules in
one provider:

- `qwix.LoraRule(module_path=<MLP modules>, rank=, alpha=, weight_qtype="nf4", tile_size=)`
- `qwix.LoraRule(module_path=<attention modules>, rank=, alpha=)`

Both groups get adapters; only the MLP matrices are quantized. Since the MLP holds most
of the weights outside the embedding (notebook 12), this captures most of what
quantizing the blocks could save.

The QLoRA paper contains two further techniques, double quantization of the scales and
paged optimizers, that the notebook does not use.

**In the notebook:** section "QLoRA: 4-bit frozen weights".

## 8. Saving and merging an adapter

### An adapter is a small file plus a recipe

The result of training is the set of `LoRAParam` arrays. The notebook writes them to a
`safetensors` file as a flat dictionary keyed by the variable's path. The file is not
usable alone. To load it you rebuild the same structure (the base model, then
`apply_lora_to_model` with the **same** rank and `module_path`) and write the arrays
into it. A different rank gives different shapes; different modules give different
keys. The random seed used to build the structure does not matter, because every $A$
and $B$ is overwritten.

### Merging

For deployment the adapter can be folded into the weights:

$$
W_{\text{merged}} = W + \frac{\alpha}{r}  A B .
$$

The merged model has the original architecture and no extra cost at inference. Qwix
computes the update as `tensordot(A, B, axes=1)`, a contraction of the last axis of
$A$ with the first axis of $B$, which is the matrix product for two-dimensional weights
and extends to the three-dimensional attention tensors.

Merging is exact in real arithmetic and approximate in floating point. `bfloat16` has 7
fraction bits, so neighbouring representable values differ by a relative $2^{-7}$,
about 0.8 percent. An update much smaller than that, relative to the weight it is added to, is
partly or wholly rounded away. During training the adapter avoids this problem because
$A$ and $B$ are separate variables whose own values are represented accurately; the sum
$W + sAB$ is never stored. This is why adapters are kept separate while training and
merged only at the end, and why the notebook's merged model matches the adapter model
only up to a rounding error that depends on the dtype.

**In the notebook:** section "Saving and loading the adapter" and exercise 4.

## How it maps to PyTorch / Keras

| Concept | PyTorch ecosystem | JAX ecosystem in this lab |
|---|---|---|
| Describe the adapters | `peft.LoraConfig(r=, lora_alpha=, target_modules=)` | `qwix.LoraProvider(module_path=, rank=, alpha=)` |
| Select modules | list of module name suffixes | one regular expression on the module path |
| Add adapters | `peft.get_peft_model(model, config)`, wraps the model | `qwix.apply_lora_to_model(model, provider, ...)`, returns a new model |
| Weight layout | `nn.Linear.weight` is `(out, in)`, $y = W x$ | `nnx.Linear.kernel` is `(in, out)`, $y = xW$ |
| Mark trainable parameters | `requires_grad=False` on the base | variable type: `nnx.LoRAParam` is trained, the rest is not |
| 4-bit base weights | `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4")` at load time | `weight_qtype="nf4"` on a LoRA rule, applied to the modules the rule matches |
| Training loop | `transformers.Trainer` / `trl.SFTTrainer` | `tunix.PeftTrainer(model, optax_tx, TrainingConfig(...))` |
| Loss on answers only | labels set to `-100` on prompt tokens | a `completion_mask` and a custom loss via `with_loss_fn` |
| Dynamic padding | collator pads each batch to its longest row | one fixed `MAX_LENGTH`, to compile once |
| Save the adapter | `model.save_pretrained(dir)` | the `LoRAParam` arrays in a `safetensors` file (written by hand here) |
| Merge | `model.merge_and_unload()` | add `alpha / rank * tensordot(A, B, axes=1)` to each weight (exercise 4) |

## Common misunderstandings

- **"LoRA makes the model smaller or faster."** It makes the *trainable state* and the
  saved result small. The forward pass still runs every frozen matrix, plus the
  adapters. Memory for activations and for the frozen weights is unchanged.
- **"QLoRA quantizes the adapters."** The adapters stay in full precision. Only the
  frozen matrices are stored as 4-bit codes.
- **"4 bits means 8 times less memory than float32."** In storage, close to it. As the
  notebook measures in memory, each code takes a byte, so the ratio is about 4.
- **"Quantization is lossless once the adapters are trained."** The base model is
  changed by rounding. The adapters learn on top of the changed model and may
  compensate; nothing guarantees they recover it.
- **"A higher rank is always better."** Capacity grows, and so do the parameter count
  and the risk of fitting noise in a small dataset. For a narrow task a small rank is
  often enough; measure it.
- **"Alpha is a second rank."** It is a scale. With $\alpha$ tied to $r$ as in the
  notebook, the multiplier $\alpha / r$ is constant.
- **"Both adapter matrices start at zero."** Then no gradient would ever flow. One is
  random and the other is zero, so the product is zero and training can still start.
- **"The default loss trains on the answer."** It trains on every non-padding token,
  prompt included.
- **"A low loss means the task is solved."** The loss is an average of token
  log-probabilities. Exact match asks whether the whole output is right.
- **"If the regular expression is wrong I will get an error."** You get a model without
  adapters and a trainer that updates all the parameters.
- **"An adapter file is a model."** It is a set of arrays that only make sense with the
  same base model and the same LoRA settings.

## References

From the notebook:

- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685): Hu et al.
- [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314): Dettmers et al., NF4 quantization and training adapters on a 4-bit model.
- [Qwix on GitHub](https://github.com/google/qwix) and the [Qwix documentation](https://qwix.readthedocs.io/en/latest/): the quantization and LoRA library used here.
- [Tunix on GitHub](https://github.com/google/tunix) and the [Tunix documentation](https://tunix.readthedocs.io/en/latest/): `PeftTrainer`.
- [Flax API: LoRA](https://flax.readthedocs.io/en/latest/api_reference/flax.nnx/nn/lora.html): `nnx.LoRAParam`, the variable type the trainer selects.
- [Optax optimizers](https://optax.readthedocs.io/en/latest/api/optimizers.html): `adamw` and the schedules.
- [Safetensors](https://huggingface.co/docs/safetensors/index): the adapter file format.
- [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct): the model card.

Added for this document:

- [Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning](https://arxiv.org/abs/2012.13255): Aghajanyan et al., the low-dimensional view of fine-tuning that LoRA builds on.
- [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101): Loshchilov and Hutter, AdamW.
