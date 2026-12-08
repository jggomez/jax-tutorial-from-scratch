# 09 · A character-level LSTM text generator — Theory

This document is the companion to the notebook `09_char_lstm_text_generator.ipynb`. The
notebook writes an LSTM cell by hand, unrolls it with `jax.lax.scan`, rebuilds the model with
Flax's recurrent layers, trains it on Tiny Shakespeare and samples text. This text develops
the theory behind those steps: the autoregressive factorization, the LSTM equations and why
their additive memory path matters, backpropagation through time and its truncation,
perplexity, and the mathematics of temperature, top-k and top-p sampling.

## What this document covers

- Language modelling as next-character prediction, and the loss that follows from it.
- The LSTM cell: equations as the notebook implements them, shapes and parameter counts.
- Unrolling a cell over time with `scan`, and what the carry is.
- Why vanilla RNN gradients vanish, why the LSTM cell state helps, and what the `+1` on the
  forget gate does.
- Gradient clipping, truncated backpropagation through time, perplexity and bits per character.
- Generation: the sampling loop as a `scan`, temperature, top-k and nucleus sampling.

## 1. The task: predicting the next character

### The autoregressive factorization

A text is a sequence of characters $x_1, x_2, \dots, x_T$ from a vocabulary of $V$ symbols.
By the chain rule of probability, any distribution over sequences can be written as a product
of next-symbol distributions:

$$
P(x_1, \dots, x_T) = \prod_{t=1}^{T} P(x_t \mid x_1, \dots, x_{t-1})
$$

A language model is a parametric function that outputs each factor: given the characters so
far, a vector of $V$ logits for the next one. Training maximizes the probability of real
text, which is the same as minimizing the average negative log-probability of each actual
next character:

$$
L = -\frac{1}{T} \sum_{t=1}^{T} \ln P_\theta(x_{t+1} \mid x_1, \dots, x_t)
$$

This is the softmax cross-entropy of labs 07 and 08, applied at every position of the
sequence with the next character as the label. One window of $T$ characters gives $T$
classification problems, which is why the targets are the inputs shifted by one:

| Position | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Input | `T` | `o` | ` ` | `b` | `e` |
| Target | `o` | ` ` | `b` | `e` | ` ` |

The logits have shape `(batch, time, vocab)` and the integer targets `(batch, time)`;
`optax.softmax_cross_entropy_with_integer_labels(...).mean()` averages over both batch and
time.

### The baseline

A model that knows nothing assigns probability $1/V$ to every character, for a loss of
$\ln V$. The notebook's vocabulary has 65 characters, so the uniform baseline is
$\ln 65 = 4.174$ nats. A freshly initialized model should start near that value; a much
higher starting loss points to an initialization or data problem, and a much lower one to a
leak of the target into the input.

**In the notebook:** sections "The task" and "Data: Tiny Shakespeare" (`encode`, `decode`,
`sample_batch`).

## 2. Data: characters, ids and windows

The vocabulary is the sorted set of distinct characters in the file; each character is mapped
to its index. There is no tokenizer to train and no unknown symbol, at the price of long
sequences: the model has to learn spelling before it can learn words.

The first 90% of the text is the training set and the last 10% the validation set. The split
is by position, not random, so that validation text is not interleaved with training text.

A training example is a window of `SEQ_LEN + 1` consecutive characters starting at a random
position: the first `SEQ_LEN` are the input and the last `SEQ_LEN` the target. There are no
epochs in this lab; each step draws a fresh random batch of windows.

Character ids are turned into vectors by an **embedding**: a table $E \in \mathbb{R}^{V \times d}$
with one learned row per character. `nnx.Embed` looks rows up by index, which equals
multiplying a one-hot vector by $E$ without building the one-hot vector.

**In the notebook:** section "Data: Tiny Shakespeare".

## 3. An LSTM by hand

### Recurrent networks and the carry

A recurrent network reads a sequence one element at a time and keeps a fixed-size summary of
what it has read. A **cell** is the function applied at each step:

$$
(\text{carry}_t, \; y_t) = \mathrm{cell}(\text{carry}_{t-1}, \; x_t)
$$

The same cell, with the same weights, is applied at every time step. The carry is the only
channel through which information from earlier characters reaches later predictions.

### The LSTM equations

An LSTM carry has two vectors of size $H$ per example: the **cell state** $c$, a memory that
is changed only by scaling and adding, and the **hidden state** $h$, the output of the step.
With input $x_t \in \mathbb{R}^{D}$, the hand-written cell of the notebook first computes all
four gate pre-activations with one affine map,

$$
a_t = x_t W_x + h_{t-1} W_h + b, \qquad
W_x \in \mathbb{R}^{D \times 4H}, \quad W_h \in \mathbb{R}^{H \times 4H}, \quad b \in \mathbb{R}^{4H}
$$

and splits $a_t$ into four vectors of size $H$, in the order $a^i, a^f, a^g, a^o$. Then:

$$
\begin{aligned}
i_t &= \sigma(a^i_t) && \text{input gate: how much of the candidate to write} \\
f_t &= \sigma(a^f_t + 1) && \text{forget gate: how much of the old memory to keep} \\
g_t &= \tanh(a^g_t) && \text{candidate values to write} \\
o_t &= \sigma(a^o_t) && \text{output gate: how much of the memory to expose} \\
c_t &= f_t \odot c_{t-1} + i_t \odot g_t \\
h_t &= o_t \odot \tanh(c_t)
\end{aligned}
$$

$\sigma(a) = 1/(1 + e^{-a})$ is the logistic sigmoid, with values in $(0, 1)$, so a gate acts
as a soft switch on each component. $\tanh$ has values in $(-1, 1)$. $\odot$ is the
element-wise product. The constant $+1$ inside the forget gate is part of the notebook's code
(`jax.nn.sigmoid(f + 1.0)`) and is explained in section 4. The notebook's prose writes the
gates as $\sigma(W [x, h])$; that is the same map with $x$ and $h$ concatenated, without
showing the bias and the offset.

A worked step with $H = 1$. Take $c_{t-1} = 0.5$ and pre-activations
$a^i = 0, \; a^f = 0, \; a^g = 1, \; a^o = 0$:

- $i = \sigma(0) = 0.5$, $f = \sigma(0 + 1) = 0.731$, $g = \tanh(1) = 0.762$, $o = 0.5$;
- $c_t = 0.731 \times 0.5 + 0.5 \times 0.762 = 0.366 + 0.381 = 0.746$;
- $h_t = 0.5 \times \tanh(0.746) = 0.5 \times 0.633 = 0.316$.

Without the offset the forget gate would be $0.5$ and the memory would retain $0.25$ of the
old value instead of $0.366$.

![Left: the sigmoid and tanh curves; right: the forget gate as sigmoid(a) and sigmoid(a + 1), with values 0.5 and 0.731 marked at a = 0](figures/gates.png)

*Left: the two squashing functions of the cell. Right: the forget gate with and without the
`+1` offset. At initialization the pre-activation is near 0, so the offset moves the gate
from 0.5 to 0.731.*

### Shapes and parameter count

One LSTM layer with input size $D$ and hidden size $H$ has

$$
4H \cdot D + 4H \cdot H + 4H = 4H \, (D + H + 1)
$$

parameters: four gates, each an affine map from $D + H$ inputs to $H$ outputs. For the
hand-written model at full size ($D = 32$, $H = 128$, $V = 65$): the cell has
$4 \cdot 128 \cdot 161 = 82{,}432$, the embedding $65 \cdot 32 = 2{,}080$ and the output
layer $128 \cdot 65 + 65 = 8{,}385$, a total of 92,897.

### Unrolling with `scan`

`jax.lax.scan(f, init, xs)` is a compiled loop with the semantics

```python
carry, ys = init, []
for x in xs:              # iterates over the leading axis of xs
    carry, y = f(carry, x)
    ys.append(y)
return carry, stack(ys)
```

An RNN cell already has the signature `(carry, x) -> (carry, y)`, so unrolling is one call.
Two details matter:

- `scan` iterates over the **leading** axis. The data is batch-first, `(batch, time,
  features)`, so the notebook swaps to `(time, batch, features)` before the scan and swaps the
  outputs back. Inside the scan the cell sees `(batch, features)` and never a time axis; the
  batch dimension is handled by ordinary broadcasting in the matrix products.
- The loop body is traced once and compiled once, whatever the sequence length, so the
  compiled program does not grow with `SEQ_LEN`. A Python `for` loop under `jit` would be
  unrolled into `SEQ_LEN` copies of the cell (lab 03).

The final carry returned by `scan` is the state after the last character, and the last
output equals the last hidden state. The notebook asserts this.

```mermaid
flowchart LR
    T["token ids (batch, time)"] --> E["nnx.Embed: (batch, time, d)"]
    E --> SW["swap to (time, batch, d)"]
    SW --> SC["jax.lax.scan over time"]
    C0["initial carry (c, h): zeros"] --> SC
    SC --> HS["hidden states (batch, time, H)"]
    SC --> CT["final carry (c, h)"]
    HS --> HD["nnx.Linear: logits (batch, time, V)"]
    HD --> CE["cross-entropy against the targets"]
    CT --> GEN["starting state for generation"]
```

**In the notebook:** section "Part 1 · An LSTM by hand" (`MyLSTMCell`, `unroll`,
`MyCharLSTM`, the first training loop and its loss curve).

## 4. Gradients through time

### Backpropagation through time

Unrolled over $T$ steps, a recurrent network is a $T$-layer network with shared weights.
Differentiating it is ordinary backpropagation through that unrolled graph (**backpropagation
through time**, BPTT), and `nnx.value_and_grad` does it through the `scan` automatically.
The gradient of a loss at step $t$ with respect to a state $k$ steps earlier contains a
product of $k$ step-to-step Jacobians, and the behaviour of that product decides what the
network can learn.

### The vanilla RNN

A plain RNN updates $h_t = \tanh(x_t W_x + h_{t-1} W_h + b)$. Its step Jacobian is

$$
\frac{\partial h_t}{\partial h_{t-1}} = W_h \, \mathrm{diag}\big(1 - h_t^2\big)
$$

(in the row-vector convention used here). Over $k$ steps the gradient is multiplied by $k$
such matrices. The factor $1 - h_t^2$ is at most 1 and small when a unit saturates. If the
product of the norms stays below 1 the gradient shrinks exponentially in $k$ (**vanishing
gradients**: the model cannot learn that something 50 characters ago matters); if the
weights are large it can grow exponentially (**exploding gradients**).

### The LSTM cell path

In the LSTM, differentiate $c_t = f_t \odot c_{t-1} + i_t \odot g_t$ with respect to
$c_{t-1}$, holding the gates fixed:

$$
\frac{\partial c_t}{\partial c_{t-1}} = \mathrm{diag}(f_t)
$$

There is no weight matrix and no squashing derivative on this path. Over $k$ steps the
gradient along the cell state is scaled, per component, by

$$
\prod_{j=t-k+1}^{t} f_j
$$

When the forget gate of a unit is close to 1, the gradient passes almost unchanged, and the
network controls this itself by learning when to keep and when to erase. The gates also
depend on $h_{t-1}$, so there are further paths, but this direct one is what makes long
dependencies learnable. It is the same idea as the identity shortcut of the residual blocks
in lab 08: an additive path next to the transformed one.

### Why the `+1`

At initialization the bias is zero and the weights are small, so $a^f \approx 0$ and
$f = \sigma(0) = 0.5$: the memory, and the gradient along it, halve at every step.
$0.5^{20} \approx 10^{-6}$, so nothing further than a couple of dozen characters back
contributes to the first updates. Adding 1 gives $f = \sigma(1) = 0.731$ at the start, the
"start by remembering" of the code comment. The network can still learn to forget by making
$a^f$ negative. The offset changes where training starts, not what the cell can represent;
an equivalent choice is to initialize the forget-gate bias to 1.

![Curves of f to the power k against k on a logarithmic axis for f = 0.5, 0.731, 0.9 and 0.99; smaller f falls off much faster](figures/gradient_through_time.png)

*The factor $f^k$ that scales a gradient travelling $k$ steps back along the cell state when
the forget gate has the constant value $f$. With $f = 0.5$ the signal is below single
precision resolution after about 23 steps; with $f = 0.99$ it is still 0.28 after 128. A
trained cell has a different gate value for each unit and step; constant $f$ is a
simplification.*

### Exploding gradients and clipping

The cell-state path cannot grow, since $f \le 1$, but the paths through $h$ and the gates
can, and recurrent models occasionally produce a batch with a very large gradient. The
standard remedy is clipping by global norm, as in lab 08: with threshold $c$ the gradient is
rescaled as $g \leftarrow g \cdot \min(1, c / \lVert g \rVert)$, where the norm is taken over
all parameters. Both optimizers in the notebook put `optax.clip_by_global_norm(1.0)` before
Adam in the chain. Clipping deals with explosion only; vanishing is addressed by the
architecture.

**In the notebook:** the paragraph on gradient clipping after the first training loop, and
the comment `+1: start by remembering` in `MyLSTMCell`.

## 5. The Flax version

`nnx.LSTMCell(in_features, hidden_features, rngs=rngs)` is a cell with the same equations and
the same gate layout $i, f, g, o$. Its documented formula has no `+1` in the forget gate, so
it is not numerically identical to the hand-written cell, and it organizes its weights as
separate input and hidden maps per gate; the parameter count $4H(D + H + 1)$ is the same.
`nnx.RNN(cell)` is the unrolling wrapper: it creates a zero initial carry when none is given
and runs the scan over the time axis.

Conventions to keep straight:

- **Batch-first.** `nnx.RNN` takes `(batch, time, features)` by default, so no axis swap is
  needed.
- **Carry order.** The carry of `nnx.LSTMCell` is the tuple `(c, h)`. PyTorch returns
  `(h_n, c_n)`.
- **Return order.** With `return_carry=True`, `nnx.RNN` returns `(carry, outputs)`. PyTorch's
  `nn.LSTM` returns `(output, (h_n, c_n))`.

### Stacking layers

A two-layer LSTM feeds the sequence of hidden states of the first layer to the second as its
input sequence. Each layer has its own cell and its own carry, so the model's carry is a
tuple with one `(c, h)` pair per layer. In Flax the stacking is written out: a `nnx.List` of
`nnx.RNN` layers applied in a loop, with dropout applied to the output of each layer.
PyTorch's `num_layers=2` hides the same structure, though it applies dropout between layers
only.

By the count above, the full-size model (embedding 64, hidden 256, two layers, 65
characters) has $65 \cdot 64 = 4{,}160$ embedding parameters,
$4 \cdot 256 \cdot (64 + 256 + 1) = 328{,}704$ in the first LSTM layer,
$4 \cdot 256 \cdot (256 + 256 + 1) = 525{,}312$ in the second and
$256 \cdot 65 + 65 = 16{,}705$ in the head: 874,881 in total. The notebook prints the count
from the model.

### Two ways to call the model

`CharLSTM.__call__` processes whole sequences through `nnx.RNN` and is used for training and
for reading a prompt. `CharLSTM.step` advances one character by calling each cell directly
with `rnn.cell(carry, x)`. Both compute the same function of the same weights; section 7
explains why generation needs the second.

**In the notebook:** section "Part 2 · The Flax version" (`CharLSTM`, its `step` method).

## 6. Training

### Truncated backpropagation through time

Every batch is a set of independent windows, each processed from a zero carry. Gradients
therefore flow through at most `SEQ_LEN` steps, and the model is never shown, during
training, a dependency longer than one window (128 characters at full size). This is
**truncated** BPTT in its simplest form. It bounds memory and compute per step and makes
batches independent. The cost is that the model always starts a window with an empty memory,
often in the middle of a word, and cannot learn structure at a longer range. Exercise 3
describes the stateful alternative: walk through the text in order and pass the final carry
of one batch as the initial carry of the next, wrapped in `jax.lax.stop_gradient` so the
values carry over while the gradient is still truncated.

### The optimizer

The optimizer is `clip_by_global_norm(1.0)` followed by AdamW with a warmup-cosine schedule;
the formulas are in the theory documents of labs 07 and 08. One difference from lab 08 is
`end_value=1e-4`: the cosine decays to a small positive rate rather than to zero.

Dropout is applied to the output of each recurrent layer in the training view. Validation
uses the deterministic view and a fixed generator seed, so the same validation windows are
scored every time and successive validation losses are comparable.

### Perplexity and bits per character

The loss $L$ is the average negative log-probability per character, in nats because the
logarithm is natural. Two re-expressions of the same number are common.

**Perplexity** is $e^{L}$. Since $L$ is the mean of the log-probabilities,

$$
e^{L} = \left( \prod_{t=1}^{T} \frac{1}{P_\theta(x_{t+1} \mid x_{\le t})} \right)^{1/T}
$$

the geometric mean of the inverse probabilities given to the correct characters. A model
that is uniformly unsure among $k$ options has perplexity exactly $k$, so perplexity reads as
an effective number of choices per character. The uniform baseline has perplexity $V = 65$.

**Bits per character** is $L / \ln 2$: the same quantity with a base-2 logarithm. It is the
average number of bits an ideal compressor driven by the model would spend per character.

| Loss (nats) | Perplexity | Bits per character | Meaning |
|---|---|---|---|
| 4.174 | 65 | 6.02 | uniform over 65 characters |
| 1.700 | 5.47 | 2.45 | the threshold asserted by the notebook's full run |
| 1.609 | 5 | 2.32 | five equally likely options |
| 0.693 | 2 | 1.00 | a fair coin per character |

Note the relation between the second and third rows: a validation loss just under 1.7 is a
perplexity just under 5.47, which is above 5. A perplexity below 5 requires a loss below
$\ln 5 = 1.609$.

![Perplexity as the exponential of the loss, with points marked at ln 5, 1.7 and ln 65 and a second axis in bits per character](figures/perplexity.png)

*Perplexity against loss, with bits per character on the top axis. The three marked points
are the uniform baseline for 65 characters, the loss threshold asserted in the notebook's
full run, and the loss that corresponds to a perplexity of 5. The curve is the function
$e^{L}$, not a training curve.*

**In the notebook:** section "Training" (`lstm_train_step`, `validation_loss`, the loss plot
with its bits-per-character axis).

## 7. Generating text

### The sampling loop

Generation uses the factorization of section 1 in the forward direction: sample
$x_{t+1} \sim P_\theta(\cdot \mid x_{\le t})$, append it, repeat. With a recurrent model the
whole history is summarized by the carry, so each new character needs one cell step, not a
re-read of the text:

1. run the prompt through the model to obtain the carries and the logits at the last position;
2. sample a character from those logits;
3. advance one step with that character and the carries, obtaining new logits and carries;
4. repeat from step 2.

This loop has the `(state, input) -> (state, output)` shape again, so the notebook writes it
as one `jax.lax.scan` inside one compiled function. The loop state is `(carries,
last_logits)`, the scanned input is an array of random keys, one per character, and the
output is the sampled token. Two JAX-specific points:

- **The length is static.** A `scan` has a fixed number of iterations, which sets the shape
  of the result, so `length` is declared with `static_argnums`. A different length compiles a
  new version.
- **One key per step.** `jax.random.split(key, length)` produces the keys up front. Using the
  same key at every step would make the "random" choice a deterministic function of the
  logits, and the text would fall into a loop.

### Why `step` and not the full model inside the loop

`nnx.RNN` runs its own scan internally and is an NNX transformation. Calling it inside the
body of a plain `jax.lax.scan` nests an NNX transformation inside a JAX one, and Flax rejects
that with `Cannot extract graph node from different trace level`. Advancing by a single
character needs no scan, so `step` calls the cells directly, which avoids the problem and
does less work.

### Temperature

Sampling at temperature $\tau > 0$ divides the logits before the softmax:

$$
p_k(\tau) = \frac{e^{z_k / \tau}}{\sum_j e^{z_j / \tau}}
$$

The ratio of two probabilities is $p_a / p_b = e^{(z_a - z_b)/\tau}$. Dividing by $\tau < 1$
enlarges every logit gap and the distribution sharpens; $\tau > 1$ shrinks the gaps and it
flattens. The order of the characters never changes. The limits: as $\tau \to 0$ all the
probability goes to the largest logit (greedy decoding); as $\tau \to \infty$ the
distribution becomes uniform; $\tau = 1$ is the distribution the model was trained to
output.

Worked example with logits $z = (2.0, 1.0, 0.1)$:

| $\tau$ | $p$ |
|---|---|
| 0.5 | (0.864, 0.117, 0.019) |
| 1.0 | (0.659, 0.242, 0.099) |
| 2.0 | (0.502, 0.304, 0.194) |

In text this is a trade between safety and variety. At low temperature the model keeps
choosing its favourite continuation and tends to repeat itself. At high temperature unlikely
characters are sampled often, and since each character conditions all later ones, one
unlikely character can derail a word.

![Left: bar chart of a twelve-character distribution at temperatures 0.3, 0.8 and 1.5; right: entropy of the distribution rising with temperature towards the uniform value](figures/temperature.png)

*Left: one set of synthetic logits turned into probabilities at three temperatures. Right:
the entropy of the resulting distribution as a function of temperature, from 0 (greedy) to
the uniform limit $\ln 12$. The logits are made up for the illustration; the notebook draws
the corresponding bar chart from its trained model.*

### Top-k

Even at a moderate temperature, the many unlikely characters add up to a noticeable total
probability. **Top-k** sampling keeps the $k$ largest logits, sets the others to $-\infty$
(probability 0) and samples from the renormalized remainder. The notebook finds the $k$-th
largest logit with a sort and masks everything below it. With `top_k` equal to the vocabulary
size nothing is masked, which is how the temperature comparison in the notebook isolates the
effect of temperature. If several logits tie with the $k$-th largest, all of them are kept.

### Top-p (nucleus)

A fixed $k$ is too many when the model is sure and too few when it is not. **Nucleus**
sampling keeps the smallest set of most likely characters whose total probability reaches
$p$. Sort the probabilities in decreasing order, $p_{(1)} \ge p_{(2)} \ge \dots$, and keep
character $(i)$ when the cumulative probability **before** it is below $p$:

$$
\sum_{j < i} p_{(j)} < p
$$

This always keeps the top character. For the distribution $(0.6, 0.25, 0.1, 0.04, 0.01)$ and
$p = 0.8$, the cumulative sums before each entry are $(0, 0.6, 0.85, 0.95, 0.99)$, so the
first two are kept and renormalized to $(0.706, 0.294)$. This is the test in the notebook's
solution sketch.

![Three panels: a twelve-character distribution, the same after top-k with k = 4, and after top-p with p = 0.9 with the cumulative probability overlaid](figures/truncation.png)

*Truncating a synthetic distribution. Top-k with $k = 4$ keeps four characters whatever
their probabilities. Top-p with $p = 0.9$ keeps five here, the point where the cumulative
probability (orange) passes 0.9. In both cases the kept probabilities are rescaled to sum to
1.*

`jax.random.categorical(key, logits)` samples directly from unnormalized logits, and
$-\infty$ entries have probability zero. So all three controls are implemented as edits to
the logits followed by one categorical draw.

### Checking that the memory is used

A recurrent model could in principle ignore its carry and predict from the last character
alone. The notebook's check feeds two prompts that end in the same two characters and
compares the predicted distributions. If they differ, information from earlier characters has
reached the prediction through the carry.

**In the notebook:** section "Generating text" with its subsections "The effect of
temperature" and "Is it really using its memory?", and the solution sketch for exercise 2.

## How it maps to PyTorch / Keras

| Concept | PyTorch | Keras | Flax NNX / JAX |
|---|---|---|---|
| Embedding | `nn.Embedding(V, d)` | `Embedding(V, d)` | `nnx.Embed(V, d, rngs=rngs)` |
| One step | `nn.LSTMCell` | `LSTMCell` | `nnx.LSTMCell(in, hidden, rngs=rngs)` |
| Whole sequence | `nn.LSTM(..., batch_first=True)` | `LSTM(..., return_sequences=True)` | `nnx.RNN(cell)` |
| Layout default | time-first | batch-first | batch-first (`time_major=False`) |
| State order | `(h, c)` | `[h, c]` | `(c, h)` |
| Stacked layers | `num_layers=2` | stack `LSTM` layers | one `nnx.RNN` per layer in an `nnx.List` |
| The time loop | internal (cuDNN or Python) | internal | `jax.lax.scan`, compiled once |
| Clipping | `clip_grad_norm_` | `clipnorm` / `global_clipnorm` | `optax.clip_by_global_norm` in the chain |
| Sampling | `torch.multinomial(softmax(logits / T), 1)` | `keras.random.categorical(logits / T, 1)` | `jax.random.categorical(key, logits / T)` |
| Randomness in the loop | global generator | global or seeded generator | one explicit key per step |

## Common misunderstandings

- **"The cell state and the hidden state are the same thing."** $c$ is the internal memory,
  updated additively; $h$ is a gated, squashed view of it and is what the next layer and the
  output head see.
- **"An LSTM has no vanishing gradients."** It has a path on which the gradient is scaled by
  the forget gates instead of by a weight matrix. If the gates are well below 1 it still
  vanishes; the cell can learn to keep them near 1 where needed.
- **"Gradient clipping fixes vanishing gradients."** Clipping caps large gradients. It does
  nothing for small ones.
- **"The `+1` makes the cell unable to forget."** It shifts the starting point. The
  pre-activation is learned and can become negative.
- **"`scan` loops over the batch."** It loops over the leading axis of what you pass it, and
  the notebook arranges for that to be time.
- **"The model remembers the previous batch."** Every training window starts from a zero
  carry. Memory across calls exists only when you pass the carries back in, as generation
  does.
- **"Temperature changes which character is most likely."** It never reorders the
  characters; it changes how much probability the top ones take.
- **"Lower loss by 0.1 is a small change."** Perplexity is exponential in the loss: 0.1 nats
  is about 10% in perplexity.
- **"The flat carry order is a detail."** Swapping `(c, h)` for `(h, c)` when moving weights
  or states between Flax and PyTorch gives a model that runs and is wrong.

## References

From the notebook:

- [Flax API: Recurrent](https://flax.readthedocs.io/en/latest/api_reference/flax.nnx/nn/recurrent.html): `nnx.LSTMCell`, `nnx.GRUCell` and `nnx.RNN`.
- [`jax.lax.scan`](https://docs.jax.dev/en/latest/_autosummary/jax.lax.scan.html): the loop primitive behind both the hand-written unroll and the generator.
- [`jax.random.categorical`](https://docs.jax.dev/en/latest/_autosummary/jax.random.categorical.html): sampling from logits.
- [The Unreasonable Effectiveness of Recurrent Neural Networks](https://karpathy.github.io/2015/05/21/rnn-effectiveness/): Karpathy's post on character-level models, with the [char-rnn code and the Tiny Shakespeare file](https://github.com/karpathy/char-rnn) used here.
- [Understanding LSTM Networks](https://colah.github.io/posts/2015-08-Understanding-LSTMs/): Olah's illustrated walk through the gates.
- [On the difficulty of training Recurrent Neural Networks](https://arxiv.org/abs/1211.5063): Pascanu et al., the case for gradient clipping.
- [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101): Loshchilov and Hutter, the AdamW paper.

Added for this document:

- [The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751): Holtzman et al., the paper that introduced nucleus (top-p) sampling.
- [An Empirical Exploration of Recurrent Network Architectures](https://proceedings.mlr.press/v37/jozefowicz15.html): Jozefowicz, Zaremba and Sutskever, which reports the benefit of a forget-gate bias of 1.
