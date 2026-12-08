# 10 · A GPT-style transformer from scratch — Theory

This document is a companion to [`10_transformer_minigpt.ipynb`](10_transformer_minigpt.ipynb).
The notebook builds and trains the model; this text develops the mathematics that the
notebook uses but has no room for. Read it before the notebook or next to it.

## What this document covers

- Why a language model can be trained on all positions of a sequence at once, and what the loss measures.
- Byte-pair encoding: the merge algorithm, with a worked example.
- Scaled dot-product attention, derived step by step: queries, keys, values, the $1/\sqrt{d}$ factor, the causal mask, multiple heads.
- Why attention needs position information, and three ways to supply it (learned, sinusoidal, rotary).
- The pre-norm residual block, LayerNorm, GELU and weight tying, with a parameter count.
- The training recipe: AdamW with a decay mask, gradient clipping, warmup and cosine decay.
- Sampling with temperature and top-k, and why `jit` forces fixed shapes.
- The key-value cache: why it is exact, what it stores, and how much work it saves.

## 1. From recurrence to attention

### The task

A language model assigns a probability to a sequence of tokens $x_1, \dots, x_T$ by the chain rule:

$$
p(x_1, \dots, x_T) = \prod_{t=1}^{T} p(x_t \mid x_1, \dots, x_{t-1})
$$

The network models one factor: given a prefix, it outputs a distribution over the next token.
Training minimises the average negative log-likelihood, which is the cross-entropy between the
predicted distribution and the token that really came next:

$$
\mathcal{L} = -\frac{1}{B\,T} \sum_{b=1}^{B} \sum_{t=1}^{T} \log p_\theta\left(x^{(b)}_{t+1} \mid x^{(b)}_{1}, \dots, x^{(b)}_{t}\right)
$$

Here $B$ is the batch size and $T$ the window length (`config.context`). That is why
`sample_batch` cuts windows of `context + 1` tokens and returns `windows[:, :-1]` as inputs and
`windows[:, 1:]` as targets: the target at position $t$ is the input at position $t+1$.

Two reference values make the loss readable. A model that knows nothing and predicts the uniform
distribution over a vocabulary of size $V$ has loss $\ln V$: $\ln 2048 \approx 7.62$ nats for the
full configuration and $\ln 512 \approx 6.24$ for the smoke one. The notebook prints this number
next to the initial validation loss and draws it as a dashed line. The second value is
perplexity, $e^{\mathcal{L}}$: a loss of 4.0 nats means the model is, on average, as uncertain as
a uniform choice among $e^{4} \approx 55$ tokens.

### What changes with respect to the LSTM

The LSTM of notebook 09 reads tokens one at a time and carries a fixed-size state, so the
information about token 1 reaches token 200 only after 199 state updates. A transformer keeps
the representation of every position and lets position $t$ read any earlier position in one
step. Two consequences:

- **Path length.** Any two positions are one attention operation apart, instead of $t - s$ recurrent steps.
- **Parallelism.** In training, one forward pass produces the prediction for every position of
  every window, so a batch of shape $(B, T)$ gives $B \cdot T$ training signals from matrix
  products that an accelerator runs in parallel. The LSTM also produces $T$ predictions, but it
  has to compute them one after another.

The price is that attention compares every position with every other: time and memory grow as
$T^2$ in the sequence length.

```mermaid
flowchart TD
    A["token ids (batch, time)"] --> B["token embedding E[x]"]
    P["positions 0 .. time-1"] --> Q["position embedding P[t]"]
    B --> S(("+"))
    Q --> S
    S --> D["dropout"]
    D --> N1["LayerNorm"]
    subgraph block ["Block, repeated N times"]
        N1 --> ATT["causal self-attention"]
        ATT --> R1(("+"))
        R1 --> N2["LayerNorm"]
        N2 --> MLP["MLP: Linear, GELU, Linear"]
        MLP --> R2(("+"))
    end
    D -. "residual" .-> R1
    R1 -. "residual" .-> R2
    R2 --> NF["final LayerNorm"]
    NF --> L["logits = h @ E.T (weight tying)"]
    L --> CE["cross-entropy with the next token"]
```

**In the notebook:** "From recurrence to attention" (the architecture sketch and the `Config` dataclass) and `sample_batch` in the tokenization section.

## 2. Tokenization: byte-pair encoding

A tokenizer maps text to integers. The choice of unit sets a trade-off between sequence length
and vocabulary size:

| Unit | Vocabulary | Sequence length | Unknown words |
|---|---|---|---|
| Character or byte | tiny (about 100 to 256) | long | impossible |
| Word | huge, open-ended | short | frequent |
| Subword (BPE) | chosen by you | in between | impossible if the base alphabet is complete |

### The algorithm

BPE training starts from a base alphabet and grows the vocabulary one merge at a time:

1. Split the corpus into base symbols (here: bytes).
2. Count every pair of adjacent symbols.
3. Take the most frequent pair $(a, b)$, add a new symbol $ab$ to the vocabulary, and replace every occurrence of the pair by it.
4. Repeat from step 2 until the vocabulary has the requested size.

The result is an ordered list of merges. Encoding new text applies the same merges in the same
order; decoding concatenates the byte strings of the tokens, so it is lossless.

### A worked example

Take the corpus `aaabdaaabac` with base alphabet `{a, b, c, d}` (11 symbols).

| Step | Sequence | Most frequent pair | New symbol |
|---|---|---|---|
| 0 | `a a a b d a a a b a c` | `a a` (4 times) | `Z = aa` |
| 1 | `Z a b d Z a b a c` | `a b` (2 times, tied with `Z a`) | `Y = ab` |
| 2 | `Z Y d Z Y a c` | `Z Y` (2 times) | `X = ZY` |
| 3 | `X d X a c` | no pair repeats | stop |

Three merges shorten the sequence from 11 symbols to 5 and grow the vocabulary from 4 to 7.
On real text the first merges build frequent letter pairs (`th`, `e` followed by a space), later ones whole
frequent words.

### What the notebook's tokenizer adds

- **Byte level.** The base alphabet is the 256 byte values (`initial_alphabet=ByteLevel.alphabet()`),
  so any string can be encoded: there is no unknown token. The vocabulary of size $V$ therefore
  consists of 256 bytes plus $V - 256$ learned merges (plus any special tokens, none here).
- **Pre-tokenization.** The `ByteLevel` pre-tokenizer splits the text into word-like pieces
  before counting pairs, and it writes a leading space as `Ġ` and a newline as `Ċ`. Merges
  never cross the boundaries of those pieces, which is why a token is at most one word.
- **Round trip.** The assert `tokenizer.decode(encoded.ids) == sample` checks that encoding
  loses nothing.

The loss is measured **per token**. A model with a different tokenizer predicts different units,
so its loss in nats per token is not comparable. To compare across tokenizers, convert to nats
(or bits) per character by dividing by the average number of characters per token, which the
notebook prints.

**In the notebook:** "Tokenization: byte-pair encoding" (training the `tokenizers` BPE model, the round-trip assert, the characters-per-token ratio).

## 3. Causal self-attention

### One query, step by step

Let $x_1, \dots, x_T \in \mathbb{R}^{D}$ be the vectors entering an attention layer, one per
position ($D$ is `config.width`). Three linear maps produce, for every position $s$:

$$
q_s = x_s W_Q, \qquad k_s = x_s W_K, \qquad v_s = x_s W_V
$$

- The **query** $q_t$ describes what position $t$ is looking for.
- The **key** $k_s$ describes what position $s$ offers.
- The **value** $v_s$ is what position $s$ hands over if it is selected.

The match between a query and a key is their dot product. Position $t$ turns its scores into
weights with a softmax and returns the weighted average of the values:

$$
e_{ts} = \frac{q_t \cdot k_s}{\sqrt{d}}, \qquad
\alpha_{ts} = \frac{\exp(e_{ts})}{\sum_{s'} \exp(e_{ts'})}, \qquad
o_t = \sum_{s} \alpha_{ts}\, v_s
$$

with $d$ the dimension of $q$ and $k$. Stacking the vectors as rows of matrices $Q, K, V$ gives
the formula of the notebook:

$$
\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{Q K^\top}{\sqrt{d}} + M\right) V
$$

$Q K^\top$ is a $T \times T$ matrix whose row $t$ holds the scores of query $t$ against all keys.
The softmax runs over each row, so each row of weights is a probability distribution. $M$ is
the mask, explained below.

It is a soft dictionary lookup. A Python dictionary returns the value whose key equals the
query; attention returns a blend of all values, weighted by how well each key matches.

### Why divide by $\sqrt{d}$

Suppose the components of $q$ and $k$ are independent with mean 0 and variance 1. Then

$$
\mathbb{E}[q \cdot k] = 0, \qquad
\text{Var}(q \cdot k) = \sum_{i=1}^{d} \text{Var}(q_i k_i) = d
$$

so a raw score has standard deviation $\sqrt{d}$. With $d = 64$ the scores of one row typically
differ by many units, and the softmax of numbers that far apart is almost one-hot. A saturated
softmax has near-zero gradients with respect to its inputs, so the layer learns slowly.
Dividing by $\sqrt{d}$ brings the variance back to 1 for every $d$, which keeps the softmax in
the range where it responds to its inputs.

![Two line plots: the standard deviation of raw dot-product scores grows as the square root of the head width while the scaled scores stay at one, and the largest attention weight approaches one without scaling but stays near 0.25 with it](figures/score_scaling.png)

*Left: the spread of $q \cdot k$ for random unit-variance vectors follows $\sqrt{d}$; after scaling it is 1 for every width. Right: the mean of the largest of 16 attention weights. Without the scaling the distribution collapses onto one key as $d$ grows.*

In the code $d$ is the width of one head, `self.head_width`, not the model width.

### The causal mask

In training the model sees the whole window, including the tokens it has to predict. If
position $t$ could attend to position $t+1$, it would copy the answer. The causal mask forbids
it:

$$
M_{ts} = \begin{cases} 0 & s \leq t \\ -\infty & s > t \end{cases}
$$

Adding $-\infty$ to a score makes its exponential exactly 0, so the weight is exactly 0 and the
remaining weights still sum to 1. The notebook writes it as
`jnp.where(causal, scores, -jnp.inf)` with `causal = jnp.tril(...)`, a lower-triangular boolean
matrix. Each row keeps at least its diagonal entry, so no row is all $-\infty$ (which would
give NaN).

![Three heatmaps for a sequence of eight tokens: random raw scores, a lower-triangular mask with zeros below and minus infinity above the diagonal, and the resulting attention weights that are zero above the diagonal](figures/causal_mask.png)

*The three stages for 8 tokens with random scores: raw scores, the additive mask, and the weights after the row-wise softmax. The first row can only attend to itself, so its weight is 1.*

A small numeric example. Let position 2 have scores $(1.0,\ 2.0,\ 0.5)$ against positions
1, 2, 3. The mask turns them into $(1.0,\ 2.0,\ -\infty)$ and the softmax gives

$$
\alpha_2 = \frac{(e^{1}, e^{2}, 0)}{e^{1} + e^{2}} = (0.269,\ 0.731,\ 0)
$$

The output is $o_2 = 0.269\, v_1 + 0.731\, v_2$; $v_3$ plays no part.

**Causality of the whole model.** In one layer, $o_t$ depends only on $x_1, \dots, x_t$. The
residual additions, LayerNorm and the MLP act on each position separately. By induction over
the layers, the final vector at position $t$, and therefore the logits at $t$, depend only on
tokens $1$ to $t$. Two facts used later follow from this:

- Changing a later token cannot change an earlier output. The notebook tests exactly that by
  adding 10 to the last position and comparing the outputs.
- The representation of position $s$ never changes when tokens are appended. This is what makes
  the KV cache of section 7 exact.

### Multiple heads and the tensor shapes

One attention computation produces one distribution per position. A model wants to look at
several things at once (the previous token, the start of the line, the last speaker name), so
the width $D$ is split into $H$ heads of width $d = D / H$. Each head has its own queries,
keys and values and its own $T \times T$ weight matrix; the head outputs are concatenated back
to width $D$ and mixed by a final linear layer `proj`. The total cost is about the same as one
head of width $D$.

The shapes in `CausalSelfAttention.__call__`, for the full configuration ($D = 384$, $H = 6$, $d = 64$):

| Step | Shape |
|---|---|
| input `x` | $(B, T, 384)$ |
| `self.qkv(x)`: one linear layer for Q, K and V | $(B, T, 1152)$ |
| reshape | $(B, T, 3, 6, 64)$ |
| select Q, K or V and move the head axis forward | $(B, 6, T, 64)$ each |
| `q @ k.swapaxes(-1, -2) / sqrt(64)` | $(B, 6, T, T)$ |
| mask, softmax, `weights @ v` | $(B, 6, T, 64)$ |
| transpose and reshape (concatenate heads) | $(B, T, 384)$ |
| `self.proj` | $(B, T, 384)$ |

Using one `nnx.Linear(D, 3D)` instead of three layers is only a packing choice: its kernel is
the three matrices $W_Q, W_K, W_V$ side by side. The layer has no bias (`use_bias=False`).
Dropout is applied twice: on the attention weights (some connections are dropped) and on the
output.

**In the notebook:** "Causal self-attention, by hand" (`CausalSelfAttention.__call__`) and "Checking causality"; "Looking at attention" recomputes $\alpha$ for one layer and asserts that rows sum to 1 and that nothing lies above the diagonal.

## 4. Position information

Self-attention without a mask is **permutation-equivariant**: if the input rows are shuffled,
the output rows are shuffled the same way and nothing else changes, because $o_t$ is a sum over
the set of $(k_s, v_s)$ pairs and a sum has no order. Without extra information, "dog bites man"
and "man bites dog" would give each word the same representation. (The causal mask breaks the
symmetry a little, since position $t$ sees exactly $t$ tokens, but that is a weak signal.) The
order has to be put into the input.

### Learned absolute positions (the notebook)

A second embedding table $P \in \mathbb{R}^{C \times D}$, with $C$ the context length, is added
to the token embedding:

$$
h^{(0)}_t = E[x_t] + P[t]
$$

Row $t$ of $P$ is trained like any other parameter. It is simple and works well, with two
limits: the model cannot process a position $t \geq C$ at all, and nothing ties the vector of
position 7 to the vector of position 8 except what training discovers. The first limit is also a
trap in Flax: `nnx.Embed` does not raise for an out-of-range index, it returns NaN.

### Sinusoidal positions (exercise 2)

The original transformer used a fixed table:

$$
P[t, 2i] = \sin\left(\frac{t}{10000^{2i/D}}\right), \qquad
P[t, 2i+1] = \cos\left(\frac{t}{10000^{2i/D}}\right)
$$

Each pair of dimensions is a clock hand turning at its own speed: fast for small $i$, slow for
large $i$. Using $\sin a \sin b + \cos a \cos b = \cos(a - b)$, the dot product of two position
vectors is

$$
P[t] \cdot P[s] = \sum_{i} \cos\left(\frac{t - s}{10000^{2i/D}}\right)
$$

which depends only on the offset $t - s$. Nearby positions get similar vectors without any
training, and the table can be computed for any length.

![Three panels: a heatmap of the sinusoidal position table with fast oscillations in low dimensions and slow ones in high dimensions, a similarity matrix with a bright diagonal band, and three similarity curves that peak at their reference position](figures/position_encoding.png)

*Sinusoidal position vectors for 64 positions and width 64. The similarity matrix is constant along diagonals: it is a function of the offset only. This is the fixed alternative of exercise 2; the notebook's table is learned and has no such structure at initialisation.*

### Rotary positions (exercise 4)

RoPE does not add anything to the input. Inside attention it rotates each pair of dimensions of
the query and of the key by an angle proportional to the position, $t\,\theta_i$ and $s\,\theta_i$.
A dot product of two rotated vectors depends on the difference of the angles, so the score
$q_t \cdot k_s$ depends on $t - s$ directly: the position is relative by construction. The values
are not rotated. Most current large language models use it.

**In the notebook:** `GPT.__init__` (`position_embed`), `GPT.__call__` (`jnp.arange(tokens.shape[1])`), the design-choices list after the model, the "Sequences longer than `context`" pitfall, and exercises 2 and 4.

## 5. The transformer block and the model

### LayerNorm

For a vector $x \in \mathbb{R}^{D}$ (one position of one sequence), layer normalisation computes

$$
\mu = \frac{1}{D}\sum_{i} x_i, \qquad
\sigma^2 = \frac{1}{D}\sum_{i} (x_i - \mu)^2, \qquad
\text{LN}(x)_i = \gamma_i\, \frac{x_i - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta_i
$$

with learned scale $\gamma$ and bias $\beta$ of size $D$. The statistics come from the vector
itself, not from the batch. That matters here for two reasons: there is no train/eval
difference and no running average to manage (compare BatchNorm in notebook 08), and a position
is normalised without looking at other positions, so LayerNorm cannot leak the future.

### Residual connections and pre-norm

The block of the notebook is

$$
u = x + \text{Attention}(\text{LN}_1(x)), \qquad y = u + \text{MLP}(\text{LN}_2(u))
$$

This is the **pre-norm** layout: the normalisation sits inside the branch and the residual path
$x \to u \to y$ is a plain sum. Unrolling over $N$ blocks, the final vector is the input
embedding plus the sum of the outputs of all $2N$ branches. The derivative of the output with
respect to any earlier point contains an identity term, so gradients reach the first block
without passing through any normalisation or nonlinearity. In the original **post-norm** layout,
$y = \text{LN}(x + F(x))$, every block puts a LayerNorm on the main path; deep post-norm models
are harder to train and depend more on warmup. Pre-norm needs one extra LayerNorm at the very
end (`self.norm`), because the sum of all branches is otherwise never normalised.

A useful way to read the block: attention **moves** information between positions; the MLP
**transforms** the information at each position independently.

### The MLP and GELU

The MLP expands to $4D$, applies GELU and contracts back to $D$:

$$
\text{MLP}(x) = \text{GELU}(x W_1 + b_1)\, W_2 + b_2, \qquad \text{GELU}(z) = z\, \Phi(z)
$$

where $\Phi$ is the standard normal cumulative distribution function. GELU behaves like ReLU for
large $|z|$ but is smooth and slightly negative just below zero. About two thirds of the
parameters of a block are in the MLP.

### Weight tying and the initial loss

The output layer scores every vocabulary entry against the final vector $h_t$. With weight tying
the scoring matrix is the token embedding itself:

$$
\text{logit}_{t,v} = \text{LN}(h_t) \cdot E[v]
$$

A token is likely when the final vector points in the direction of that token's embedding.
Tying removes a separate $V \times D$ matrix and makes every training example update the
embedding through two paths (as an input and as an output).

It also explains the initial loss. The embeddings are initialised with standard deviation 0.02
and $\text{LN}(h_t)$ has components of order 1, so each initial logit is a sum of $D$ terms of
size about 0.02: standard deviation about $0.02\sqrt{D} \approx 0.4$ for $D = 384$. Logits that
close to each other give a nearly uniform distribution, so the first validation loss should be
near $\ln V$. If it is far above, something is wrong with the initialisation.

### Counting parameters

For vocabulary $V$, context $C$, width $D$ and $N$ layers, following the layers of the notebook:

| Part | Parameters | Full configuration ($V=2048$, $C=256$, $D=384$, $N=6$) |
|---|---|---|
| token embedding (shared with the output) | $V D$ | 786,432 |
| position embedding | $C D$ | 98,304 |
| per block: two LayerNorms | $4D$ | 1,536 |
| per block: `qkv` (no bias) | $3D^2$ | 442,368 |
| per block: `proj` | $D^2 + D$ | 147,840 |
| per block: MLP | $8D^2 + 5D$ | 1,181,568 |
| final LayerNorm | $2D$ | 768 |
| **total** | $VD + CD + N(12D^2 + 10D) + 2D$ | **11,525,376** |

This is arithmetic on the layer shapes; the notebook prints the count it measures from
`nnx.state(model, nnx.Param)`, and the two should agree. Note where the size comes from: the
blocks grow with $D^2$, the embeddings with $V$.

**In the notebook:** "The transformer block and the model" (`MLP`, `Block`, `GPT`, the parameter count) and the list of design choices that follows.

## 6. Training

### AdamW and the decay mask

Let $g_s$ be the gradient at step $s$ and $\eta_s$ the learning rate. Adam keeps running
averages of the gradient and of its square, corrects their startup bias and divides one by the
root of the other:

$$
m_s = \beta_1 m_{s-1} + (1 - \beta_1)\, g_s, \qquad
v_s = \beta_2 v_{s-1} + (1 - \beta_2)\, g_s^2
$$

$$
\hat{m}_s = \frac{m_s}{1 - \beta_1^{s}}, \qquad \hat{v}_s = \frac{v_s}{1 - \beta_2^{s}}
$$

AdamW adds weight decay **outside** the adaptive division:

$$
\theta_s = \theta_{s-1} - \eta_s \left( \frac{\hat{m}_s}{\sqrt{\hat{v}_s} + \epsilon} + \lambda\, \theta_{s-1} \right)
$$

The difference from "Adam with L2 regularisation" is the place of $\lambda\theta$. If it were
added to the gradient, it would be divided by $\sqrt{\hat v}$ like everything else, and
parameters with large gradients would be decayed less. Decoupled decay shrinks every selected
parameter by the same factor $1 - \eta_s \lambda$ per step: with $\eta = 10^{-3}$ and
$\lambda = 0.1$, that is $0.9999$.

The mask `decay_mask` returns `True` for leaves with two or more dimensions, so decay applies
to linear kernels and to both embedding tables, and not to biases or to LayerNorm scale and
bias. Decay pulls parameters toward 0, which is a sensible prior for a weight matrix and a bad
one for a LayerNorm scale whose neutral value is 1.

The notebook sets $\beta_2 = 0.95$ instead of the default $0.999$. The average of squared
gradients then looks back over about $1/(1-\beta_2) = 20$ steps instead of 1,000, so the step
size adapts faster when the gradient scale changes, which it does quickly early in transformer
training.

### Gradient clipping

`optax.clip_by_global_norm(1.0)` is the first element of the chain, so it acts on the raw
gradient before Adam sees it. With $\lVert g \rVert$ the Euclidean norm over **all** parameters
together:

$$
g \leftarrow g \cdot \min\left(1, \frac{c}{\lVert g \rVert}\right), \qquad c = 1
$$

The direction is kept and only the length is capped. A gradient of norm 4 is multiplied by
0.25; a gradient of norm 0.5 is left alone.

### Warmup and cosine decay

With peak rate $\eta_{\max}$, final rate $\eta_{\text{end}}$, $W$ warmup steps and $S$ steps in total:

$$
\eta_s = \begin{cases}
\eta_{\max}\, \dfrac{s}{W} & s < W \\
\eta_{\text{end}} + \dfrac{\eta_{\max} - \eta_{\text{end}}}{2} \left(1 + \cos\left(\pi\, \dfrac{s - W}{S - W}\right)\right) & s \geq W
\end{cases}
$$

The notebook uses $\eta_{\max} = 10^{-3}$, $\eta_{\text{end}} = 10^{-5}$, $S = 4000$ and
$W = S/20 = 200$ in the full configuration. Three values to check against the plot:
$\eta_{100} = 5 \times 10^{-4}$ (half-way through warmup), $\eta_{2100} = 5.05 \times 10^{-4}$
(the midpoint of the cosine, the mean of peak and end) and $\eta_{4000} = 10^{-5}$.

![Two plots of the same learning-rate schedule over 4000 steps: on a linear axis a short linear ramp followed by a half cosine, on a logarithmic axis the decay over two orders of magnitude down to the end value](figures/lr_schedule.png)

*The schedule of the full configuration, computed from the formula above. The log axis is the view the notebook plots.*

Why warm up: at step 1 the Adam averages are built from a single gradient, so the normalised
update $\hat m / \sqrt{\hat v}$ has magnitude close to 1 for **every** parameter, whatever the
real size of its gradient. With the full learning rate that is a large, poorly informed step,
taken while the attention layers and LayerNorms are far from a useful regime. A small rate for
the first steps lets the statistics settle. The cosine part then lowers the rate smoothly so
the last steps refine rather than jump.

### Reading the loss curves

The training loss is measured on the batch that was just used, with dropout on; the validation
loss is measured on held-out text with dropout off (`nnx.view(model, deterministic=True)`),
always on the same batches (`default_rng(123)`), so its changes come from the model and not
from the sample. When the model has enough capacity to memorise the training text, the training
loss keeps falling while the validation loss stops and then rises. The gap between the two
curves is the measure of overfitting.

**In the notebook:** "Training" (`decay_mask`, the `optax.chain`, the schedule plot, the training loop and the loss plot).

## 7. Generation and the KV cache

### Sampling: temperature and top-k

At inference the model gives logits $z \in \mathbb{R}^{V}$ for the next token. `sample_token`
changes them in two ways before sampling.

**Temperature** $\tau$ divides the logits: $p_v \propto \exp(z_v / \tau)$. For logits
$(2, 1, 0)$:

| $\tau$ | probabilities |
|---|---|
| 1.0 | $(0.665,\ 0.245,\ 0.090)$ |
| 0.5 | $(0.867,\ 0.117,\ 0.016)$ |
| $\to 0$ | $(1, 0, 0)$: always the largest logit |

A value below 1 sharpens the distribution, a value above 1 flattens it.

**Top-k** keeps the $k$ largest logits and sets the rest to $-\infty$. With $k = 2$ and
$\tau = 1$ the example becomes $(0.731,\ 0.269,\ 0)$. It removes the long tail of unlikely
tokens, whose total probability is not small when $V$ is in the thousands. The code finds the
$k$-th largest value with a sort and masks everything below it, so ties at the threshold are
all kept.

`jax.random.categorical(key, logits)` then draws one index. The key is explicit: the same key
and the same logits always give the same token.

### Fixed shapes under `jit`

A compiled JAX function is specialised to the shapes of its arguments. A sequence that grows
by one token per step would trigger a new compilation at every length. Both generators
therefore keep everything at a fixed size and loop with `jax.lax.scan`, whose number of
iterations must be known at compile time (hence `static_argnums=3` for `length`).

`generate_naive` stores the sequence in a buffer of `context` tokens, filled with zeros after
the real tokens, and runs the full model on the whole buffer at every step. The zeros are
harmless because of causality: the logits at position `position - 1` cannot depend on anything
to their right. The mask is doing here the job that a padding mask does elsewhere.

### Why a cache is exact

Fix a layer and look at what position $t$ needs from it:

$$
o_t = \sum_{s \leq t} \alpha_{ts}\, v_s, \qquad \alpha_{ts} = \text{softmax}_s\left(\frac{q_t \cdot k_s}{\sqrt{d}}\right)
$$

It needs its own query $q_t$ and the keys and values of positions $1$ to $t$. By the causality
argument of section 3, the input of this layer at position $s$ never changes once position $s$
exists, so $k_s$ and $v_s$ never change either. The naive loop recomputes all of them at every
step and gets the same numbers every time. A KV cache stores them once.

```mermaid
flowchart LR
    T["new token at position t"] --> E["embed + position: x, shape (batch, width)"]
    E --> QKV["norm1, then qkv: q_t, k_t, v_t"]
    QKV -- "write k_t, v_t into slot t" --> C[("cache of this layer: k, v with shape (batch, heads, context, head_width)")]
    QKV -- "q_t" --> S["scores of q_t against all slots"]
    C --> S
    S --> M["mask slots after t, softmax"]
    M --> O["weighted sum of cached values, proj"]
    O --> R["residual + MLP, then next layer"]
    R --> LG["after the last layer: logits for position t + 1"]
```

Per step, `CausalSelfAttention.decode`:

1. computes $q_t, k_t, v_t$ from the single new vector;
2. writes $k_t$ and $v_t$ into slot `position` of a cache with a fixed number of slots, `context`
   (`cache["k"].at[:, :, position].set(k)` returns a new array, as always in JAX);
3. scores $q_t$ against **all** slots and masks the empty ones with
   `jnp.arange(context) <= position`. The empty slots hold zeros, which would score 0, not
   $-\infty$, and would receive weight without the mask. This vector is row $t$ of the causal
   mask;
4. returns the weighted sum of the cached values.

There is one cache per layer, because each layer has its own keys and values; `init_cache`
builds a list of `layers` dictionaries. For one sequence the cache holds
$2 \cdot N \cdot C \cdot D$ numbers: $2 \cdot 6 \cdot 256 \cdot 384 = 1{,}179{,}648$ in the full
configuration, about 4.7 MB in `float32`. Memory is what a KV cache trades for time.

`generate_cached` has two phases. It first feeds the prompt token by token (a `scan` named
`feed`) to fill the cache, keeping the logits after the last prompt token. Then each step
samples a token from the last logits, feeds it, and gets the next logits.

### How much work is saved

Count the work of one generation step for one layer, with $C$ the context length:

| | Naive (full buffer, as in the notebook) | KV cache (as in the notebook) |
|---|---|---|
| positions through the projections and the MLP | $C$ | $1$ |
| query-key scores per head | $C^2$ | $C$ |

Both rows shrink by a factor of $C$, so the gap grows with the context length. A cache that
only looked at the filled slots would compute $n$ scores at step $n$ instead of $C$, but a
fixed size is what `jit` wants and one matrix-vector product over $C$ slots is cheap.

![Two log-scale plots comparing naive generation with a key-value cache for a context of 256: query-key scores per generated token, and the cumulative number of token positions processed](figures/kv_cache_cost.png)

*Operation counts for $C = 256$, per layer. These are counts derived from the algorithm, not timings: measured speed-ups are smaller or larger depending on the hardware, because parallel hardware absorbs part of the extra work of the naive loop. The notebook measures tokens per second for both.*

### Same result, up to rounding

The cached path computes the same quantities with different operations (an `einsum` over one
query instead of a batched matrix product), so floating-point results differ in the last bits.
The notebook checks that the logits agree within `2e-3`, absolute and relative. When
sampling, the two paths use the same keys and almost the same logits, so they usually choose
the same tokens; a near-tie can resolve differently, and from that token on the texts differ.
That is rounding, not a bug.

The cache also shares the limit of the position table: `prompt + length` must fit in `context`.

**In the notebook:** "Generation, the slow way" (`sample_token`, `generate_naive`), "Generation with a KV cache" (`CausalSelfAttention.decode`, `Block.decode`, `GPT.init_cache`, `GPT.decode_step`, `generate_cached`), "The cache must give the same answer" and "Text and timing".

## How it maps to PyTorch / Keras

| Concept | PyTorch | Keras 3 | This notebook (Flax NNX, Optax) |
|---|---|---|---|
| Embedding table | `nn.Embedding` | `layers.Embedding` | `nnx.Embed` (NaN, not an error, for an out-of-range index) |
| Linear layer | `nn.Linear`, weight `(out, in)` | `layers.Dense` | `nnx.Linear`, kernel `(in, out)` |
| Causal attention | `F.scaled_dot_product_attention(..., is_causal=True)` | `layers.MultiHeadAttention` called with `use_causal_mask=True` | written by hand; `nnx.MultiHeadAttention` with a `mask` in exercise 1 |
| Causal mask storage | `register_buffer("mask", torch.tril(...))` | built by the layer | `jnp.tril(...)` inside `__call__`; a constant after `jit` |
| Train / eval mode | `model.train()`, `model.eval()` | `training=` argument | `nnx.view(model, deterministic=False / True)` |
| Dropout randomness | global generator | global or seeded generator | explicit `rngs` argument |
| No decay on biases and norms | two parameter groups | `exclude_from_weight_decay` | `optax.adamw(..., mask=decay_mask)` |
| Gradient clipping | `clip_grad_norm_` before `optimizer.step()` | `global_clipnorm=` | `optax.clip_by_global_norm` first in `optax.chain` |
| Learning-rate schedule | `lr_scheduler` object stepped by hand | `LearningRateSchedule` | a function of the step, passed as the learning rate |
| Generation loop | Python `for` loop, tensors grow | Python loop | `jax.lax.scan` over fixed-size buffers |
| KV cache | `past_key_values` in Hugging Face models | inside KerasHub models | explicit list of `{"k", "v"}` arrays passed in and returned |
| Sampling | `torch.multinomial(probs, 1)` | `keras.random.categorical` | `jax.random.categorical(key, logits)` |

## Common misunderstandings

- **"The mask is only needed for generation."** It is the opposite. In generation the future
  does not exist yet; in training it is in the input, and the mask is the only thing that
  stops the model from reading it.
- **"The transformer processes tokens in parallel, so generation is parallel too."** Training is
  parallel over positions because all targets are known. Generation is sequential: token $t+1$
  must be sampled before token $t+2$ can be computed.
- **"The KV cache is an approximation."** It is exact up to floating-point rounding, and only
  because attention is causal. A bidirectional model (the ViT of notebook 11, BERT) cannot use
  it: a new token would change every earlier representation.
- **"The cache stores attention outputs."** It stores keys and values, per layer and per head.
  The attention weights of the new token must be recomputed, because they depend on its query.
- **"$\sqrt{d}$ uses the model width."** It uses the width of one head.
- **"Attention weights tell what the model thinks is important."** They describe one head in one
  layer. Information is mixed further by later layers and by the residual path, so a heatmap
  is a description of a mechanism, not an explanation of a prediction.
- **"A lower loss means a better model than the LSTM."** Only for the same tokenizer. The unit
  changed from characters to BPE tokens.
- **"Weight decay is L2 regularisation."** With Adam the two differ; AdamW applies the decay
  after the adaptive scaling, and here only to matrices.
- **"Position embeddings tell the model about distances."** A learned table gives each position an
  independent vector. Any notion of distance has to be learned; sinusoidal and rotary
  encodings build it in.

## References

From the notebook:

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762): Vaswani et al., the transformer paper.
- [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf): Radford et al., the GPT-2 paper; the pre-norm decoder-only layout used here.
- [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909): Sennrich et al., byte-pair encoding for text.
- [Layer Normalization](https://arxiv.org/abs/1607.06450): Ba et al.
- [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101): Loshchilov and Hutter, the AdamW paper.
- [Flax API: Attention](https://flax.readthedocs.io/en/latest/api_reference/flax.nnx/nn/attention.html): `nnx.MultiHeadAttention`, the built-in layer for exercise 1.
- [Optax: Optimizer Schedules](https://optax.readthedocs.io/en/latest/api/optimizer_schedules.html): `warmup_cosine_decay_schedule`.
- [Hugging Face Tokenizers](https://huggingface.co/docs/tokenizers/index): the library used to train the BPE vocabulary.
- [nanoGPT](https://github.com/karpathy/nanoGPT): Karpathy's compact PyTorch GPT, a useful side-by-side read.

Added for this document:

- [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980): Kingma and Ba, the moment estimates and bias correction of section 6.
- [Gaussian Error Linear Units (GELUs)](https://arxiv.org/abs/1606.08415): Hendrycks and Gimpel.
- [Using the Output Embedding to Improve Language Models](https://arxiv.org/abs/1608.05859): Press and Wolf, weight tying.
- [On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745): Xiong et al., pre-norm against post-norm and the role of warmup.
- [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864): Su et al., RoPE, for exercise 4.
