# 12 · Tunix tour and inference — Theory

This is the companion to the notebook `12_tunix_tour_and_inference.ipynb`. The notebook
loads a pretrained chat model with Tunix and generates text with it. This document
develops the ideas the notebook uses but has no room to derive: what a decoder-only
language model computes, why chat templates exist, how sampling strategies reshape a
distribution, and what the KV cache stores and costs.

## What this document covers

- Where Tunix sits in the JAX stack, and why a model needs a mesh even on one device.
- The decoder-only language model as a function from token ids to next-token logits,
  with a parameter count worked out for Qwen2.5-0.5B.
- Tokenization and chat templates: what the model's input really looks like.
- The explicit inputs of a forward pass: positions (rotary embeddings) and the
  `[batch, length, length]` attention mask.
- Decoding: greedy, temperature, top-k, top-p, and the log-probability of a sequence.
- The KV cache: what is stored, how much work it saves, how much memory it takes, and
  why grouped-query attention shrinks it.
- Explicit random keys and why "no seed" means "the same sample every time".
- Compilation by shape and the arithmetic of batched generation.

## 1. Tunix, and the mesh

Tunix is a library for *post-training*: everything done to a language model after
pretraining (inference, supervised fine-tuning, reinforcement learning, preference
tuning, distillation). It does not introduce a new model abstraction. A Tunix model is a
Flax `nnx.Module`, its optimizer is an Optax transformation, its adapters come from Qwix
and its device placement is a `jax.sharding.Mesh`. What you learned in Parts 1 and 2
applies without change.

A **mesh** is a named grid of devices. Model code does not say "put this matrix on GPU
0"; it says "this matrix may be split along the axis called `fsdp`". The mesh gives the
axis names a size. Tunix models use two names, `fsdp` (the axis the batch and the
weights are spread over) and `tp` (a second axis for splitting large matrices). With one
device the mesh has shape `(1, 1)`: nothing is split, but the axis names must still exist
because the annotations inside the model refer to them.

JAX has two kinds of mesh axes. With an `Auto` axis the compiler decides how each
intermediate array is laid out. With an `Explicit` axis the layout is part of each
array's type and every operation must state the layout of its result. Tunix models are
written for `Auto` axes. Recent JAX versions default to `Explicit`, which is why the
notebook passes `axis_types=(jax.sharding.AxisType.Auto,) * 2`; without it the
pretrained model loads and then fails on its first forward pass with a
`ShardingTypeError`.

**In the notebook:** sections "What Tunix is" and "The mesh".

## 2. What a decoder-only language model computes

### The function

A decoder-only language model defines a probability distribution over the next token
given all previous tokens. For a vocabulary $V$ and a token sequence
$x_1, \dots, x_L$ with $x_t \in \lbrace 0, \dots, \lvert V \rvert - 1 \rbrace$, the model computes
one vector of logits per position:

$$
z_t = f_\theta(x_1, \dots, x_t) \in \mathbb{R}^{\lvert V \rvert}, \qquad
p_\theta(x_{t+1} = v \mid x_{\le t}) = \frac{\exp z_{t,v}}{\sum_{u} \exp z_{t,u}} .
$$

The probability of a whole sequence follows from the chain rule:

$$
\log p_\theta(x_1, \dots, x_L) = \sum_{t=0}^{L-1} \log p_\theta(x_{t+1} \mid x_{\le t}) .
$$

Everything in this part of the course is built on that sum. Supervised fine-tuning
(notebook 13) maximises it on chosen text; GRPO (notebook 14) weights it by rewards;
DPO (notebook 16) compares it between two answers.

Inside $f_\theta$ the layout is the one you built in notebook 10: an embedding lookup,
a stack of blocks (self-attention, then an MLP, each with a normalisation and a residual
connection), a final normalisation and a projection to the vocabulary. A single forward
pass over $L$ tokens returns $L$ rows of logits, because the causal mask makes row $t$
depend only on tokens $1..t$. Row $L$, the last one, is the prediction for the token
that does not exist yet.

### Two details of Qwen2 that the config shows

**Tied embeddings.** Let $E \in \mathbb{R}^{\lvert V \rvert \times d}$ be the embedding
table and $h_t \in \mathbb{R}^{d}$ the final hidden state at position $t$. With
`use_tied_embedding=True` the output projection reuses the same table:

$$
z_t = E  h_t .
$$

Logit $z_{t,v}$ is the dot product between the hidden state and the embedding of token
$v$. There is no separate output matrix to store or to train.

**Grouped-query attention (GQA).** In standard multi-head attention each of the $H$
heads has its own query, key and value projections. GQA keeps $H$ query heads but only
$H_{kv} < H$ key/value heads; each key/value head is shared by a group of
$H / H_{kv}$ query heads. Qwen2.5-0.5B has $H = 14$ and $H_{kv} = 2$, so each key/value
head serves 7 query heads. The key and value projections become 7 times smaller, and so
does everything that is stored per key/value head, which matters for the cache in
section 5.

### Worked example: where the parameters are

The configuration of Qwen2.5-0.5B is: 24 layers, embedding width $d = 896$, MLP hidden
width $4864$, 14 query heads and 2 key/value heads of dimension 64, vocabulary 151,936.
Counting the weight matrices only:

| Group | Formula | Parameters |
|---|---|---|
| Embedding (also the output layer) | $151{,}936 \times 896$ | 136,134,656 |
| Attention, per layer | $q$: $896 \times 14 \times 64$; $k$, $v$: $896 \times 2 \times 64$ each; $o$: $14 \times 64 \times 896$ | 1,835,008 |
| Attention, 24 layers | | 44,040,192 |
| MLP, per layer | gate and up: $896 \times 4864$ each; down: $4864 \times 896$ | 13,074,432 |
| MLP, 24 layers | | 313,786,368 |
| Total of the matrices | | 493,961,216 |

That is 63.5% in the MLPs, 27.6% in the embedding and 8.9% in attention, which is what
the notebook's bar chart measures on the loaded model (biases and normalisation scales
add well under 0.1 million more). Two readings: the embedding is a large share only
because the model is small (the table grows with the vocabulary, not with depth), and
the attention share is low partly because GQA shrinks $k$ and $v$.

**In the notebook:** section "Loading the model" and the parameter breakdown plot.

## 3. Tokens and the chat template

### Tokenization

The model never sees characters. A tokenizer maps text to a list of integer ids from a
fixed vocabulary of sub-word pieces, and back. Frequent words are one token; rare words
are split into several pieces; a leading space is usually part of the piece. The
practical consequences:

- Lengths are measured in tokens, not characters or words. Every limit in this notebook
  (`max_prompt_length`, `max_generation_steps`, `cache_size`) is in tokens.
- Some ids are **special tokens** that never come from ordinary text: markers for the
  start and end of a turn, an end-of-sequence token and a padding token.
  `tunix.Tokenizer` exposes them as `bos_id()`, `eos_id()` and `pad_id()`.

### Why a chat template

A chat model is still the function of section 2: it continues a token sequence. It was
fine-tuned on conversations serialised in one exact format, so "being the assistant"
is, mechanically, "continuing a text that ends with the header of an assistant turn".
The **chat template** is the function that performs this serialisation. For Qwen, which
uses the ChatML convention, a list of messages becomes:

```text
<|im_start|>system
(system message)<|im_end|>
<|im_start|>user
What is the capital of France? Answer with one word.<|im_end|>
<|im_start|>assistant

```

Three points follow from the format.

1. `add_generation_prompt=True` appends the last line, `<|im_start|>assistant` and a
   newline. The first token the model predicts is then the first token of the answer.
   Without it, the most likely continuation may be another header, not an answer.
2. `<|im_end|>` closes each turn, and it is also the tokenizer's end-of-sequence token.
   The model learned to emit it when its answer is complete, which is how generation
   knows when to stop.
3. If you give no system message, Qwen's template inserts a default one. The prompt is
   therefore longer than the user text suggests; count tokens after templating.

Skipping the template is not an error. The model still produces text, but from an input
that is unlike its fine-tuning data, so the answers are worse and the stopping behaviour
is unreliable.

**In the notebook:** section "The tokenizer and the chat template".

## 4. One forward pass: positions and the attention mask

A Tunix model is called as `logits, cache = model(input_tokens, positions, cache,
attention_mask)`. Nothing is implied: the caller supplies the positions and the mask.
This section explains what the two extra inputs are.

### The attention mask

Scaled dot-product attention for one head computes, for query position $i$ and key
position $j$,

$$
s_{ij} = \frac{q_i^\top k_j}{\sqrt{d_h}}, \qquad
a_{ij} = \frac{M_{ij} \exp s_{ij}}{\sum_{j'} M_{ij'} \exp s_{ij'}}, \qquad
o_i = \sum_j a_{ij}  v_j ,
$$

where $d_h$ is the head dimension and $M_{ij} \in \lbrace 0, 1 \rbrace$ is the mask: position $i$
may read position $j$ only where $M_{ij} = 1$. Two conditions are combined:

- **Causal**: $j \le i$. A token must not see the future, otherwise row $t$ of the
  logits would not be a prediction.
- **Padding**: token $j$ is real. Sequences in a batch are padded to one length, and
  padding must not influence real tokens.

$$
M_{ij} = [ j \le i ] \cdot [ \text{token } j \text{ is not padding} ] .
$$

This is exactly what `sft_utils.make_causal_attn_mask(mask)` builds from the
`[batch, length]` padding mask: a lower-triangular matrix multiplied by the padding mask
along the key axis, giving a `[batch, length, length]` array.

![Three 7 by 7 grids: a lower-triangular causal mask, a padding mask that removes the two padded key columns, and their product](figures/causal_padding_mask.png)

*The mask for one left-padded row of a batch. The rows of padding queries end up empty;
their outputs are meaningless and are never read.*

### Positions and rotary embeddings

Attention by itself is blind to order: permuting the keys permutes the weights and
leaves the sum unchanged. Qwen2 injects order with **rotary position embeddings
(RoPE)**, and the `positions` argument is what feeds them.

RoPE splits each query and key vector into $d_h / 2$ pairs of coordinates and treats
each pair as a point in the plane. The pair with index $i$ of a token at position $m$ is
rotated by the angle $m \theta_i$:

$$
R(m\theta_i) = \begin{pmatrix} \cos m\theta_i & -\sin m\theta_i \\ \sin m\theta_i & \cos m\theta_i \end{pmatrix},
\qquad \theta_i = b^{-2i/d_h}, \quad i = 0, \dots, d_h/2 - 1 ,
$$

with base $b$ (`rope_theta` in the config, $10^6$ for this model). Rotations preserve
dot products up to the angle between them, so for a query at position $m$ and a key at
position $n$:

$$
\big(R(m\theta_i) q\big)^\top \big(R(n\theta_i) k\big) = q^\top R\big((n - m)\theta_i\big) k .
$$

The attention score depends on the positions only through the offset $n - m$. That is
the property that makes RoPE a *relative* position encoding although it is applied to
each token separately, and it is why it combines well with a cache: a key rotated once
for position $n$ stays valid for every later query.

![Left: a unit vector drawn at positions 0 to 5, each rotated by the same additional angle. Right: wavelength of each coordinate pair on a log scale for two bases](figures/rotary_positions.png)

*Left: one coordinate pair at successive positions. Right: the wavelength
$2\pi/\theta_i$ of each of the 32 pairs for a head dimension of 64. The first pairs
repeat every few tokens and resolve neighbours; the last ones turn so slowly that they
separate positions thousands of tokens apart.*

Because the rotation uses the position number, padding must not shift the real tokens.
`sft_utils.build_positions_from_mask(mask)` derives positions from the padding mask by a
cumulative count of real tokens, so the first real token gets position 0 wherever the
padding sits.

**In the notebook:** section "One forward pass by hand" (`next_token_logits`).

## 5. Decoding: from logits to text

Generation is a loop around the forward pass: take the last row of logits, choose a
token, append it, repeat until the end-of-sequence token or a length limit. The choice
rule is the *decoding strategy*.

```mermaid
flowchart TD
    A["messages (system, user)"] --> B["apply_chat_template(add_generation_prompt=True)"]
    B --> C["tokenizer.encode, left-pad to max_prompt_length"]
    C --> D["prompt pass: run all prompt tokens, fill the KV cache"]
    D --> E["logits for the next token"]
    E --> F{"top_p given?"}
    F -- "no" --> G["greedy: argmax"]
    F -- "yes" --> H["divide by temperature, truncate, sample with the key"]
    G --> I["new token"]
    H --> I
    I --> J{"end-of-sequence, or max_generation_steps reached?"}
    J -- "no" --> K["decode step: one token in, append its keys and values to the cache"]
    K --> E
    J -- "yes" --> L["tokenizer.decode: SamplerOutput.text"]
```

### Greedy decoding

Greedy decoding picks $x_{t+1} = \arg\max_v z_{t,v}$. It is deterministic and, for
short factual answers, usually what you want. It maximises each step separately, which
is not the same as maximising the probability of the whole sequence: a slightly less
likely first token can lead to a far more likely continuation. Beam search addresses
that by keeping several candidate sequences; the notebook does not use it.

### Temperature

Sampling draws $x_{t+1}$ from the distribution instead of taking its mode. Temperature
$T > 0$ rescales the logits first:

$$
p_T(v) = \frac{\exp(z_v / T)}{\sum_u \exp(z_u / T)} .
$$

The ratio of two probabilities is $p_T(v) / p_T(u) = \exp\big((z_v - z_u)/T\big)$.
With $T < 1$ every logit gap is stretched and the distribution sharpens; with $T > 1$
gaps shrink and it flattens. The limits are $T \to 0$, all the mass on the largest
logit (greedy), and $T \to \infty$, the uniform distribution.

A worked example with three logits $z = (2, 1, 0)$:

| $T$ | $z / T$ | $\exp$ | Probabilities |
|---|---|---|---|
| 0.5 | $(4, 2, 0)$ | $(54.60, 7.39, 1)$ | $(0.867, 0.117, 0.016)$ |
| 1.0 | $(2, 1, 0)$ | $(7.39, 2.72, 1)$ | $(0.665, 0.245, 0.090)$ |
| 2.0 | $(1, 0.5, 0)$ | $(2.72, 1.65, 1)$ | $(0.506, 0.307, 0.186)$ |

![Left: grouped bars of ten token probabilities at temperatures 0.5, 1.0 and 1.5. Right: entropy of the distribution rising from zero towards ln 10 as temperature grows](figures/temperature_softmax.png)

*The same ten toy logits at three temperatures, and the entropy
$-\sum_v p_T(v) \ln p_T(v)$ as a function of $T$. Entropy goes to 0 as $T \to 0$ and
approaches $\ln 10$, the entropy of the uniform distribution, as $T$ grows.*

### Top-k and top-p

A language model's distribution has a long tail: tens of thousands of tokens with tiny
probabilities whose sum is not tiny. Sampling from the full distribution occasionally
picks one of them, and one bad token can derail the rest of the text. Truncation removes
the tail before sampling.

- **Top-k** keeps the $k$ most likely tokens and renormalises. The set has a fixed size
  whatever the shape of the distribution.
- **Top-p**, or nucleus sampling, sorts the tokens by probability and keeps the smallest
  prefix whose total probability reaches $p$. The set is small when the model is
  confident and large when it is not.

Formally, with tokens sorted so that $p_{(1)} \ge p_{(2)} \ge \dots$, the nucleus is
$\lbrace (1), \dots, (m) \rbrace$ with $m = \min\lbrace  m : \sum_{i \le m} p_{(i)} \ge p  \rbrace$, and the
sampling distribution is $p_{(i)} / \sum_{j \le m} p_{(j)}$ on that set and zero
elsewhere.

Worked example with the sorted probabilities
$(0.38, 0.22, 0.14, 0.09, 0.06, 0.04, 0.03, 0.02, 0.01, 0.01)$. The cumulative sums are
$0.38, 0.60, 0.74, 0.83, \dots$ With $p = 0.8$ the first prefix that reaches 0.8 has 4
tokens (mass 0.83), and the renormalised probabilities are
$(0.458, 0.265, 0.169, 0.108)$. With top-k and $k = 3$ the mass kept is 0.74 and the
result is $(0.514, 0.297, 0.189)$.

![Three panels: the full ten-token distribution with its cumulative curve, the result of top-k with k=3, and the result of top-p with p=0.8, which keeps four tokens](figures/topk_topp_truncation.png)

*Truncation on the worked example. Grey bars are the original probabilities, green bars
the distribution that is sampled from.*

One rule of the Tunix sampler differs from what the names suggest, and the notebook
checks it: **without `top_p` (and without a beam size) the sampler is greedy, whatever
the temperature.** Passing `top_p=1.0` is how you ask for plain sampling from the full
distribution.

### The log-probability of an answer

With `return_logprobs=True` the sampler returns $\log p_\theta(x_{t+1} \mid x_{\le t})$
for each generated token. Their sum is the log-probability of the answer given the
prompt (the chain rule of section 2). A sum over more tokens is more negative, so to
compare answers of different lengths use the mean per token, as the notebook's exercise
does. Greedy decoding maximises each term given its own prefix, which makes its mean
usually, not always, the higher one.

**In the notebook:** the temperature figure in "One forward pass by hand", sections "The
sampler" and "Sampling, and the seed trap", and exercises 1 to 3.

## 6. The KV cache

### What is recomputed without it

Suppose the prompt has $P$ tokens and you generate $n$ more. Without a cache, step $t$
runs the full model over all $P + t$ tokens to obtain one new row of logits. The number
of token positions pushed through the layers is

$$
\sum_{t=0}^{n-1} (P + t) = nP + \frac{n(n-1)}{2} .
$$

But the causal mask guarantees that the hidden states of earlier positions do not
change when tokens are appended: position $j$ only ever reads positions $\le j$. All
that recomputation produces values already known.

### What is stored

Look at what a new position $i$ needs from an old position $j$ in the attention formula
of section 4: its key $k_j$ and its value $v_j$, in every layer. Nothing else. The KV
cache stores those two vectors for every past position, every layer and every key/value
head. A decoding step then processes **one** token: it computes that token's query, key
and value in each layer, appends the key and value to the cache, and attends over the
cached keys. The work becomes

$$
P + (n - 1) \quad \text{token positions,}
$$

the prompt once and then one position per step. For $P = 32$ and $n = 32$ that is 63
positions against 1,520. (Each cached step still attends over all previous keys, so the
cost per step grows linearly with the length; what disappears is the quadratic number
of passes through the MLPs and projections.)

### What it costs

In JAX the cache must have a static shape, so it is allocated up front for the largest
total length you will allow. `CacheConfig` carries exactly the numbers that determine
its size:

$$
\text{cached numbers per batch row} = 2 \times \text{num\_layers} \times \text{num\_kv\_heads} \times \text{head\_dim} \times \text{cache\_size} .
$$

The factor 2 is keys plus values. For Qwen2.5-0.5B and the notebook's `cache_size` of
256: $2 \times 24 \times 2 \times 64 \times 256 = 1{,}572{,}864$ numbers per row, or
6,144 per token. Had the model used 14 key/value heads, the same cache would hold
11,010,048 numbers per row. This is the practical payoff of grouped-query attention.

![Left: token positions processed to generate n tokens, growing quadratically without a cache and linearly with one, on a log scale. Right: cached numbers per batch row against cache size for 14 and for 2 key/value heads](figures/kv_cache_cost.png)

*Left: work to generate $n$ tokens after a 32-token prompt. Right: size of the cache per
batch row for a 24-layer model with head dimension 64, with and without grouping of the
key/value heads.*

Two consequences for the sampler's arguments:

- **`cache_size` is a hard limit.** `max_prompt_length + max_generation_steps` must fit
  in it; the sampler checks this before running and raises a `ValueError`.
- **The cache is allocated in full for every row of the batch.** A `cache_size` far
  above what you need costs memory that grows with the batch size.

**In the notebook:** section "The sampler", including "The cache size is a hard limit".

## 7. Randomness: explicit keys and the seed trap

JAX has no global random state (notebook 04). A random draw is a pure function of a
**key**: the same key always produces the same draw. To get a different draw you must
supply a different key, typically by splitting an existing one.

A sampler built on this rule needs a key from its caller. The Tunix sampler takes it as
`seed`, an integer or a JAX key. If you pass nothing, it uses key 0, on every call. The
decoding loop derives its per-step and per-row randomness from that one key, so:

- Within one call, the rows of a batch receive different random numbers. A batch of the
  same prompt repeated three times gives three samples.
- Across calls with the same inputs and no seed, the whole computation is the same pure
  function of the same key, so the output is identical. Sampling is "on", and the result
  is still deterministic.

In PyTorch, `model.generate(do_sample=True)` advances a global generator as a side
effect, so repeated calls differ without any action from you. That habit is what makes
the trap easy to fall into. It is not only cosmetic: GRPO (notebook 14) learns from the
differences between several sampled answers to one prompt, and identical samples carry
no learning signal. Tunix issue #2398 reports this for the agentic learner. The
notebook's `SeededSampler` wrapper fixes it by passing an incrementing seed whenever
none is given.

**In the notebook:** section "Sampling, and the seed trap".

## 8. Compilation and batching

### One compilation per shape

`jax.jit` compiles a function for the shapes and dtypes of its arguments (notebook 03).
The sampler compiles two functions on first use, one that processes the prompt and one
that runs the decoding loop. Their shapes are fixed by three numbers: the batch size,
`max_prompt_length` and `max_generation_steps`. Change any of them and the next call
compiles again; repeat a combination and the compiled code is reused.

This is the reason for padding prompts to a fixed `max_prompt_length`. Without a fixed
length, every prompt with a new token count would be a new shape. Prompts are padded on
the **left** for generation, so that the last column holds the last real token of every
row and new tokens are appended on the right of all rows at once.

### Why batching raises throughput

A decoding step for a batch of $B$ rows costs roughly

$$
t_{\text{step}}(B) \approx a + bB ,
$$

where $a$ is overhead that does not depend on the batch (dispatch, kernel launches,
memory traffic for the weights) and $b$ is the marginal cost of one more row. Throughput
in tokens per second is

$$
\frac{B}{a + bB} ,
$$

which grows almost linearly while $bB \ll a$ and saturates at $1/b$ when the device is
full. On a GPU with capacity to spare, $a$ dominates for small batches, so decoding
eight prompts takes little longer than decoding one. On a CPU, $b$ dominates much
earlier. The notebook measures the curve; this formula is only the reason for its
shape. Two details make measured numbers deviate from it: rows that emit the
end-of-sequence token stop counting as generated tokens, and the first call at each
shape includes compilation.

**In the notebook:** section "Speed: compilation and batching".

## How it maps to PyTorch / Keras

| Concept | PyTorch ecosystem | JAX / Tunix in this lab |
|---|---|---|
| Load a pretrained causal LM | `AutoModelForCausalLM.from_pretrained(id)` | `AutoModel.from_pretrained(id, mesh)` returns `(model, local_path)` |
| Device placement | `model.to("cuda")`, `device_map` | a `jax.sharding.Mesh` with axes `("fsdp", "tp")` and `Auto` axis types |
| Model object | `torch.nn.Module` | `flax.nnx.Module`; `nnx.state`, `nnx.iter_graph` work on it |
| Tokenizer | `AutoTokenizer` | `tunix.Tokenizer(tokenizer_type="huggingface", ...)` |
| Chat formatting | `tokenizer.apply_chat_template` | `tokenizer.apply_chat_template` (same template) |
| Forward pass | `model(input_ids, attention_mask=)`; positions and causal mask built inside | `model(input_tokens, positions, cache, attention_mask)`; positions and a `[B, L, L]` mask built by the caller |
| Generation | `model.generate(...)` | `tunix.Sampler(...)(input_strings=[...], ...)` |
| Sampling switch | `do_sample=True` | passing `top_p` |
| KV cache | `past_key_values`, grows dynamically | fixed-size cache declared with `CacheConfig(cache_size=...)` |
| Random state | global generator, `torch.manual_seed` | explicit `seed` per call; none means key 0 |
| Variable prompt lengths | handled dynamically | pad to `max_prompt_length` to avoid recompiling |

## Common misunderstandings

- **"Temperature above zero means sampling."** Not in the Tunix sampler. Without
  `top_p` it decodes greedily and ignores the temperature.
- **"Sampling without a seed is random."** It uses key 0 every time. Two calls give the
  same text.
- **"`top_p=1.0` does nothing."** It keeps the whole distribution, but it is also the
  switch from greedy decoding to sampling.
- **"Greedy decoding returns the most likely answer."** It returns the answer whose
  every token was the most likely one given the tokens before it. The most likely
  *sequence* can be a different one.
- **"The KV cache changes the result."** It is an exact reuse of values that would be
  recomputed identically. The notebook's check that the sampler's first greedy token
  equals the `argmax` of a cache-free forward pass relies on this.
- **"A bigger `cache_size` is harmless."** It is allocated in full, per batch row,
  whether or not the text reaches that length.
- **"The chat template is a convenience."** It is the input distribution the model was
  fine-tuned on. Without it the model is being used out of distribution.
- **"The mesh only matters with several GPUs."** The model's sharding annotations name
  the mesh axes, so a `(1, 1)` mesh is still required, and its axes must be `Auto`.
- **"The first call is slow because the model is warming up."** It is compiling, and it
  will compile again for every new batch size, prompt length or step count.
- **"Positions are just 0, 1, 2, ..."** Only without padding. With padded batches they
  come from the mask, so that real tokens keep the positions they would have alone.

## References

From the notebook:

- [Tunix on GitHub](https://github.com/google/tunix) and the [Tunix documentation](https://tunix.readthedocs.io/en/latest/).
- [google-tunix 0.1.8 on PyPI](https://pypi.org/project/google-tunix/0.1.8/): the version pinned here, with its dependency ranges.
- [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct): the model card.
- [Qwen2.5 Technical Report](https://arxiv.org/abs/2412.15115): the model family.
- [Chat templates](https://huggingface.co/docs/transformers/chat_templating): Hugging Face guide to the format used by `apply_chat_template`.
- [The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751): Holtzman et al., nucleus (top-p) sampling.
- [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864): Su et al., what the `positions` argument feeds.
- [JAX: Introduction to parallel programming](https://docs.jax.dev/en/latest/sharded-computation.html): meshes and sharding.
- [JAX installation](https://docs.jax.dev/en/latest/installation.html): CPU and CUDA wheels.
- Tunix issues: [#2398](https://github.com/google/tunix/issues/2398) (every sampler call uses key 0 by default), [#686](https://github.com/google/tunix/issues/686) and [#884](https://github.com/google/tunix/issues/884) (asyncio errors when loading Gemma in a notebook).

Added for this document:

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762): Vaswani et al., scaled dot-product attention and the transformer block.
- [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245): Ainslie et al., grouped-query attention.
- [Using the Output Embedding to Improve Language Models](https://arxiv.org/abs/1608.05859): Press and Wolf, tied input and output embeddings.
- [Hierarchical Neural Story Generation](https://arxiv.org/abs/1805.04833): Fan et al., top-k sampling.
