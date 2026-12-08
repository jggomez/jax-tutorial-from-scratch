# 04 · `vmap` and random numbers — Theory

A companion to [`04_vmap_and_prng.ipynb`](04_vmap_and_prng.ipynb). The notebook shows the calls; this
document explains what they compute and why JAX is built this way.

## What this document covers

- What `jax.vmap` means mathematically, and how it differs from a loop.
- How `in_axes` and `out_axes` select the batch axis, and what nesting two `vmap`s gives.
- Per-example gradients: the formula, a worked number, and what they cost.
- Why JAX has no global random generator, and how a counter-based, splittable generator works.
- `split` and `fold_in`: the two ways to derive keys, and the single-use rule.
- Keys under `vmap`: one key per example.
- The mathematics behind the two randomized pieces the notebook builds: inverted dropout and
  He initialization.
- Monte Carlo error, for the exercise that estimates pi.

## 1. What `vmap` is

Let $f$ be a function of one example, $f : \mathbb{R}^{d} \to \mathbb{R}^{k}$. Its batched version takes
a stack of $B$ examples $X \in \mathbb{R}^{B \times d}$ and returns a stack of results:

$$
\operatorname{vmap}(f)(X)[i] = f(X[i]) \qquad i = 0, \dots, B-1 .
$$

That equation is the whole specification. Any way of computing the right-hand side is a correct
implementation, including a Python loop. What makes `vmap` useful is how it computes it: it does
not call `f` $B$ times. It traces `f` once, as `jit` does in notebook 03, and replaces every primitive
operation by its **batching rule**, a version of the primitive that carries one extra axis.

Take the notebook's `predict(w, x) = tanh(x @ w)` with `x` of shape `(3,)`:

| Primitive in `predict` | Unbatched shapes | Batching rule when `x` has a batch axis |
|---|---|---|
| `x @ w` (vector dot vector) | `(3,) , (3,) -> ()` | matrix times vector: `(B, 3) , (3,) -> (B,)` |
| `tanh` | `() -> ()` | the same elementwise `tanh`: `(B,) -> (B,)` |

So `vmap(predict, in_axes=(None, 0))` is the program `tanh(X @ w)`: the batched code you would have
written by hand in PyTorch. The loop over examples never exists. This is why the result is as fast as
manual batching, and why the notebook's timing cell shows a large gap against the Python loop: the
loop pays the cost of dispatching each operation once per example, and the vmapped function pays it
once per batch.

Worked numbers, with the notebook's `w = (0.5, -1, 2)` and `single = (1, 2, 3)`:

$$
z = x \cdot w = 0.5 - 2 + 6 = 4.5, \qquad \tanh(4.5) \approx 0.99975 .
$$

The batch rows are `single` times 1, 2, 3 and 4, so $z = (4.5,\ 9,\ 13.5,\ 18)$ and every output is
within $2.5 \times 10^{-4}$ of 1. The model is deep in the flat part of `tanh`. Keep that in mind: it
explains two things later (tiny gradients, and noise that only shows in the fourth decimal).

Because `vmap` works by tracing, it has the same restriction as `jit`: a Python `if` on a value that
depends on a batched input cannot be traced. Use `jnp.where` or `jax.lax.cond`.

```mermaid
flowchart LR
    F["f written for one example"] --> T["trace f once"]
    T --> R["replace each primitive by its batching rule"]
    R --> B["batched function: one extra axis everywhere"]
    B --> J["jit: compile with XLA"]
    J --> O["one call for the whole batch"]
```

**In the notebook:** Part 1, the `predict` cell, and the "`vmap` versus a Python loop" timing cell.

## 2. `in_axes`, `out_axes` and pytrees

`in_axes` has one entry per positional argument. An integer names the axis of that argument that
indexes the batch; `None` means the argument has no batch axis and the same value is used for every
example. With two arguments and `in_axes=(None, 0)`:

$$
\operatorname{vmap}(f)(a, B)[i] = f(a,\ B[i]) .
$$

`out_axes` (default `0`) says where the batch axis goes in the result. All batched arguments must
agree on the batch size, which `vmap` reads from the selected axis.

An argument may be a pytree (notebook 05). The axis spec then applies to every leaf. In the
notebook's ensemble example the parameters are

- `w` of shape `(5, 3, 2)` and `b` of shape `(5, 2)`, with `in_axes=(0, None)`,

so example $i$ sees `w[i]` of shape `(3, 2)` and `b[i]` of shape `(2,)`: five independent models. The
input `single` is shared. The result has shape `(5, 2)`: one output of size 2 per model. No change to
`affine` was needed, because `affine` never mentions a batch.

**In the notebook:** "`in_axes` and `out_axes`", the `affine` cell.

## 3. Nesting: all pairs

Each `vmap` adds one axis. The notebook builds

```python
pairwise = jax.vmap(jax.vmap(squared_distance, in_axes=(None, 0)), in_axes=(0, None))
```

Read it from the inside. The inner `vmap` maps over the second argument: it turns $d(a, b)$ into
$g(a, B)[j] = d(a, B[j])$. The outer `vmap` maps $g$ over its first argument:

$$
\text{pairwise}(A, B)[i, j] = d(A[i], B[j]) = \sum_{c} \left(A[i, c] - B[j, c]\right)^2 .
$$

The outer `vmap` owns the first output axis and the inner one the second. For 6 points in 2
dimensions the result is a $6 \times 6$ matrix; it is symmetric, and its diagonal is zero because
$d(a, a) = 0$, which is what the notebook asserts. What actually runs is one broadcasted subtraction
of shape `(6, 6, 2)` followed by a sum, the same thing as `((A[:, None] - B[None]) ** 2).sum(-1)`.

![Left: six points in the plane with one pair joined by a line. Right: the six by six matrix of squared distances with that pair's cell outlined.](figures/nested_vmap_pairwise.png)

*The function is written for one pair of points (left). Two nested `vmap`s evaluate it for every pair
(right); the outlined cell is the pair drawn on the left. Points are random numbers drawn with numpy.*

**In the notebook:** "Nesting `vmap`", the `squared_distance` cell; exercise 1 (cosine similarity
matrix) is the same construction.

## 4. Per-example gradients

For a dataset of $B$ examples the training loss is a mean of per-example losses:

$$
L(w) = \frac{1}{B} \sum_{i=1}^{B} \ell(w, x_i, y_i) .
$$

Reverse-mode autodiff on $L$ returns $\nabla L$, a single array with the shape of $w$. The individual
terms $\nabla_w \ell(w, x_i, y_i)$ are summed inside the backward pass and are not available
afterwards. In JAX they are one composition away:

```python
jax.vmap(jax.grad(example_loss), in_axes=(None, 0, 0))(w, batch, targets)   # shape (B, 3)
```

`grad(example_loss)` is a function of one example that returns an array shaped like `w`; `vmap` adds
the batch axis in front. Differentiation is linear, so

$$
\frac{1}{B} \sum_{i=1}^{B} \nabla_w \ell(w, x_i, y_i) = \nabla_w L(w) ,
$$

and the notebook checks this identity with `assert_allclose`.

For the notebook's loss $\ell = (\tanh(x \cdot w) - y)^2$, write $z = x \cdot w$. The chain rule gives

$$
\nabla_w \ell = 2\,(\tanh z - y)\,(1 - \tanh^2 z)\; x .
$$

Worked number for the first example, $x = (1, 2, 3)$, $y = 0$, $z = 4.5$:
$1 - \tanh^2(4.5) \approx 4.9 \times 10^{-4}$, so the scalar factor is
$2 \times 0.99975 \times 4.9 \times 10^{-4} \approx 9.9 \times 10^{-4}$ and

$$
\nabla_w \ell \approx 9.9 \times 10^{-4} \cdot (1, 2, 3) , \qquad \lVert \nabla_w \ell \rVert \approx 3.7 \times 10^{-3} .
$$

The gradient is small because the unit is saturated: the factor $1 - \tanh^2 z$ is the slope of
`tanh`, and it decays like $4e^{-2z}$. The other three examples have $z = 9, 13.5, 18$ and
correspondingly smaller gradients, which is what the printed norms in the notebook show.

Why would you want the individual gradients?

- **Differential privacy (DP-SGD).** Each example's gradient is clipped to a norm $C$ before averaging,
  so no single example can move the parameters by more than a bounded amount. Clipping the *mean*
  gradient does not give that guarantee.
- **Diagnostics.** The spread of the per-example gradients around their mean is the noise of the
  mini-batch gradient.
- **Influence estimates**, which compare an example's gradient with others.

The cost: the output has $B \times P$ numbers for $P$ parameters, compared with $P$ for the ordinary
gradient. That is fine for a small model and a real constraint for a large one.

![Left: six arrows from the origin, one per example gradient, and a thicker arrow for their mean. Right: bars of the six gradient norms before and after clipping to a threshold.](figures/per_example_gradients.png)

*Left: per-example gradients of a two-parameter toy model and their mean, which equals the gradient
of the mean loss. Right: clipping each gradient to a threshold $C$, the step that DP-SGD needs and
that is impossible once the gradients have been summed. Synthetic numbers.*

**In the notebook:** "Per-example gradients", the `example_loss` cell.

## 5. Why JAX has no global random generator

`np.random.normal()` and `torch.randn()` read a hidden generator state and advance it. Two calls
return different numbers because the state changed between them. That is a side effect, and it
conflicts with every JAX transformation:

- `jit` runs the Python function once, at trace time. A hidden state update would happen once, and
  the compiled function would return the same "random" numbers on every call.
- `vmap` has no defined order in which examples would consume a shared state.
- On several devices, a single sequential state would force the devices to coordinate.

JAX therefore makes sampling a pure function:

$$
\text{sample} = \operatorname{sampler}(\text{key}, \text{shape}) .
$$

Same key and same shape give the same numbers, on any device, compiled or not. The notebook's first
PRNG cell prints the same three values twice to make that concrete.

### A counter-based generator

The default generator is Threefry (Salmon et al., 2011). A key holds 64 bits. Threefry is a keyed
mixing function: for a fixed key $k$ it maps a counter value $c$ to a block of bits
$F_k(c)$ that looks unrelated to $F_k(c')$ for any other counter and to $F_{k'}(c)$ for any other key.
There is no state to advance. To draw $n$ numbers, the sampler evaluates $F_k(0), F_k(1), \dots$ and
converts the bits to the requested distribution. Each block can be computed independently, so
generation parallelizes and vectorizes.

### `split` and `fold_in`

A program needs many independent streams from one seed. Both derivation functions use the same
mixing function to produce **new keys** instead of samples:

- `jax.random.split(key, n)` returns `n` new keys derived from `key`.
- `jax.random.fold_in(key, i)` returns one new key derived from `key` and the integer `i`.

Statistically, the children behave as independent keys. Derivation is deterministic: the same
parent always gives the same children. That determinism is the reason for the rule the notebook
states:

> A key is consumed once: either passed to a sampler or split.

If you sample with a key and then also split it, or sample with it twice, the outputs are functions
of the same 64 bits and nothing guarantees they are independent. In the extreme case (same sampler,
same shape) they are identical, with correlation exactly 1; that is the notebook's left scatter plot
and exercise 4.

The standard idiom rebinds the name so the parent cannot be used again by accident:

```python
key, subkey = jax.random.split(key)   # `subkey` is used now, `key` carries on
```

`fold_in` is the right tool when an index already exists. With a fixed `base_key`, the key for step
$t$ is `fold_in(base_key, t)`, a function of $t$ alone. It does not depend on how many random draws
happened in steps $0$ to $t-1$, so a run restored from a checkpoint at step 1000 sees the same
randomness as an uninterrupted run. Calling `fold_in` several times on the same key with *different*
integers is the intended use and does not break the single-use rule; using the folded keys' parent
in a sampler as well would.

The notebook's last section derives all its keys like this:

```mermaid
flowchart TD
    S["jax.random.key(3)"] -->|"split"| I["init_key"]
    S -->|"split"| D["dropout_key"]
    I -->|"split(key, 3)"| L0["layer 0 weights"]
    I -->|"split(key, 3)"| L1["layer 1 weights"]
    I -->|"split(key, 3)"| L2["layer 2 weights"]
    D -->|"fold_in(key, 0)"| M0["dropout mask after layer 0"]
    D -->|"fold_in(key, 1)"| M1["dropout mask after layer 1"]
```

Every leaf of this tree is used by exactly one sampler, and no inner node is used by a sampler.

### Typed and legacy keys

`jax.random.key(seed)` returns a scalar array with a dedicated key dtype. `jax.random.PRNGKey(seed)`
returns the same 64 bits as a raw `uint32` array of shape `(2,)`. The raw form can be added,
indexed or reshaped like any integer array, which silently produces invalid keys; the typed form
rejects arithmetic. A batch of $n$ typed keys has shape `(n,)`, and a batch of legacy keys has shape
`(n, 2)`. The notebook prints both dtypes and shapes.

**In the notebook:** Part 2 up to "New-style and legacy keys".

## 6. Keys under `vmap`

A sampler under `vmap` follows the definition from section 1: example $i$ gets
`sampler(keys[i], shape)`. So the keys need a batch axis:

```python
keys = jax.random.split(jax.random.key(7), batch_size)          # shape (batch_size,)
jax.vmap(noisy_predict, in_axes=(0, None, 0))(keys, w, batch)
```

If instead one key is passed with `in_axes=None`, every example evaluates the sampler with the same
key and the same shape, and receives the same noise vector $\varepsilon$. The batch then contains one
noise draw copied $B$ times. Nothing fails; the shapes are right. The effective amount of randomness
is 1 instead of $B$, which, for example, makes a noise-based regularizer far weaker than intended.

In the notebook's demonstration all four inputs are equal, so with a shared key the four outputs are
equal too. The differences it plots are small for the reason found in section 1. The input noise has
standard deviation 0.1 per coordinate, so $z = (x + \varepsilon) \cdot w$ has standard deviation
$0.1\,\lVert w \rVert = 0.1 \sqrt{5.25} \approx 0.23$, and `tanh` at $z = 4.5$ has slope
$\approx 4.9 \times 10^{-4}$. The output moves by about $0.23 \times 4.9 \times 10^{-4} \approx 10^{-4}$:
the fourth decimal, as the notebook says.

**In the notebook:** "Keys and `vmap`", the `noisy_predict` cells and the bar chart.

## 7. Dropout and initialization

### Inverted dropout

The notebook's `dropout(key, x, rate)` draws a mask $m_j \sim \text{Bernoulli}(1 - r)$ for each unit,
where $r$ is the drop rate, and returns

$$
\tilde{x}_j = \frac{m_j\, x_j}{1 - r} .
$$

The division is what "inverted" means. It keeps the expected value unchanged:

$$
\mathbb{E}[\tilde{x}_j] = \frac{(1 - r)\, x_j}{1 - r} = x_j ,
$$

so the evaluation path needs no rescaling: it simply skips dropout. The price is variance. Since
$m_j^2 = m_j$,

$$
\operatorname{Var}[\tilde{x}_j] = \frac{x_j^2 (1 - r)}{(1 - r)^2} - x_j^2 = x_j^2\, \frac{r}{1 - r} .
$$

At $r = 0.5$ a unit with value 1 becomes 0 or 2 with equal probability: mean 1, variance 1. At
$r = 0.1$ it becomes 0 or $1.11$, with variance $0.11$.

![Left: sixteen input activations equal to one and the output of one dropout mask, zero or two. Right: curves of the kept-unit scale and the output variance against the dropout rate.](figures/inverted_dropout.png)

*Left: one mask at rate 0.5 on sixteen units; the mean of a single mask is not exactly 1, only its
expectation is. Right: the scale applied to kept units and the variance added, as functions of the
rate.*

In the notebook's `mlp`, dropout is switched by `if key is not None`. The test is on whether a
Python argument was supplied, not on an array value, so it is resolved at trace time and is allowed
under `jit` (notebook 03). Each layer uses `fold_in(key, index)`, so the two hidden layers get
different masks from one key.

### He initialization

`init_mlp` draws each weight matrix as `normal(k, (fan_in, fan_out)) * sqrt(2 / fan_in)`. The factor
comes from asking that the signal neither shrinks nor grows as it passes through ReLU layers.

Let a layer compute $z_j = \sum_{i=1}^{n} a_i W_{ij}$, where $n$ is `fan_in`, the inputs $a_i$ are the
previous layer's activations and the weights are independent with mean 0 and variance $\sigma^2$.
Then $z_j$ has mean 0 and

$$
\operatorname{Var}[z_j] = n\, \sigma^2\, \mathbb{E}[a^2] .
$$

The next activation is $a' = \max(z, 0)$. Because $z$ is symmetric around 0, the ReLU discards half
of its second moment:

$$
\mathbb{E}[a'^2] = \tfrac{1}{2} \operatorname{Var}[z] = \tfrac{1}{2}\, n\, \sigma^2\, \mathbb{E}[a^2] .
$$

The second moment is preserved from layer to layer exactly when $\tfrac{1}{2} n \sigma^2 = 1$:

$$
\sigma^2 = \frac{2}{n} , \qquad \sigma = \sqrt{2 / \text{fan\_in}} .
$$

With $\sigma^2 = c / n$ in general, the signal is multiplied by $c / 2$ per layer: it halves for
$c = 1$ and grows by 1.5 for $c = 3$. Over 30 layers those factors are about $10^{-9}$ and $10^{5}$.

![Mean squared activation against layer index on a logarithmic axis for three weight variances: one over fan-in falls steadily, two over fan-in stays flat, three over fan-in rises steadily.](figures/he_initialization.png)

*Mean squared activation through 30 random ReLU layers of width 256 for three weight scales (numpy
simulation at initialization, no training). Only $2 / \text{fan\_in}$ keeps the signal at a constant
size.*

Note the layout: the notebook stores weights as `(fan_in, fan_out)` and computes `x @ w`. PyTorch's
`nn.Linear` stores `(out_features, in_features)` and computes `x @ W.T`.

Each layer needs its own key. `init_mlp` splits the incoming key into one key per layer; using the
same key for two layers of equal shape would give them identical weights.

**In the notebook:** "Putting it together: dropout and parameter initialization".

## 8. Monte Carlo error (exercise 3)

The exercise estimates $\pi$ by drawing $N$ points uniformly in the unit square and counting the
fraction that land inside the quarter circle $x^2 + y^2 < 1$. A point lands inside with probability
$p = \pi / 4$, so each indicator is a Bernoulli variable with variance $p(1 - p)$, and the estimate
$\hat{\pi} = 4 \cdot \text{fraction}$ has

$$
\mathbb{E}[\hat{\pi}] = \pi , \qquad
\operatorname{sd}[\hat{\pi}] = 4 \sqrt{\frac{p (1 - p)}{N}} = \sqrt{\frac{\pi (4 - \pi)}{N}} \approx \frac{1.64}{\sqrt{N}} .
$$

For the notebook's $N = 2000$ this is about $0.037$. The solution runs 100 such estimates with 100
split keys under one `vmap`, so their standard deviation should be near $0.037$ and their mean has a
standard error of about $0.037 / \sqrt{100} = 0.0037$. The notebook asserts that the mean is within
$0.05$ of $\pi$, a very loose bound compared with that standard error.

The formula assumes the 100 estimates are independent. That is exactly what splitting provides; with
one shared key all 100 estimates would be the same number and their standard deviation would be 0.

![Standard deviation of the estimate of pi against the number of points on logarithmic axes: a straight line from theory and dots from a numpy simulation lying on it.](figures/monte_carlo_error.png)

*The error of a Monte Carlo estimate falls as $1/\sqrt{N}$: a hundred times more samples buy one more
decimal digit. Dots are a numpy simulation, the line is the formula above.*

**In the notebook:** exercise 3 and its solution, with the histogram of 100 estimates.

## How it maps to PyTorch / Keras

| Concept | JAX (this lab) | PyTorch | Keras 3 / TensorFlow |
|---|---|---|---|
| Batch a per-example function | `jax.vmap(f, in_axes=...)` | `torch.func.vmap(f, in_dims=...)` | `tf.vectorized_map` |
| Per-example gradients | `vmap(grad(loss))` | `torch.func.vmap(torch.func.grad(loss))` with `functional_call` | no direct equivalent |
| Seed | `key = jax.random.key(0)` | `torch.manual_seed(0)` or a `torch.Generator` | `keras.utils.set_random_seed(0)` |
| Draw a sample | `jax.random.normal(key, shape)` | `torch.randn(shape)` | `keras.random.normal(shape, seed=...)` |
| Advance the generator | `key, sub = jax.random.split(key)` | implicit, inside every call | implicit, or a `keras.random.SeedGenerator` |
| Stateless sampling by index | `jax.random.fold_in(key, step)` | no direct equivalent | `tf.random.stateless_normal(shape, seed=[a, b])` |
| Dropout on or off | pass a key, or do not | `model.train()` / `model.eval()` | `training=True` / `False` |
| Memory-bounded map | `jax.lax.map(f, xs)` | a Python loop over chunks | `tf.map_fn` |

## Common misunderstandings

- **"`vmap` is a faster loop."** It is not a loop. It rewrites the function into a batched one; there
  is no per-example iteration at run time.
- **"`vmap` saves memory."** It evaluates the whole batch at once, and `vmap(grad(...))` stores
  $B \times P$ numbers. `jax.lax.map` trades speed for bounded memory.
- **"A wrong `in_axes` always raises an error."** Only if the sizes disagree. If a shared argument's
  leading axis happens to equal the batch size, `vmap` will batch over it without complaint and
  compute something else. Mark shared arguments `None` explicitly.
- **"Keys are a seed I can reuse."** A key is closer to a single ticket. Reuse does not raise an
  error; it returns the same or related numbers.
- **"`_, sub = split(key)` in a loop is fine."** The parent `key` never changes, so `sub` is the same
  on every iteration. Rebind: `key, sub = split(key)`.
- **"Passing one key to a vmapped function gives each example its own noise."** With `in_axes=None`
  on the key, every example receives the same draw.
- **"Explicit keys make results reproducible across library versions."** They make results
  reproducible across `jit`, `vmap` and devices for a given JAX version and generator; the
  documentation does not promise identical streams across releases.
- **"Dropout needs a mode flag."** In this functional style the absence of a key is the evaluation
  mode. Flax NNX adds a convenience layer on top of this in notebook 07.

## References

From the notebook:

- [Automatic vectorization](https://docs.jax.dev/en/latest/automatic-vectorization.html): the official tutorial on `vmap`, including per-example gradients.
- [jax.vmap](https://docs.jax.dev/en/latest/_autosummary/jax.vmap.html): reference for `in_axes` and `out_axes`.
- [Pseudorandom numbers](https://docs.jax.dev/en/latest/random-numbers.html): the official tutorial on keys, `split` and why there is no global state.
- [jax.random module](https://docs.jax.dev/en/latest/jax.random.html): reference for `key`, `split`, `fold_in` and all samplers.
- [JAX PRNG Design (JEP 263)](https://docs.jax.dev/en/latest/jep/263-prng.html): the design note behind the splittable, counter-based generator.
- [JEP 9263: Typed keys and pluggable RNGs](https://docs.jax.dev/en/latest/jep/9263-typed-keys.html): why `jax.random.key` replaced raw `PRNGKey` arrays.
- [Parallel random numbers: as easy as 1, 2, 3](https://www.thesalmons.org/john/random123/papers/random123sc11.pdf): Salmon et al. (2011), the Threefry generator JAX uses by default.
- [Splittable pseudorandom number generators using cryptographic hashing](https://publications.lib.chalmers.se/records/fulltext/183348/local_183348.pdf): Claessen and Palka (2013), the splitting construction JAX follows.

Added for this document:

- [jax.lax.map](https://docs.jax.dev/en/latest/_autosummary/jax.lax.map.html): the sequential, memory-bounded alternative to `vmap`.
- [Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification](https://arxiv.org/abs/1502.01852): He, Zhang, Ren and Sun (2015), the derivation of the $2/\text{fan\_in}$ initialization.
- [Dropout: A Simple Way to Prevent Neural Networks from Overfitting](https://jmlr.org/papers/v15/srivastava14a.html): Srivastava, Hinton, Krizhevsky, Sutskever and Salakhutdinov (2014).
- [Deep Learning with Differential Privacy](https://arxiv.org/abs/1607.00133): Abadi et al. (2016), the DP-SGD algorithm that needs per-example gradient clipping.
