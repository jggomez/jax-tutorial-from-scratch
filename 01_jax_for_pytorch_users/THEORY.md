# 01 · JAX for PyTorch and Keras users — Theory

This document is a companion to the notebook `01_jax_for_pytorch_users.ipynb`. The
notebook shows what JAX arrays do; this text explains why they are designed that way and
works through the arithmetic the notebook has no room for.

## What this document covers

- What a function transformation is, and why it forces functions to be pure.
- How `float32` and `float64` store numbers, and how large the difference between them is.
- Why arrays are immutable, what `.at[...]` computes, and what it costs.
- Why an out-of-bounds index cannot raise, and what happens instead.
- How data moves between host memory and a device, and why execution is asynchronous.
- The state-in, state-out pattern that replaces mutable modules and optimizers.
- A hand computation of the loss and gradient printed in the last code cell.

## 1. The model: NumPy plus function transformations

A JAX program is built from two ingredients. The first is `jax.numpy`, an array library
with the NumPy interface. The second is a small set of **function transformations**:
higher-order functions that take a Python function and return a new one.

Write $f : \mathbb{R}^n \to \mathbb{R}$ for a function of an array. Then:

- `jax.grad(f)` is the function $x \mapsto \nabla f(x)$, with $\nabla f(x) \in \mathbb{R}^n$.
- `jax.jit(f)` is a function with the same inputs and outputs as $f$, compiled.
- `jax.vmap(f)` is the function that maps a stack of inputs $(x_1, \dots, x_B)$ to the
  stack of outputs $(f(x_1), \dots, f(x_B))$.

Each transformation returns an ordinary function, so they can be nested in any order:
`jax.jit(jax.vmap(jax.grad(f)))` is a compiled function that returns one gradient per
example.

To build these new functions JAX has to know exactly what `f` computes. It finds out by
**tracing**: it calls `f` once with placeholder arguments and records the array operations
that run (notebook 03 covers this in detail). The recording contains array operations and
nothing else. Anything `f` does besides computing its return value from its arguments,
such as updating a global, appending to a list or reading a random number generator, is
invisible to the recording. That is the reason for the rule the notebook states: the
transformations only work reliably on **pure functions**.

A function is pure when it satisfies two conditions:

1. **Determinism in the arguments.** Equal inputs give equal outputs. The function reads
   nothing but its arguments.
2. **No side effects.** The function changes nothing that outlives the call.

In mathematical terms a pure function is just a function: $y = f(x)$. Three design
decisions of JAX follow from asking for purity:

| Consequence | Reason |
|---|---|
| Arrays are immutable | An in-place write is a side effect on an object the caller still holds. |
| Parameters are arguments and return values | A module that stores and mutates its weights has hidden state. |
| Random functions take a key | A global generator is hidden state that changes on every call. |

```mermaid
flowchart LR
    F["Python function f(x)"] --> T["trace: record array operations"]
    T --> G["jax.grad: gradient function"]
    T --> J["jax.jit: compiled function"]
    T --> V["jax.vmap: batched function"]
    G --> C["compose freely: jit(vmap(grad(f)))"]
    J --> C
    V --> C
```

**In the notebook:** "The one-paragraph model" (the table of transformations and the
three consequences).

## 2. `jax.numpy`, `jax.Array` and floating-point precision

### One array type

`jnp.arange(6.0)` returns a `jax.Array`. The class printed by `type(x)` is an internal
implementation, and it is the same class whether the data is on a CPU, a GPU or a TPU.
PyTorch has the same idea (one `torch.Tensor` with a `.device`), so the only practical
point is to write `jax.Array` in type hints and `isinstance` checks.

### What `float32` means

JAX creates 32-bit floats by default; NumPy creates 64-bit floats. Both follow the IEEE
754 standard. A binary floating-point number is stored as a sign $s$, an exponent $e$ and
a significand of $p$ bits:

$$
x = (-1)^s \times 1.b_1 b_2 \dots b_{p-1} \times 2^{e}
$$

where each $b_i$ is a bit. The two formats differ in how many bits they give each part:

| Format | Total bits | Exponent bits | Significand bits $p$ | Machine epsilon $2^{1-p}$ | Decimal digits |
|---|---|---|---|---|---|
| `float32` | 32 | 8 | 24 | $2^{-23} \approx 1.19 \times 10^{-7}$ | about 7.2 |
| `float64` | 64 | 11 | 53 | $2^{-52} \approx 2.22 \times 10^{-16}$ | about 15.9 |

The number of decimal digits is $p \log_{10} 2$: for `float32`, $24 \times 0.30103 = 7.22$.

Because the significand has a fixed number of bits, the representable numbers are not
evenly spaced. For $2^k \le x < 2^{k+1}$ the gap between one representable number and the
next is

$$
\text{gap}(x) = 2^{k - (p - 1)}
$$

For `float32` that is $2^{k-23}$. Three values to keep in mind:

- Near $x = 1$ ($k = 0$) the gap is $2^{-23} \approx 1.19 \times 10^{-7}$. This is the
  machine epsilon.
- Near $x = 10$ ($k = 3$) the gap is $2^{-20} \approx 9.5 \times 10^{-7}$.
- At $x = 2^{24} = 16{,}777{,}216$ the gap becomes 2. In `float32`,
  $16{,}777{,}216 + 1$ rounds back to $16{,}777{,}216$: integers above $2^{24}$ can no
  longer all be stored.

![Log-log plot of the gap between adjacent representable numbers against magnitude, a staircase for float32 about nine orders of magnitude above the staircase for float64, with the float32 gap reaching 1 at two to the power 24](figures/float_spacing.png)

*The gap to the next representable number grows in proportion to the magnitude. The
`float32` staircase sits a factor of $2^{29}$ above the `float64` one, and it crosses a
gap of 1 at $2^{24}$.*

A stored number is the nearest representable one, so the rounding error of a single value
is at most half a gap. Relative to the value, that is at most $2^{-p}$:
$6 \times 10^{-8}$ for `float32`. For example, $0.1$ has no finite binary expansion; the
nearest `float32` is $0.100000001490116\ldots$, a relative error of
$1.5 \times 10^{-8}$.

### Why the `sin` difference in the notebook is below $10^{-6}$

The notebook evaluates `sin` on 400 points of $[0, 10]$ in `float64` with NumPy and in
`float32` with JAX, and plots the absolute difference. Two rounding steps explain its
size. Call $\tilde{x}$ the `float32` value nearest to $x$.

1. **Input rounding.** $|\tilde{x} - x|$ is at most half a gap. On $[8, 10]$ the gap is
   $2^{-20}$, so $|\tilde{x} - x| \le 2^{-21} \approx 4.8 \times 10^{-7}$. A first-order
   expansion gives $\sin \tilde{x} - \sin x \approx \cos(x)\,(\tilde{x} - x)$, which is at
   most $4.8 \times 10^{-7}$ in size because $|\cos x| \le 1$.
2. **Output rounding.** The result lies in $[-1, 1]$, where half a gap is at most
   $2^{-25} \approx 3 \times 10^{-8}$, plus a comparable error from the `sin` routine.

The sum stays below $10^{-6}$, which is the scale of the notebook's vertical axis. The
bound also explains the shape: errors are smaller for small $x$, where the grid of
`float32` numbers is finer.

### When single precision is not enough

A single operation is accurate to about seven significant digits. Long chains of
operations are different, because every step adds a new rounding error.

![Log-log plot of the absolute error of a running sum of 0.1 against the number of additions, with the float32 curve many orders of magnitude above the float64 curve and both growing with the number of additions](figures/accumulated_rounding.png)

*Adding 0.1 repeatedly with a sequential running sum (computed with NumPy in both
precisions). The error of the `float32` sum grows with the number of additions and is
many orders of magnitude larger than the `float64` error. The dips are places where
the signed error changes sign.*

For neural networks this rarely matters: stochastic gradient noise is far larger than
rounding noise, and accelerators run `float32` (or lower precision) much faster. It does
matter for numerical checks, ill-conditioned linear algebra and long simulations. The
switch is global and must be set before any array is created:

```python
jax.config.update("jax_enable_x64", True)
```

Without it, a request for `float64` produces a `float32` array and a warning, as the
notebook's third `print` shows.

**In the notebook:** "`jax.numpy` is NumPy, mostly", including the dtype cell and the
NumPy-versus-JAX `sin` plot.

## 3. Immutable arrays and functional updates

`a[0] = 1.0` raises `TypeError` on a `jax.Array`. The reason is the purity rule from
section 1, and it helps to see what would go wrong without it.

Suppose a transformation has recorded `y = f(x)` as a list of operations. If one of them
overwrote part of `x` in place, then the meaning of every later use of `x` would depend
on the order of execution, and the recorded program would no longer be a description of a
mathematical function. Reverse-mode differentiation is the clearest case: the backward
pass needs the values that the forward pass computed, so overwriting one of them destroys
information the gradient needs. PyTorch detects this at run time (the "modified by an
inplace operation" error). JAX removes the possibility.

The replacement is an expression that builds a new array. For an index $i$ and a value
$v$, `x.at[i].set(v)` returns the array $x'$ with

$$
x'_j = \begin{cases} v & \text{if } j = i \\ x_j & \text{otherwise} \end{cases}
$$

and `x` itself is unchanged. The other methods follow the same pattern: `add` gives
$x'_i = x_i + v$, `mul` gives $x'_i = x_i \cdot v$, `max` gives $x'_i = \max(x_i, v)$.
The notebook's chain, written out:

| Statement | Result |
|---|---|
| `a = jnp.zeros(5)` | `[0, 0, 0, 0, 0]` |
| `b = a.at[0].set(1.0)` | `[1, 0, 0, 0, 0]` |
| `c = b.at[1:3].add(5.0)` | `[1, 5, 5, 0, 0]` |
| `d = c.at[-1].mul(3.0).at[-1].set(7.0)` | `[1, 5, 5, 0, 7]` (first $0 \times 3 = 0$, then set to 7) |

![Four rows of five cells showing the arrays a, b, c and d, with the cells written by each update highlighted and all earlier arrays unchanged](figures/functional_updates.png)

*Each update produces a new array. After the four statements `a`, `b`, `c` and `d` all
exist and all hold different values.*

**Cost.** Outside `jit`, each `.at[...]` call allocates and fills a new array, so a Python
loop of $n$ single-element updates on an array of length $n$ does $O(n^2)$ work. Inside a
compiled function the compiler sees the whole program. When the old array is not used
again, it can reuse the buffer and perform the write in place. So the functional form is
the specification and the in-place write is an optimisation that the compiler applies
when it is safe. The practical rule: prefer one vectorised update (`x.at[indices].set(values)`)
to a loop of scalar updates.

**Duplicate indices.** With repeated indices, `x.at[idx].add(v)` accumulates every
contribution, which is what a scatter-add should do and differs from NumPy's
`x[idx] += v`, where repeated indices are applied once.

### Out-of-bounds indexing

NumPy raises `IndexError` for `v[10]` on a 5-element array. A compiled program running on
an accelerator cannot stop in the middle of a kernel to raise a Python exception, and
checking every index on the host would defeat the purpose of the accelerator. JAX
therefore defines what happens instead of failing. For an array of length $n$ and an
index $i \ge n$:

- a **read** returns the element at the clamped index, $x_{\min(i,\, n-1)}$;
- a **write** through `.at[i].set(v)` is dropped and the array is returned unchanged.

So `v[10]` on `v = [0, 1, 2, 3, 4]` returns `4`, and `v.at[10].set(99)` returns
`[0, 1, 2, 3, 4]`. The `.at[...]` methods accept a `mode` argument to choose another
behaviour; for example `v.at[i].get(mode="fill", fill_value=-1)` returns $-1$ for an
out-of-range index.

![Plot of the value returned for requested indices 0 to 9 of a five-element array: default indexing stays at the last value 4 past the end, while fill mode returns minus 1](figures/out_of_bounds_modes.png)

*Reads past the end of `[0, 1, 2, 3, 4]`. The default clamps to the last element; fill
mode returns a chosen value. Neither raises.*

Both defaults are silent. An off-by-one error in a label array or a vocabulary index
produces wrong numbers with no error message, so indices should be validated on the host
before they enter JAX code.

**In the notebook:** "Arrays are immutable" and "Out-of-bounds indexing does not raise",
including the clamping plot.

## 4. Moving data: NumPy, lists and devices

A NumPy array lives in host memory. A `jax.Array` lives in the memory of a device, which
may be the same host CPU or an accelerator.

- `jnp.asarray(numpy_array)` places the data on the default device.
- `np.asarray(jax_array)` brings the data back to host memory. On an accelerator this is
  a transfer, and it also forces the computation to finish (section 5).
- JAX functions accept NumPy arrays directly and convert them on entry.

Python lists are rejected: `jnp.sum([1, 2, 3])` raises `TypeError`. A list has no dtype
and no shape until every element has been inspected. When a function is traced, each
element of a list would become a separate object to track, so a list of a million numbers
would cost a million conversions. JAX turns that silent slowdown into an error. The fix is
one explicit conversion, `jnp.array([1, 2, 3])`.

**Devices.** PyTorch creates tensors on the CPU unless told otherwise, so code is full of
`.to(device)`. JAX creates arrays on the default device, which is the accelerator when
one is available. An ordinary single-device program therefore contains no device code at
all. `x.device` reports where an array is, and `jax.device_put` exists for explicit
placement.

The cost to remember is the host-device boundary. Every conversion to NumPy, every
`float(x)` and every `print(x)` of a device array copies data to the host and waits for
it. Inside a training loop these belong outside the hot path: log every $k$ steps, not
every step.

**In the notebook:** "Moving data between NumPy and JAX" and "Devices".

## 5. Asynchronous dispatch and how to time code

When Python calls `m @ m`, JAX hands the operation to the backend and returns a
`jax.Array` immediately. That array is a *future*: a handle to a result that may still be
being computed. Python can go on to enqueue more work. The program only waits when it
needs the actual numbers, for instance to print them or convert them to NumPy.

This is good for throughput, because Python and the device work in parallel, and it is a
trap for measurement. Let $t_d$ be the time to dispatch the operation and $t_c$ the time
the device needs to compute it. A timer wrapped around the bare call measures roughly
$t_d$. A timer wrapped around the call plus `.block_until_ready()` measures the time
until the result exists, which is at least $t_c$.

![Two schematic timelines with a Python row and a device row: in the first the clock stops when the call returns while the device is still computing, in the second the clock stops after block_until_ready when the device has finished](figures/async_dispatch_timeline.png)

*Schematic, not measured. Without `block_until_ready()` the clock stops when the call
returns. With it, the clock stops when the result is ready.*

The notebook measures both for one matrix product of size $3000 \times 3000$ and plots the
two times; how far apart they are depends on the device. A dense $n \times n$ matrix
product costs on the order of $n^3$ multiply-adds, $2.7 \times 10^{10}$ for $n = 3000$, so
$t_c$ is not small.

Correct benchmarking in JAX needs three habits:

1. Call `.block_until_ready()` (or `jax.block_until_ready(tree)` for a nested result)
   before stopping the clock.
2. Run the function once before timing, so that compilation is not included (notebook 03).
3. Repeat the measurement and average.

PyTorch users know the first habit as `torch.cuda.synchronize()`.

**In the notebook:** "Execution is asynchronous", the two timings and the bar chart.

## 6. Pure functions and explicit state

The notebook's impure example multiplies by a global counter and increments it. Called
three times with the same `x`, it returns three different results, so it is not a
function of `x`. The pure version makes the counter an input and an output:

$$
(\text{output}, \text{state}') = \text{step}(\text{input}, \text{state})
$$

Running the notebook's two calls by hand: start with `value = [1, 1, 1]` and `state = 0`.
The first call sets the counter to 1 and returns `[1, 1, 1] * 1`. The second call sets the
counter to 2 and returns `[1, 1, 1] * 2 = [2, 2, 2]`, with state 2. Nothing outside the
function changed, and calling it again with the same arguments would give the same
answer.

A training step has exactly this shape. With parameters $\theta_t$, optimizer state $s_t$
and a batch $B_t$:

$$
(\theta_{t+1},\, s_{t+1},\, \ell_t) = \text{train\_step}(\theta_t,\, s_t,\, B_t)
$$

For plain gradient descent there is no optimizer state and the update is
$\theta_{t+1} = \theta_t - \eta\, \nabla_\theta L(\theta_t; B_t)$, where $\eta$ is the
learning rate and $L$ the loss.

```mermaid
flowchart LR
    P0["params (step t)"] --> S["train_step: pure function"]
    O0["optimizer state (step t)"] --> S
    B["batch"] --> S
    K["random key"] --> S
    S --> P1["params (step t+1)"]
    S --> O1["optimizer state (step t+1)"]
    S --> L["loss, metrics"]
    P1 -. "next iteration" .-> P0
    O1 -. "next iteration" .-> O0
```

Explicit state has practical benefits beyond satisfying the transformations. A checkpoint
is the tuple of values that flows around this loop. A step can be replayed exactly from
saved inputs. Two models can be trained side by side by calling the same function on two
sets of parameters.

**In the notebook:** "Pure functions" and its PyTorch-versus-JAX table.

## 7. A first taste of the transformations, by hand

The last code cell defines

$$
L(w) = \frac{1}{N} \sum_{i=1}^{N} \bigl(\tanh(x_i^\top w) - y_i\bigr)^2
$$

with $N = 4$ examples, each $x_i = (1, 1, 1)$, every $y_i = 0$ and
$w = (0.5, -0.3, 0.1)$. All three printed results can be checked on paper.

**Loss.** Every example has the same pre-activation $z = x_i^\top w = 0.5 - 0.3 + 0.1 = 0.3$
and the same prediction $p = \tanh(0.3) \approx 0.29131$. So
$L = p^2 \approx 0.08486$.

**Gradient.** Apply the chain rule to one term, using $\tanh'(z) = 1 - \tanh^2(z)$:

$$
\frac{\partial}{\partial w} \bigl(\tanh(x_i^\top w) - y_i\bigr)^2
= 2\,(p_i - y_i)\,(1 - p_i^2)\, x_i
$$

Averaging over the four identical examples leaves the same expression:

$$
\nabla L(w) = 2\, p\, (1 - p^2)\, (1, 1, 1) \approx 2 \times 0.29131 \times 0.91514 \times (1, 1, 1) \approx (0.5332,\ 0.5332,\ 0.5332)
$$

This is what `jax.jit(jax.grad(loss))(w, xs, ys)` computes. `jax.grad` differentiates with
respect to the first argument, `w`, and treats `xs` and `ys` as constants.

**Per-example gradients.** `jax.vmap(grad_fn, in_axes=(None, 0, 0))` maps the gradient
function over axis 0 of `xs` and `ys` and does not map over `w` (`None`). Each call sees
one example, a vector $x_i$ of shape `(3,)` and a scalar $y_i$, and returns a gradient of
shape `(3,)`. Stacking four of them gives shape `(4, 3)`, which is what the cell prints.
The mean of those four rows is the gradient above, because the gradient of a mean is the
mean of the gradients. In PyTorch, per-example gradients need `torch.func` or a loop; here
they are one line because `grad_fn` is an ordinary function.

**In the notebook:** "A first taste of the transformations".

## How it maps to PyTorch / Keras

| Topic | PyTorch | Keras | JAX |
|---|---|---|---|
| Array type | `torch.Tensor` | backend tensor | `jax.Array` |
| Default float | `float32` | `float32` | `float32` (NumPy: `float64`) |
| In-place write | `x[i] = v` | `variable.assign(...)` | `x = x.at[i].set(v)` |
| Bad index | raises on CPU | backend dependent | read clamps, write is dropped |
| Device placement | `.to(device)` | automatic | automatic; `jax.device_put` if needed |
| Wait for the device | `torch.cuda.synchronize()` | backend dependent | `.block_until_ready()` |
| Gradient | `loss.backward()`, read `p.grad` | `tf.GradientTape` or `model.fit` | `jax.grad(f)(params, ...)` returns it |
| Parameter update | `optimizer.step()` mutates | `optimizer.apply_gradients` mutates variables | `params = update(params, grads)` |
| Compilation | `torch.compile` | `jit_compile=True` | `jax.jit` |
| Batching a function | `torch.vmap` | none built in | `jax.vmap` |

## Common misunderstandings

- **"`x.at[0].set(1.0)` changed `x`."** It returned a new array. Without `x = ...` the
  result is discarded.
- **"Immutable arrays must be slow."** Outside `jit` each update does copy. Inside `jit`
  the compiler can update in place when the old value is dead. Either way, one vectorised
  update beats a loop.
- **"No exception means the index was valid."** Out-of-range reads return the last
  element and out-of-range writes do nothing.
- **"JAX is less accurate than NumPy."** The arithmetic follows the same standard. The
  default precision is lower: about 7 significant digits instead of about 16.
- **"`float64` is always available."** Without the x64 flag, a `float64` request yields
  `float32`.
- **"The call returned, so the work is done."** The array is a handle to a result that may
  still be in progress.
- **"Pure means no state."** State exists; it is passed in and returned instead of being
  hidden.
- **"A global read is harmless."** It works when the function runs eagerly and is frozen
  to its trace-time value once the function is compiled (notebook 03).

## References

From the notebook:

- [Quickstart: How to think in JAX](https://docs.jax.dev/en/latest/notebooks/thinking_in_jax.html): the official short tour of arrays, `jit`, `grad` and `vmap`.
- [Key concepts](https://docs.jax.dev/en/latest/key-concepts.html): `jax.Array`, transformations, tracing and pytrees in a few pages.
- [JAX - The Sharp Bits](https://docs.jax.dev/en/latest/notebooks/Common_Gotchas_in_JAX.html): pure functions, immutable arrays, out-of-bounds indexing, non-array inputs, default dtypes.
- [jax.numpy.ndarray.at](https://docs.jax.dev/en/latest/_autosummary/jax.numpy.ndarray.at.html): reference for the `.at[...]` functional updates.
- [Asynchronous dispatch](https://docs.jax.dev/en/latest/async_dispatch.html): why a call returns before the work is done.
- [Benchmarking JAX code](https://docs.jax.dev/en/latest/benchmarking.html): how to time JAX correctly.
- [Compiling machine learning programs via high-level tracing](https://mlsys.org/Conferences/doc/2018/146.pdf): Frostig, Johnson and Leary (2018), the paper that introduced JAX.
- [jax-ml/jax on GitHub](https://github.com/jax-ml/jax): source code, releases and issue tracker.

Added for this document:

- [What Every Computer Scientist Should Know About Floating-Point Arithmetic](https://docs.oracle.com/cd/E19957-01/806-3568/ncg_goldberg.html): David Goldberg (1991), the standard introduction to IEEE 754 rounding and error analysis.
