# 03 · `jit` and control flow — Theory

This document is a companion to the notebook `03_jit_and_control_flow.ipynb`. The
notebook demonstrates each behaviour of `jax.jit` with a short experiment; this text
explains the mechanism that produces all of them, gives a cost model for compilation, and
works through the mathematics of the loop examples.

## What this document covers

- What eager execution costs and what a compiler can do about it.
- Tracing: how a Python function becomes a fixed program, and what the cache key is.
- The three consequences of tracing: side effects run once, new shapes recompile, values
  are unknown.
- When compilation pays for itself, and how padding to buckets limits recompilation.
- Value-dependent branches: `jnp.where`, `jax.lax.cond`, `jax.lax.switch`.
- Loops: unrolling, `jax.lax.scan`, `fori_loop`, `while_loop`, and which of them can be
  differentiated in reverse mode.
- The mathematics of the notebook's loop examples: a recurrent cell, power iteration and
  Newton's method.
- Where to put `jit`, and how to read a jaxpr.

## 1. Why compile

Without `jit`, JAX executes eagerly, like NumPy or PyTorch: each operation is sent to the
device when Python reaches it, and it produces a complete result array before the next
one starts. Take the notebook's function

$$
\text{selu}(x) = s \cdot \begin{cases} x & x > 0 \\ \alpha e^{x} - \alpha & x \le 0 \end{cases}
$$

written as `scale * jnp.where(x > 0, x, alpha * jnp.exp(x) - alpha)`. Run eagerly on an
array of $n$ elements, it is six separate operations: the comparison, the exponential,
a multiplication, a subtraction, the selection and the final multiplication. Each one
makes a pass over $n$ elements and allocates a temporary array of $n$ elements, and
between any two of them control returns to Python.

`jax.jit` hands the whole function to the XLA compiler as one program. The compiler can
then do what no single operation can:

- **Fusion.** The six elementwise operations become one loop that reads each $x_i$ once
  and writes the result once.
- **No temporaries.** Intermediate arrays that only exist to feed the next operation are
  never allocated.
- **No Python in the hot path.** The interpreter runs once, to produce the program, and
  not on later calls.

The result has the same inputs and outputs as the original function. What changes is the
cost profile: the first call is slow, because it includes compilation, and later calls
are fast.

### When it pays off

Let $t_e$ be the time of one eager call, $t_j$ the time of one compiled call and $C$ the
one-time cost of tracing and compiling. After $n$ calls with the same input shapes the
totals are

$$
T_{\text{eager}}(n) = n\, t_e, \qquad T_{\text{jit}}(n) = C + n\, t_j
$$

Compilation wins when $T_{\text{jit}}(n) < T_{\text{eager}}(n)$, that is when

$$
n > n^\ast = \frac{C}{t_e - t_j}
$$

![Line plot of cumulative time against number of calls: the eager line starts at zero and rises steeply, the jit line starts at the compilation cost and rises slowly, and they cross at the break-even number of calls](figures/compile_amortization.png)

*Illustrative costs, not measurements: with $C = 200$ ms, $t_e = 4$ ms and $t_j = 0.5$ ms
the break-even point is $200 / 3.5 \approx 57$ calls.*

A training step runs thousands of times, so $n \gg n^\ast$ and the compilation cost is
negligible. A function called once is slower with `jit` than without. This is also why
the notebook's `timed` helper makes one warm-up call before starting the clock: it
measures $t_e$ and $t_j$, not $C$.

**In the notebook:** "Why compile", the `selu` timing and its bar chart.

## 2. How it works: tracing

`jax.jit(f)` does not analyse the source code of `f`. It **runs** `f`, once, with special
arguments.

1. Each array argument is replaced by a **tracer**: an object that carries a shape and a
   dtype, such as `float32[3]`, and no values.
2. The Python body of `f` executes normally. Every `jnp` operation applied to a tracer
   returns a new tracer and appends one line to a recording.
3. When `f` returns, the recording is a complete straight-line program, called a
   **jaxpr**, from input shapes to outputs.
4. XLA compiles the jaxpr to machine code for the device.
5. The compiled program is stored in a cache.

On a later call JAX computes a key from the arguments and looks it up. A hit runs the
compiled program directly; the Python body of `f` is not executed at all.

```mermaid
flowchart TD
    CALL["call jitted_f(args)"] --> KEY["build cache key: shapes, dtypes, static values"]
    KEY --> HIT{"key in cache?"}
    HIT -- "yes" --> RUN["run compiled program"]
    HIT -- "no" --> TRACE["run the Python body once with tracers"]
    TRACE --> JAXPR["jaxpr: recorded array operations"]
    JAXPR --> XLA["XLA compiles for the device"]
    XLA --> STORE["store in cache"]
    STORE --> RUN
    RUN --> OUT["result"]
```

### The cache key

The compiled program is specialised to everything that was fixed during tracing. The key
therefore contains:

- the **shape and dtype** of every array argument (and the structure of nested
  containers of arrays),
- the **value** of every argument declared static (`static_argnums`, `static_argnames`),
- the identity of the function object: each `jax.jit(...)` wrapper has its own cache.

Array *values* are not in the key. That is the whole point: one compiled program serves
every input of the same shape.

The notebook's four calls to `traced` follow directly:

| Call | Argument | Key seen before? | What happens |
|---|---|---|---|
| 1 | `float32[3]` | no | trace, compile, run; the `print` fires |
| 2 | `float32[3]` | yes | run only; no `print` |
| 3 | `float32[4]` | no | trace, compile, run; the `print` fires |
| 4 | `int32[3]` | no | trace, compile, run; the `print` fires |

Three things follow from "the Python body runs once per key, with tracers". The next
three sections take them one at a time.

**In the notebook:** "How it works: tracing" and the four calls to `traced`.

## 3. Consequence 1: side effects happen at trace time

The jaxpr contains array operations only. A `print`, a `list.append`, a counter increment
or a file write is executed by Python while the function is being traced, and leaves no
trace in the recording. So it happens once per compilation and never again. In the
notebook, five calls to `impure` append to `call_log` once.

Reading outside state fails in the mirror-image way. When the body evaluates `x * scale`
with a global `scale = 2.0`, the tracer `x` is multiplied by the Python number 2.0, and
the recording contains "multiply by the constant 2.0". Changing the global afterwards
does not change the recording, and since the cache key has not changed, no retrace
happens. The function silently keeps using the old value.

Both failures have the same cure, the purity rule of notebook 01: anything the function
needs comes in as an argument, and anything it produces goes out as a return value. An
argument is either traced (its value can change freely) or static (its value is in the
cache key), so in both cases a change is seen.

For debugging, `jax.debug.print` inserts a real operation into the program that prints at
run time, with actual values, on every call.

**In the notebook:** "Consequence 1: side effects" (`impure`, `uses_global`,
`debuggable`).

## 4. Consequence 2: every new shape is a new compilation

Suppose a program makes $N$ calls and those calls contain $K$ distinct cache keys. Its
total time is approximately

$$
T \approx K \cdot C + N \cdot t_j
$$

With fixed shapes $K = 1$. If the shape changes on every call, $K = N$ and the program
pays the compilation cost every time, which is typically far worse than not using `jit`
at all. The notebook's `total` example shows it on a small scale: lengths 1000, 1000,
1001 and 1002 give $K = 3$ compilations in $N = 4$ calls.

Two everyday sources of changing shapes:

- **The last batch of an epoch.** With $M$ examples and batch size $B$, the final batch
  has $M \bmod B$ examples unless that is zero. That is one extra compilation per
  distinct remainder. Dropping the incomplete batch, or padding it and masking the
  padding in the loss, keeps $K = 1$.
- **Variable-length sequences.** Text and audio come in many lengths. Padding every
  sequence up to the next value in a short list of bucket lengths caps $K$ at the number
  of buckets.

![Left panel: histogram of 400 synthetic sequence lengths with bucket boundaries at 32, 64, 128, 256 and 512. Right panel: number of distinct input shapes seen as sequences are processed, growing past one hundred for exact lengths, stopping at five for bucketed lengths and staying at one for a single fixed length](figures/shape_buckets.png)

*Synthetic lengths, not course data. Feeding each sequence at its exact length keeps
producing new shapes. Padding to five buckets caps the number of compilations at five,
and padding everything to one length gives a single compilation at the price of more
wasted computation on padding.*

The trade-off is between compilations and padding: fewer buckets mean fewer compilations
and more padded positions computed for nothing.

### Static arguments

A Python value that the function needs *concretely*, for example as the bound of a Python
loop or as a shape, cannot be a tracer. Declaring it static puts its value into the cache
key:

```python
@partial(jax.jit, static_argnums=1)
def power(x, exponent): ...
```

Inside the body `exponent` is then an ordinary `int`, so `range(exponent - 1)` works. The
cost is one compilation per distinct value: `power(x, 2)` twice and `power(x, 3)` once
give two traces, as the notebook's output shows. Static arguments must be hashable, since
they are used as part of a dictionary key. The rule of thumb is that configuration
(number of layers, a mode flag) may be static, and anything that changes from step to
step (a learning rate, a step counter) must be a traced array.

A Python scalar passed as a *non-static* argument is traced like an array: its type is in
the key and its value is not. This explains the notebook's first exercise. `f(x, 1)` and
`f(x, 2)` share one trace because both are integers. `f(x, 2.0)` is a float and triggers
a second trace. A new shape for `x` triggers a third.

**In the notebook:** "Consequence 2: recompilation" (`total`, the bar chart, `power`) and
exercise 1.

## 5. Consequence 3: values are unknown, so Python `if` fails

A Python `if` asks its condition for a concrete `True` or `False` by calling `bool()` on
it. For `if x > 0` under `jit`, `x > 0` is a tracer: a boolean of known shape and unknown
value. There is nothing to return, so JAX raises `TracerBoolConversionError`. If it
picked a branch anyway, the recording would contain only that branch, and the compiled
program would be wrong for every input that should take the other one.

What a tracer does know is static information, and branching on that is fine:

- `x.shape`, `x.ndim`, `x.dtype`,
- Python values that are not traced (closed-over configuration, static arguments).

The notebook's `flatten_if_needed` branches on `x.ndim`, which is an ordinary integer
during tracing. The `if` is resolved while tracing and does not appear in the compiled
program at all.

For conditions that depend on array values, the choice has to be part of the program
itself.

### `jnp.where`: compute both, select

`jnp.where(c, a, b)` is an elementwise selection:

$$
\text{out}_i = \begin{cases} a_i & \text{if } c_i \\ b_i & \text{otherwise} \end{cases}
$$

Both `a` and `b` are computed for every element before the selection.

![Plot of the two branches of selu over the whole range of x, the linear branch and the exponential branch as dashed lines, with the selected values drawn as a thick line that follows the exponential branch for negative x and the linear branch for positive x](figures/where_evaluates_both.png)

*`selu` with the notebook's constants. Both dashed branches are evaluated for every $x$;
the thick line is what `jnp.where` keeps.*

This is the right tool when both sides are cheap elementwise expressions, and it is the
only one of the three that makes a different choice per element. Two things to watch: the
cost is the sum of both branches, and the unselected branch is still evaluated and
differentiated, which is the source of the NaN gradient discussed in notebook 02.

### `jax.lax.cond`: run one of two branches

`jax.lax.cond(pred, true_fn, false_fn, *operands)` takes a **scalar** predicate. Both
functions are traced, so both end up in the compiled program, but only one of them is
executed at run time. Use it when the branches are expensive. One constraint follows from
compiling ahead of time: the program has a single output type, so `true_fn` and
`false_fn` must return the same structure, shapes and dtypes. In `step_or_reset` both
return an array with the shape of `state`.

### `jax.lax.switch`: more than two

`jax.lax.switch(index, branches, *operands)` generalises `cond` to a list of functions
selected by an integer index, with the same type constraint.

| | Evaluates | Predicate | Typical use |
|---|---|---|---|
| `jnp.where` | both sides, every element | array, per element | activations, masks, clipping |
| `jax.lax.cond` | one branch at run time | scalar | reset or continue, expensive alternatives |
| `jax.lax.switch` | one of many at run time | scalar integer | selecting among several behaviours |

**In the notebook:** "Consequence 3: values are unknown, so Python `if` fails"
(`relu_broken`, `flatten_if_needed`, `relu`, `step_or_reset`).

## 6. Loops

### What happens to a Python loop

A Python `for` loop over a known number of iterations is legal under `jit`, and tracing
handles it in the only way it can: the loop runs during tracing, and each iteration
appends its operations to the recording. A loop of $T$ iterations with a body of $k$
operations becomes a straight-line program of $kT$ operations. This is **unrolling**.
The result is correct, but the program size, and with it the time and memory needed to
compile, grows linearly with $T$.

The structured loop operators put a single copy of the body in the program, together
with an instruction to repeat it.

![Log-log plot of the number of operations in the traced program against the number of loop iterations: a straight rising line for a Python for loop under jit and a flat line for lax.scan](figures/unrolled_vs_scan.png)

*Counting operations for a recurrent step of 5 operations (two matrix products, two
additions, one `tanh`): the unrolled program has $5T$ operations, the scan has the body
once.*

### `scan`

`jax.lax.scan(step, init, xs)` is defined by this Python loop:

```python
def scan(step, init, xs):
    carry, ys = init, []
    for x in xs:                 # along the leading axis of xs
        carry, y = step(carry, x)
        ys.append(y)
    return carry, jnp.stack(ys)
```

In symbols, with carry $c_t$, inputs $x_t$ and outputs $y_t$ for $t = 1, \dots, T$:

$$
(c_t,\ y_t) = \text{step}(c_{t-1},\ x_t), \qquad \text{scan returns } \bigl(c_T,\ [y_1, \dots, y_T]\bigr)
$$

```mermaid
flowchart LR
    C0["init carry c0"] --> S1["step"]
    X1["x1"] --> S1
    S1 --> Y1["y1"]
    S1 -- "c1" --> S2["step"]
    X2["x2"] --> S2
    S2 --> Y2["y2"]
    S2 -- "c2" --> S3["step"]
    X3["x3"] --> S3
    S3 --> Y3["y3"]
    S3 --> CT["final carry c3"]
    Y1 --> YS["stacked ys"]
    Y2 --> YS
    Y3 --> YS
```

Because the body is compiled once and reused, its types must be the same at every
iteration: the carry must keep the same structure, shapes and dtypes from input to
output, and the number of iterations must be known when the function is traced (the
length of the leading axis of `xs`, or an explicit `length=` when `xs` is `None`).

**Worked example.** The notebook's cumulative sum uses `step(carry, x) = (carry + x, carry + x)`
on `xs = [1, 2, 3, 4, 5]` with `init = 0`:

| $t$ | $x_t$ | carry $c_t$ | output $y_t$ |
|---|---|---|---|
| 1 | 1 | 1 | 1 |
| 2 | 2 | 3 | 3 |
| 3 | 3 | 6 | 6 |
| 4 | 4 | 10 | 10 |
| 5 | 5 | 15 | 15 |

The call returns the final carry `15` and the stacked outputs `[1, 3, 6, 10, 15]`.

**The recurrent cell.** The notebook's `rnn_forward` is the recurrence

$$
h_t = \tanh\bigl(h_{t-1} W_{hh} + x_t W_{xh} + b\bigr), \qquad h_0 = 0
$$

with $h_t \in \mathbb{R}^{16}$, $x_t \in \mathbb{R}^{8}$, $W_{hh} \in \mathbb{R}^{16 \times 16}$,
$W_{xh} \in \mathbb{R}^{8 \times 16}$ and $b \in \mathbb{R}^{16}$. The carry is the hidden
state and the per-step output is the hidden state too, so for a sequence of $T = 500$
steps the scan returns $h_T$ with shape `(16,)` and all hidden states with shape
`(500, 16)`. Every entry lies in $(-1, 1)$ because that is the range of $\tanh$. The same
pattern, a carry that is updated and an output that is recorded, describes an exponential
moving average ($a_t = d\, a_{t-1} + (1 - d)\, x_t$, exercise 3), an ODE solver, a
reinforcement-learning rollout and a whole training loop (exercise 4, where the carry is
the weight vector and the output is the loss).

**Differentiation.** Reverse-mode differentiation of a scan is backpropagation through
time. The backward pass needs the intermediate values of every iteration, so memory
grows linearly with $T$.

### `fori_loop`: a fixed number of iterations, no per-step outputs

`jax.lax.fori_loop(lo, hi, body, init)` computes `for i in range(lo, hi): x = body(i, x)`.
The notebook uses it for **power iteration**, which estimates the largest eigenvalue of a
symmetric matrix $A$:

$$
v_{k+1} = \frac{A v_k}{\lVert A v_k \rVert}, \qquad \hat{\lambda}_k = v_k^\top A\, v_k
$$

To see why it works, write the starting vector in the eigenbasis of $A$,
$v_0 = \sum_i a_i q_i$ with $A q_i = \lambda_i q_i$ and
$|\lambda_1| > |\lambda_2| \ge \dots$. Then

$$
A^k v_0 = \sum_i a_i \lambda_i^k q_i = \lambda_1^k \Bigl( a_1 q_1 + \sum_{i \ge 2} a_i \bigl(\tfrac{\lambda_i}{\lambda_1}\bigr)^k q_i \Bigr)
$$

Every component except the first shrinks by the factor $|\lambda_i / \lambda_1|$ per
step, so $v_k$ turns towards $q_1$. The error of the direction decays like
$|\lambda_2/\lambda_1|^k$ and, for a symmetric matrix, the error of the eigenvalue
estimate $\hat{\lambda}_k$ like $|\lambda_2/\lambda_1|^{2k}$.

For the notebook's matrix, with rows $(2, 1)$ and $(1, 3)$, the characteristic polynomial
is $\lambda^2 - 5\lambda + 5$, so

$$
\lambda_{1,2} = \frac{5 \pm \sqrt{5}}{2} \approx 3.618,\ 1.382, \qquad \frac{\lambda_2}{\lambda_1} \approx 0.382
$$

Each step multiplies the eigenvalue error by about $0.382^2 \approx 0.146$. Fifty steps
are far more than needed, which is harmless: the count is fixed in advance, whatever the
data.

### `while_loop`: a data-dependent number of iterations

`jax.lax.while_loop(cond, body, init)` computes `while cond(x): x = body(x)`. The number
of iterations is decided at run time by the values. The notebook uses it for **Newton's
method** for a square root. To find $\sqrt{a}$, solve $F(g) = g^2 - a = 0$. Newton's
update is

$$
g_{k+1} = g_k - \frac{F(g_k)}{F'(g_k)} = g_k - \frac{g_k^2 - a}{2 g_k} = \frac{1}{2}\Bigl(g_k + \frac{a}{g_k}\Bigr)
$$

which is the `refine` function. Let $e_k = g_k - \sqrt{a}$ be the error. Substituting,

$$
e_{k+1} = \frac{g_k^2 + a}{2 g_k} - \sqrt{a} = \frac{(g_k - \sqrt{a})^2}{2 g_k} = \frac{e_k^2}{2 g_k}
$$

The error is squared at every step (quadratic convergence): the number of correct digits
roughly doubles. For $a = 2$ starting from $g_0 = 2$:

| $k$ | $g_k$ | error $g_k - \sqrt{2}$ |
|---|---|---|
| 0 | 2 | $5.9 \times 10^{-1}$ |
| 1 | 1.5 | $8.6 \times 10^{-2}$ |
| 2 | 1.4166667 | $2.5 \times 10^{-3}$ |
| 3 | 1.4142157 | $2.1 \times 10^{-6}$ |
| 4 | 1.4142136 | $1.6 \times 10^{-12}$ |

After the fourth step $|g^2 - a|$ is below the tolerance $10^{-6}$ and the loop stops. A
larger target starts further from its root and needs more iterations, which is exactly
the situation a `while_loop` exists for.

![Left panel: error of the power iteration eigenvalue estimate against the iteration number on a log scale, a straight line with the predicted slope. Right panel: error of Newton's square root iteration for targets 2, 100 and 10000, each curve bending downward faster and faster and stopping after 4, 7 and 11 iterations](figures/loop_convergence.png)

*Both panels computed in `float64` with NumPy. Left: power iteration on the notebook's
matrix converges linearly, at the predicted rate. Right: Newton's method converges
quadratically, and the number of iterations depends on the target.*

Two properties of `while_loop` deserve attention.

- **No reverse-mode differentiation.** The backward pass needs the intermediate values of
  every iteration, and a compiled program must reserve that storage ahead of time. With a
  trip count that is only known at run time it cannot, so `jax.grad` through a
  `while_loop` is not supported. `scan`, and `fori_loop` with static bounds, have a known
  trip count and are differentiable.
- **Termination is your responsibility.** The stopping test in `newton_sqrt` is an
  absolute tolerance on $|g^2 - a|$ in `float32`. That works for the notebook's target of
  2. For large targets the spacing between adjacent `float32` values of $g^2$ exceeds
  $10^{-6}$, and the test may never be satisfied: a `float32` NumPy simulation of the same
  recurrence with $a = 1000$ settles at $|g^2 - a| \approx 6 \times 10^{-5}$ and would loop
  for ever. A relative tolerance, or a cap on the iteration count carried in the loop
  state, avoids this.

| | Trip count | Per-step outputs | Reverse-mode gradient |
|---|---|---|---|
| Python `for` under `jit` | static, unrolled | by hand | yes, with a program that grows with $T$ |
| `jax.lax.scan` | static | yes, stacked | yes |
| `jax.lax.fori_loop` | static or dynamic | no | yes, when the bounds are static |
| `jax.lax.while_loop` | decided at run time | no | no |

**In the notebook:** "Loops": `cumulative_sum`, `rnn_forward` with the hidden-state plot,
the compile-time comparison of the Python loop and the scan, `power_iteration` and
`newton_sqrt`.

## 7. Where to put `jit`

Fusion and the removal of Python overhead only apply inside one compiled program. Jitting
each layer separately leaves Python between the layers and prevents the compiler from
optimising across them. The rule is to compile the largest unit whose input shapes are
fixed, which in training is the whole step: forward pass, loss, gradient and update.

Transformations compose, so the gradient is computed *inside* the compiled function:

```python
@jax.jit
def train_step(w, x, y, learning_rate=0.1):
    value, grad = jax.value_and_grad(loss)(w, x, y)
    return w - learning_rate * grad, value
```

`jit` traces the function that `value_and_grad` produced, so the forward and backward
passes are optimised together as one program.

The notebook's step is gradient descent on a linear least-squares problem. With
$L(w) = \tfrac{1}{N} \lVert Xw - y \rVert^2$:

$$
\nabla L(w) = \frac{2}{N} X^\top (Xw - y), \qquad w_{t+1} = w_t - \eta\, \nabla L(w_t)
$$

The targets are generated as $y = X w^\star$ with no noise, so $\nabla L(w) = H (w - w^\star)$
with $H = \tfrac{2}{N} X^\top X$, and the error obeys

$$
w_{t+1} - w^\star = (I - \eta H)\,(w_t - w^\star)
$$

It shrinks at every step provided $\eta < 2 / \lambda_{\max}(H)$. The 256 feature rows are
standard normal draws, so $\tfrac{1}{N} X^\top X$ is close to the identity and $H$ is
close to $2I$; with $\eta = 0.1$ each step multiplies the error by roughly $0.8$, and
`w` approaches `true_w`. Exercise 4 goes one level further and puts the whole loop inside
one compiled `scan`.

**In the notebook:** "Where to put `jit`" and exercise 4.

## 8. Looking at what was traced

`jax.make_jaxpr(f)(example_args)` returns the recording itself. A jaxpr has the general
form

```text
{ lambda ; a:f32[3]. let
    b = <primitive> a ...
    c = <primitive> b ...
  in (c,) }
```

It lists the typed inputs (`a:f32[3]` is a `float32` array of shape `(3,)`), then one
line per primitive operation, each defining a new typed variable, then the outputs. Three
things are worth looking for:

- **Constants where you expected variables.** A global or a Python scalar that was baked
  in appears as a literal.
- **Repetition.** An unrolled loop shows the body copied many times; a `scan` shows one
  `scan` entry with the body nested inside.
- **Missing lines.** Python-side effects such as `print` are not there, because they are
  not part of the program.

**In the notebook:** "Looking at what was traced" (the jaxpr of `selu`).

## How it maps to PyTorch / Keras

| Concept | PyTorch | Keras / TensorFlow | JAX |
|---|---|---|---|
| Compile a function | `torch.compile`, `torch.jit.trace` | `tf.function`, `jit_compile=True` | `jax.jit` |
| Specialisation to shapes | guards and recompilation | retracing on a new input signature | retrace and recompile per shape and dtype |
| Side effects in compiled code | run in Python where supported | Python side effects run at trace time only | run at trace time only |
| Run-time print | `print` | `tf.print` | `jax.debug.print` |
| Elementwise selection | `torch.where` | `tf.where` | `jnp.where` |
| Value-dependent branch | Python `if` in eager mode | `tf.cond` | `jax.lax.cond`, `jax.lax.switch` |
| Loop with carried state | Python loop | `tf.while_loop`, `tf.scan` | `jax.lax.while_loop`, `fori_loop`, `scan` |
| Inspect the traced program | graph printouts | concrete function graph | `jax.make_jaxpr` |

If you have used `tf.function`, most of this notebook will feel familiar: tracing,
retracing on new shapes and trace-time side effects are the same ideas. Coming from eager
PyTorch, the main change is that Python control flow on tensor values is not available
inside compiled code.

## Common misunderstandings

- **"`jit` compiles my Python code."** It compiles the array operations recorded during
  one execution of the Python code. Python itself is not in the result.
- **"The first call is slow, so `jit` made things slower."** The first call includes
  tracing and compilation. Measure after a warm-up call.
- **"A different value triggers recompilation."** Only a different shape, dtype or static
  value does. Array values never do.
- **"`static_argnums` makes an argument faster."** It makes it concrete, at the price of
  one compilation per distinct value.
- **"`jnp.where` skips the branch that is not selected."** Both sides are computed, and
  both are differentiated.
- **"`cond` traces only the branch that runs."** Both branches are traced and compiled;
  one is executed.
- **"A `for` loop cannot be jitted."** It can; it is unrolled, and the cost is compile
  time that grows with the number of iterations.
- **"`while_loop` is the general loop, so use it everywhere."** It has no per-step
  outputs and no reverse-mode gradient. Prefer `scan` when the trip count is known.
- **"Jitting every small function is the safe choice."** Fusion happens within one
  compiled program. Put one `jit` around the whole step.

## References

From the notebook:

- [Just-in-time compilation](https://docs.jax.dev/en/latest/jit-compilation.html): the official tutorial on tracing, caching and when `jit` helps.
- [Control flow and logical operators with JIT](https://docs.jax.dev/en/latest/control-flow.html): Python control flow versus `cond`, `switch`, `while_loop`, `fori_loop` and `scan`.
- [jax.jit](https://docs.jax.dev/en/latest/_autosummary/jax.jit.html): reference, including `static_argnums` and `static_argnames`.
- [jax.lax.scan](https://docs.jax.dev/en/latest/_autosummary/jax.lax.scan.html): reference, with the Python loop it is equivalent to.
- [jax.lax.cond](https://docs.jax.dev/en/latest/_autosummary/jax.lax.cond.html): reference for value-dependent branching.
- [Introduction to debugging](https://docs.jax.dev/en/latest/debugging.html): `jax.debug.print` and other tools that work inside compiled code.
- [The jaxpr language](https://docs.jax.dev/en/latest/601/jaxpr.html): how to read the output of `jax.make_jaxpr`.
- [Compiling machine learning programs via high-level tracing](https://mlsys.org/Conferences/doc/2018/146.pdf): Frostig, Johnson and Leary (2018), the tracing-to-XLA design behind `jit`.

Added for this document:

- [jax.lax.while_loop](https://docs.jax.dev/en/latest/_autosummary/jax.lax.while_loop.html): reference, with the Python loop it is equivalent to.
- [jax.lax.fori_loop](https://docs.jax.dev/en/latest/_autosummary/jax.lax.fori_loop.html): reference, including when it is reverse-mode differentiable.
- [jax.make_jaxpr](https://docs.jax.dev/en/latest/_autosummary/jax.make_jaxpr.html): reference for printing the traced program.
