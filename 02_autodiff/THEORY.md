# 02 · Automatic differentiation — Theory

This document is a companion to the notebook `02_autodiff.ipynb`. The notebook shows how
to call `jax.grad` and its relatives; this text explains what they compute, derives the
formulas behind each example, and works the notebook's small cases by hand.

## What this document covers

- What automatic differentiation is, and how it differs from symbolic and numerical
  differentiation.
- Forward mode and reverse mode as two orders of multiplying Jacobians: the
  Jacobian-vector product (JVP) and the vector-Jacobian product (VJP).
- Partial derivatives, `argnums`, and gradients of nested parameter structures, with the
  backpropagation equations of the notebook's small network.
- Why `value_and_grad` and `has_aux` exist.
- Gradient descent as a pure update, and why a small step lowers the loss.
- `stop_gradient` and the semi-gradient of a TD loss, with numbers.
- Jacobians, Hessians, and Hessian-vector products that never build the Hessian.
- The error of finite differences, and why its plot has a minimum.
- Why `jnp.where` can give a NaN gradient.

## 1. `grad` transforms a function into a function

### Three ways to get a derivative

For $f : \mathbb{R} \to \mathbb{R}$ the derivative at $x$ is the limit of secant slopes:

$$
f'(x) = \lim_{h \to 0} \frac{f(x + h) - f(x)}{h}
$$

![Plot of the cubic f of x equals x cubed plus 2x with two central secant lines of slopes 6 and 5.25 and the tangent line at x equals 1 with slope 5](figures/secant_to_tangent.png)

*For $f(x) = x^3 + 2x$ at $x = 1$: the central secant with $h = 1$ has slope 6, with
$h = 0.5$ slope 5.25, and the tangent has slope $f'(1) = 5$.*

There are three ways to compute it.

- **Symbolic differentiation** manipulates the formula: $x^3 + 2x$ becomes $3x^2 + 2$.
  It needs a closed-form expression and the expressions can grow very large.
- **Numerical differentiation** evaluates the secant slope for a small $h$. It is
  approximate and, for $n$ inputs, needs at least $n + 1$ function evaluations
  (section 9).
- **Automatic differentiation** (autodiff) applies the chain rule to the sequence of
  elementary operations the program executes. Every elementary operation (`add`, `mul`,
  `sin`, `tanh`, matrix product...) has a known derivative rule. The result is exact up
  to floating-point rounding, and it works for any program built from those operations,
  including loops and branches.

JAX implements autodiff. `jax.grad(f)` does not return a number: it returns a new Python
function that, when called at $x$, runs the operations of `f` and the chain rule together.

### Forward mode on the notebook's function

The simplest way to see autodiff is to carry a pair (value, derivative) through each
operation. Write the pair as $a + \dot{a}\,\varepsilon$, with the rule
$\varepsilon^2 = 0$. Sums and products then follow the usual derivative rules:

$$
(a + \dot{a}\varepsilon) + (b + \dot{b}\varepsilon) = (a + b) + (\dot{a} + \dot{b})\,\varepsilon,
\qquad
(a + \dot{a}\varepsilon)(b + \dot{b}\varepsilon) = ab + (a\dot{b} + \dot{a}b)\,\varepsilon
$$

Evaluate the notebook's $f(x) = x^3 + 2x$ at $x = 2$, starting from $x = 2 + 1\varepsilon$
(the derivative of $x$ with respect to itself is 1):

| Step | Value | Derivative part |
|---|---|---|
| $x$ | 2 | 1 |
| $x^2 = x \cdot x$ | 4 | $2 \cdot 1 + 1 \cdot 2 = 4$ |
| $x^3 = x^2 \cdot x$ | 8 | $4 \cdot 1 + 4 \cdot 2 = 12$ |
| $2x$ | 4 | 2 |
| $x^3 + 2x$ | 12 | $12 + 2 = 14$ |

So $f(2) = 12$ and $f'(2) = 14$, which agrees with $3x^2 + 2$ at $x = 2$.

### Higher derivatives

Since `df = jax.grad(f)` is an ordinary function, `jax.grad(df)` is its derivative. For
the notebook's function:

$$
f(x) = x^3 + 2x, \quad f'(x) = 3x^2 + 2, \quad f''(x) = 6x, \quad f'''(x) = 6
$$

At $x = 2$ the four values are $12$, $14$, $12$ and $6$, the four numbers the first code
cell prints. There is no `create_graph=True` and no special mode: differentiation is
closed under composition.

### Two requirements

- **Scalar output.** The gradient $\nabla f$ is defined for $f : \mathbb{R}^n \to \mathbb{R}$.
  A function with $m$ outputs has an $m \times n$ Jacobian instead (section 7).
- **Floating-point input.** A derivative describes the effect of an arbitrarily small
  change of the input, and an integer has no small changes. `jax.grad(f)(2)` raises
  `TypeError`; `jax.grad(f)(2.0)` works.

**In the notebook:** "`grad` transforms a function into a function", including the plot of
`f`, `df` and `d2f`.

## 2. Which argument: partial derivatives

For a function of several arguments, `jax.grad(loss, argnums=k)` is the partial derivative
with respect to argument $k$, with the others held fixed. A tuple, `argnums=(0, 1)`,
returns a tuple of gradients computed in one pass.

The notebook's loss is the mean squared error of a linear model. With $X \in \mathbb{R}^{N \times d}$
(one example per row), $w \in \mathbb{R}^d$, a scalar $b$ and targets $y \in \mathbb{R}^N$:

$$
L(w, b) = \frac{1}{N} \sum_{i=1}^{N} r_i^2, \qquad r_i = x_i^\top w + b - y_i
$$

Each residual $r_i$ depends linearly on the parameters, with
$\partial r_i / \partial w = x_i$ and $\partial r_i / \partial b = 1$. The chain rule gives

$$
\frac{\partial L}{\partial w} = \frac{2}{N} \sum_{i} r_i\, x_i = \frac{2}{N} X^\top r,
\qquad
\frac{\partial L}{\partial b} = \frac{2}{N} \sum_{i} r_i
$$

In the notebook $N = 8$, $d = 3$, and the starting point is $w = 0$, $b = 0$, so
$r = -y$: the first gradient is $-\tfrac{2}{N} X^\top y$, a vector of shape `(3,)`, and
the second is $-2\,\bar{y}$, a scalar, where $\bar{y}$ is the mean target.

**In the notebook:** "Which argument?".

## 3. Gradients of nested structures

Real models have many parameter arrays. JAX lets the differentiated argument be any
nesting of dicts, lists and tuples whose leaves are arrays, a **pytree**. Mathematically
nothing changes: the parameters are still one long vector $\theta$, split into named
pieces. The gradient is returned in the same pieces, so `grads["hidden"]["w"]` has the
shape of `params["hidden"]["w"]` and holds $\partial L / \partial W_1$.

The notebook's network has one hidden layer. Using the notebook's row convention (inputs
multiply weights from the left), with $X \in \mathbb{R}^{N \times 3}$,
$W_1 \in \mathbb{R}^{3 \times 4}$, $b_1 \in \mathbb{R}^4$, $w_2 \in \mathbb{R}^4$ and a
scalar $b_2$:

$$
Z = X W_1 + b_1, \qquad H = \tanh(Z), \qquad \hat{y} = H w_2 + b_2, \qquad L = \frac{1}{N} \sum_i (\hat{y}_i - y_i)^2
$$

Reverse-mode autodiff computes the following quantities, from the loss backwards. Write
$\delta = \tfrac{2}{N}(\hat{y} - y) \in \mathbb{R}^N$ for $\partial L / \partial \hat{y}$.

$$
\begin{aligned}
\frac{\partial L}{\partial w_2} &= H^\top \delta, &
\frac{\partial L}{\partial b_2} &= \sum_i \delta_i, \\
\frac{\partial L}{\partial H} &= \delta\, w_2^\top, &
\frac{\partial L}{\partial Z} &= \left(\delta\, w_2^\top\right) \odot \left(1 - H^2\right), \\
\frac{\partial L}{\partial W_1} &= X^\top \frac{\partial L}{\partial Z}, &
\frac{\partial L}{\partial b_1} &= \sum_i \left(\frac{\partial L}{\partial Z}\right)_{i,:}
\end{aligned}
$$

Here $\odot$ is the elementwise product and $1 - H^2$ is the derivative of $\tanh$. The
shapes are $(4,)$, scalar, $(N, 4)$, $(N, 4)$, $(3, 4)$ and $(4,)$. The four parameter
gradients have the shapes the notebook prints: `(3, 4)` and `(4,)` for the hidden layer,
`(4,)` and `()` for the output layer. You never write these equations in JAX; `jax.grad(mse)`
derives them from the code of `predict`. They are shown here because they are exactly
what the transformation computes.

**In the notebook:** "Gradients of nested structures".

## 4. `value_and_grad` and `has_aux`

Reverse mode works in two sweeps: a forward sweep that evaluates the function and keeps
the intermediate values ($Z$, $H$ and $\hat{y}$ above), and a backward sweep that uses
them. The loss value is therefore a by-product of computing the gradient.
`jax.value_and_grad(f)` returns both from the same forward sweep. Calling `f` and
`jax.grad(f)` separately would run the forward computation twice.

`has_aux=True` solves a different problem. `grad` needs a scalar to differentiate, but a
loss function usually computes other useful things: predictions, accuracy, per-term
losses. With `has_aux=True` the function returns a pair `(loss, aux)`; only `loss` is
differentiated and `aux` is passed through untouched. The return value is nested as

```python
(loss, aux), grads = jax.value_and_grad(fn, has_aux=True)(params, x, y)
```

`aux` can be any pytree. It is not differentiated, so it costs nothing in the backward
sweep.

**In the notebook:** "`value_and_grad`: the loss and the gradient together" and
"`has_aux`: returning extra outputs".

## 5. Gradient descent as a pure update

Gradient descent repeats

$$
\theta_{t+1} = \theta_t - \eta\, \nabla L(\theta_t)
$$

where $\eta > 0$ is the learning rate. The reason a small step lowers the loss comes from
the first-order Taylor expansion. Write $g = \nabla L(\theta_t)$:

$$
L(\theta_t - \eta g) = L(\theta_t) - \eta\, g^\top g + O(\eta^2) = L(\theta_t) - \eta\, \lVert g \rVert^2 + O(\eta^2)
$$

The first-order term is negative whenever $g \ne 0$, so for small enough $\eta$ the loss
decreases. When $\eta$ is too large the $O(\eta^2)$ term, which depends on the curvature,
wins and the loss can go up (section 7 makes "too large" precise for a quadratic).

In JAX the update is an expression, not a mutation. `jax.tree.map(fn, params, grads)`
walks the two pytrees together and applies `fn` to each pair of matching leaves, so

```python
new_params = jax.tree.map(lambda p, g: p - learning_rate * g, params, grads)
```

applies the formula above to every parameter array and returns a new pytree. The notebook
runs 200 such steps (`steps = 200`, or 20 with `SMOKE=1`) on 8 data points and asserts
that the final loss is lower than the initial one.

**In the notebook:** "A complete gradient descent loop", with the loss curve and the
predictions-versus-targets scatter.

## 6. Stopping gradients

`jax.lax.stop_gradient(x)` is the identity in the forward computation and has a zero
Jacobian by definition:

$$
\text{sg}(x) = x, \qquad \frac{\partial\, \text{sg}(x)}{\partial x} = 0
$$

The notebook's example is a temporal-difference (TD) loss with a linear value function
$v(s) = s^\top w$, reward $r$ and discount $\gamma = 0.9$:

$$
L(w) = \bigl(v(s) - T\bigr)^2, \qquad T = r + \gamma\, v(s')
$$

The target $T$ depends on $w$ through $v(s')$. Let $\Delta = v(s) - T$.

- **With `stop_gradient` on the target** ($T$ is a constant):
  $\nabla_w L = 2 \Delta\, s$. This is the *semi-gradient* used by TD learning: only the
  prediction $v(s)$ is moved towards the target.
- **Without it** ($T$ is differentiated too): $\nabla_w L = 2 \Delta\, (s - \gamma s')$.

With the notebook's numbers, $w = (0.5, -0.5)$, $s = (1, 2)$, $s' = (2, 1)$ and $r = 1$:

$$
v(s) = 0.5 - 1.0 = -0.5, \qquad v(s') = 1.0 - 0.5 = 0.5, \qquad T = 1 + 0.9 \times 0.5 = 1.45, \qquad \Delta = -1.95
$$

$$
\text{with: } 2 \times (-1.95) \times (1, 2) = (-3.9,\ -7.8)
\qquad
\text{without: } -3.9 \times (1 - 1.8,\ 2 - 0.9) = (3.12,\ -4.29)
$$

The two gradients differ in direction, and the first component even changes sign. The
second version does not only pull $v(s)$ up towards the target; it also pushes the target
down towards $v(s)$ by changing $v(s')$, which is not what bootstrapped value learning
intends. The same construction appears wherever one part of a model produces a target for
another: a teacher network in distillation, a target network in Q-learning.

**In the notebook:** "Stopping gradients" and exercise 4.

## 7. Jacobians and Hessians

### The Jacobian and its two products

For $g : \mathbb{R}^n \to \mathbb{R}^m$ the Jacobian at $x$ is the $m \times n$ matrix of
all partial derivatives, $J_{ij} = \partial g_i / \partial x_j$. The notebook's function is

$$
g(x_0, x_1) = \bigl(x_0 x_1,\ \sin x_0,\ x_1^2,\ x_0 + x_1\bigr), \qquad
J = \begin{pmatrix} x_1 & x_0 \\ \cos x_0 & 0 \\ 0 & 2 x_1 \\ 1 & 1 \end{pmatrix}
$$

At the point $(1, 2)$ this is the matrix with rows $(2, 1)$, $(\cos 1, 0) \approx (0.5403, 0)$,
$(0, 4)$ and $(1, 1)$.

Autodiff never needs the whole matrix to do its work. It provides two products:

- The **Jacobian-vector product** (JVP), $J v$ with $v \in \mathbb{R}^n$: how the outputs
  change when the input moves in direction $v$. This is forward mode, the
  (value, derivative) pairs of section 1.
- The **vector-Jacobian product** (VJP), $u^\top J$ with $u \in \mathbb{R}^m$: how a
  weighted sum of outputs $u^\top g(x)$ depends on each input. This is reverse mode, or
  backpropagation.

Choosing $v = e_j$ (a basis vector) makes $J v$ the $j$-th column; choosing $u = e_i$
makes $u^\top J$ the $i$-th row.

![Two copies of the four by two Jacobian of g at the point (1, 2): on the left the first column is highlighted as the result of one JVP, on the right the first row is highlighted as the result of one VJP](figures/jacobian_jvp_vjp.png)

*One JVP gives one column of the Jacobian; one VJP gives one row. These are the two
products the notebook prints: $(2,\ 0.5403,\ 0,\ 1)$ and $(2,\ 1)$.*

### Why two modes

A program is a composition of steps, $g = g_L \circ \dots \circ g_1$, and the chain rule
says its Jacobian is a product of step Jacobians:

$$
J = J_L\, J_{L-1} \cdots J_1
$$

A JVP evaluates $J_L(\cdots(J_2(J_1 v)))$, starting at the input and moving forward
together with the computation, so nothing needs to be stored. A VJP evaluates
$((u^\top J_L) J_{L-1}) \cdots J_1$, starting at the output: the function must first be
run forward and its intermediate values kept, and then the product is carried backwards.

```mermaid
flowchart LR
    subgraph FWD["Forward mode: jvp, one pass"]
        direction LR
        A["x and tangent v"] --> B["step 1: value and J1 v"] --> C["step 2: value and J2 J1 v"] --> D["g(x) and J v"]
    end
    subgraph REV["Reverse mode: vjp, forward pass then backward pass"]
        direction LR
        E["x"] --> F["forward pass: store intermediates"] --> G["g(x)"]
        H["cotangent u"] --> I["backward pass: u J_L, then ... J_1"] --> K["u J"]
        F -. "stored values" .-> I
    end
```

Both products cost a small constant multiple of one evaluation of $g$. The difference is
what one pass buys:

| To build the full $m \times n$ Jacobian | Passes needed | Efficient when |
|---|---|---|
| `jax.jacfwd`: one JVP per input direction | $n$ | few inputs ($n \ll m$) |
| `jax.jacrev`: one VJP per output | $m$ | few outputs ($m \ll n$) |

A neural-network loss has $m = 1$ and $n$ in the millions, so one reverse pass gives the
whole gradient. That is the reason backpropagation dominates deep learning, and
`jax.grad` is reverse mode with $u = 1$. The price of reverse mode is memory: the stored
intermediates grow with the length of the computation.

### The Hessian

The Hessian of $f : \mathbb{R}^n \to \mathbb{R}$ is the matrix of second derivatives,
$H_{ij} = \partial^2 f / \partial x_i \partial x_j$. It is the Jacobian of the gradient.
The gradient function $\nabla f : \mathbb{R}^n \to \mathbb{R}^n$ has as many outputs as
inputs, and it is itself the result of a reverse pass, so the efficient recipe is
forward-over-reverse: `jax.jacfwd(jax.jacrev(f))`, which is how `jax.hessian` is defined.

The notebook's example:

$$
\text{bowl}(x) = x_0^2 + x_1^2 + x_0 x_1, \qquad
\nabla \text{bowl}(x) = \begin{pmatrix} 2x_0 + x_1 \\ 2x_1 + x_0 \end{pmatrix}, \qquad
H = \begin{pmatrix} 2 & 1 \\ 1 & 2 \end{pmatrix}
$$

The Hessian of a quadratic is constant. Its eigenvalues are the curvatures of the
function along its eigenvectors: here $3$ along $(1, 1)/\sqrt{2}$ and $1$ along
$(1, -1)/\sqrt{2}$. Both are positive, so the function is a bowl with a single minimum at
the origin.

![Contour plot of the bowl function with elliptical level sets, arrows of the negative gradient pointing inward, the two Hessian eigenvectors drawn through the origin, and a gradient descent path from the point (1, 2) to the minimum](figures/bowl_gradient_descent.png)

*Level sets of `bowl`, the descent direction $-\nabla f$, the Hessian eigenvectors and a
gradient descent path with step 0.1 starting at $(1, 2)$. The path closes the steep
direction (curvature 3) quickly and the flat direction (curvature 1) slowly.*

For a quadratic with Hessian $H$, one gradient descent step multiplies the error along an
eigenvector with eigenvalue $\lambda$ by $(1 - \eta \lambda)$. The iteration converges
when $|1 - \eta\lambda| < 1$ for every eigenvalue, that is when
$\eta < 2 / \lambda_{\max}$. For `bowl` that means $\eta < 2/3$. With $\eta = 0.1$ the
two factors are $0.7$ and $0.9$, which is why the path in the figure bends: the steep
component dies out first.

**In the notebook:** "Jacobians and Hessians".

## 8. The building blocks: `jvp`, `vjp` and Hessian-vector products

`jax.jvp(g, (x,), (v,))` returns the pair $(g(x),\ J v)$ in one forward pass.
`jax.vjp(g, x)` runs the forward pass and returns $g(x)$ together with a function, the
*pullback*, that maps any $u$ to $u^\top J$. Everything in section 7 is built from them:
`grad` is a VJP with $u = 1$, `jacfwd` maps a JVP over the basis vectors of the input
space, `jacrev` maps a VJP over the basis vectors of the output space.

### Hessian-vector products

For a model with $n = 10^6$ parameters the Hessian has $10^{12}$ entries and cannot be
stored. Many algorithms only need its product with a vector. Consider the gradient
evaluated along a line through $x$ in direction $v$. By the definition of the Jacobian of
$\nabla f$:

$$
\frac{d}{d\varepsilon}\, \nabla f(x + \varepsilon v)\, \Big|_{\varepsilon = 0} = H(x)\, v
$$

The left side is a directional derivative of the function $\nabla f$, which is exactly
what a JVP computes. Hence the notebook's one-line implementation:

```python
def hvp(function, x, v):
    return jax.jvp(jax.grad(function), (x,), (v,))[1]
```

The cost is one forward-mode pass over a gradient computation, a small constant multiple
of one gradient, and the memory is that of a gradient, not of an $n \times n$ matrix.

Check with the notebook's numbers, $v = (1, -1)$:

$$
H v = \begin{pmatrix} 2 & 1 \\ 1 & 2 \end{pmatrix} \begin{pmatrix} 1 \\ -1 \end{pmatrix} = \begin{pmatrix} 1 \\ -1 \end{pmatrix}
$$

So $v$ is the eigenvector with eigenvalue 1, the flat direction of the bowl. Repeating
HVPs is how the largest Hessian eigenvalue (the sharpness of a loss) is estimated in
practice, by power iteration.

**In the notebook:** "The building blocks: `jvp` and `vjp`" and "Hessian-vector products
without the Hessian".

## 9. Checking a gradient numerically

A finite difference replaces the limit in the definition of the derivative by a small
finite step. Its error has two sources that pull in opposite directions.

**Truncation error.** Expand $f$ around $x$:

$$
f(x \pm h) = f(x) \pm h f'(x) + \frac{h^2}{2} f''(x) \pm \frac{h^3}{6} f'''(x) + O(h^4)
$$

Subtracting the two expansions cancels the even terms:

$$
\frac{f(x + h) - f(x - h)}{2h} = f'(x) + \frac{h^2}{6} f'''(x) + O(h^4)
$$

The central difference is therefore wrong by about $\tfrac{h^2}{6} |f'''(x)|$. For the
notebook's cubic, $f''' = 6$ and there are no higher terms, so the truncation error is
exactly $h^2$.

**Rounding error.** Each evaluation of $f$ is stored with a relative error of up to the
unit roundoff $u$ ($2^{-24} \approx 6 \times 10^{-8}$ in `float32`,
$2^{-53} \approx 1.1 \times 10^{-16}$ in `float64`). The numerator subtracts two nearly
equal numbers, so its absolute error is about $2u|f(x)|$, and dividing by $2h$ gives an
error of about $u |f(x)| / h$. This term grows as $h$ shrinks.

**The best step.** The total error is approximately

$$
E(h) \approx \frac{h^2}{6}\, |f'''(x)| + \frac{u\, |f(x)|}{h}
$$

Setting $dE/dh = 0$ gives

$$
h^\ast = \left( \frac{3\, u\, |f(x)|}{|f'''(x)|} \right)^{1/3}
$$

At $x = 2$, $|f| = 12$ and $|f'''| = 6$. In `float32`,
$h^\ast \approx (3.6 \times 10^{-7})^{1/3} \approx 7 \times 10^{-3}$ and the model predicts
an error of the order of $10^{-4}$. In `float64`, $h^\ast \approx 9 \times 10^{-6}$ with an
error of the order of $10^{-10}$.

![Log-log plot of the central-difference error against the step size for float32 and float64, each curve following the h squared truncation line for large steps and a noisy u f over h rounding line for small steps, with a minimum in between](figures/finite_difference_error.png)

*Central-difference error for $f'(2)$, computed with NumPy in both precisions. For large
$h$ both curves follow the truncation line $h^2$. For small $h$ they follow the rounding
model $u|f|/h$ and become noisy. The minimum is near $h^\ast$, and the best achievable
error in `float32` is about six orders of magnitude worse than in `float64`.*

The notebook draws the `float32` curve with JAX and prints where its minimum falls.
Three conclusions:

- Finite differences are a **check**, not a way to compute gradients. The best error is
  limited (roughly $u^{2/3}$ relative), and a gradient with $n$ components needs $2n$
  function evaluations, against one reverse pass for autodiff.
- Checks should use a moderate step and a loose tolerance in `float32`, or enable 64-bit
  mode.
- `jax.test_util.check_grads(f, args, order=2)` automates the comparison between
  autodiff and numerical differences, up to the requested derivative order, and raises if
  they disagree.

**In the notebook:** "Checking a gradient numerically", with the finite-difference error
plot.

## 10. NaN gradients from `where`

`jnp.where(c, a, b)` evaluates both `a` and `b` and then selects. Its derivative rule
selects too: for a cotangent $\bar{g}$ arriving at the output, reverse mode sends
$\bar{a} = \text{where}(c, \bar{g}, 0)$ to the first branch and
$\bar{b} = \text{where}(c, 0, \bar{g})$ to the second. Each branch then multiplies what
it receives by its own local derivative.

Take the notebook's `unsafe(x) = where(x > 0, sqrt(x), 0.0)` at $x = 0$. The condition is
false, so the `sqrt` branch receives $\bar{a} = 0$. Its local derivative is

$$
\frac{d\sqrt{x}}{dx} = \frac{1}{2\sqrt{x}} \to \infty \quad \text{as } x \to 0^{+}
$$

and the backward pass computes $0 \times \infty$, which is NaN under IEEE 754 arithmetic.
For $x < 0$ the situation is the same with $\sqrt{x}$ itself being NaN. The zero that
should have masked the branch arrives too late: the multiplication has already produced
NaN.

![Two panels: on the left the value of the function, zero for negative x and the square root for positive x; on the right the derivative of each branch, where the square root branch grows without bound as x approaches zero from the right](figures/where_nan_gradient.png)

*The forward value is well defined everywhere. The derivative of the unselected branch is
not: at $x = 0$ it is infinite, and zero times infinity is NaN.*

The fix is to make the *input* of the dangerous operation safe, so that its local
derivative is finite wherever it is evaluated:

```python
positive = jnp.where(x > 0, x, 1.0)                 # sqrt only ever sees values > 0
safe = jnp.where(x > 0, jnp.sqrt(positive), 0.0)    # then select as before
```

At $x = 0$ the inner branch now evaluates $\sqrt{1}$ with local derivative $0.5$, and
$0 \times 0.5 = 0$. The same pattern applies to `log`, division and `arccos` near the
edge of their domains.

**In the notebook:** "Common pitfalls" and its `unsafe` / `safe` cell.

## How it maps to PyTorch / Keras

| Task | PyTorch | Keras / TensorFlow | JAX |
|---|---|---|---|
| Gradient of a loss | `loss.backward()`, read `p.grad` | `tape.gradient(loss, vars)` | `jax.grad(f)(params, ...)` |
| Reset gradients | `optimizer.zero_grad()` | not needed | not needed: nothing accumulates |
| Mark what is differentiated | `requires_grad=True` | `tape.watch`, trainable variables | `argnums` |
| Loss and gradient together | same backward call | same tape | `jax.value_and_grad` |
| Extra outputs | any Python value | any Python value | `has_aux=True` |
| Block a gradient | `x.detach()` | `tf.stop_gradient(x)` | `jax.lax.stop_gradient(x)` |
| Second derivative | `create_graph=True` | nested tapes | `jax.grad(jax.grad(f))` |
| Jacobian | `torch.autograd.functional.jacobian` | `tape.jacobian` | `jax.jacfwd`, `jax.jacrev` |
| Hessian | `torch.autograd.functional.hessian` | nested tapes | `jax.hessian` |
| JVP / VJP | `torch.func.jvp`, `torch.func.vjp` | `tf.autodiff.ForwardAccumulator`, tape | `jax.jvp`, `jax.vjp` |
| Numerical check | `torch.autograd.gradcheck` | `tf.test.compute_gradient` | `jax.test_util.check_grads` |
| Update every parameter | `for p in model.parameters()` | `optimizer.apply_gradients` | `jax.tree.map` |

## Common misunderstandings

- **"Autodiff is numerical differentiation."** It applies exact derivative rules to each
  operation. No step size is involved, and the only error is ordinary rounding.
- **"Autodiff is symbolic differentiation."** No formula is built or simplified; it
  differentiates the operations that actually ran, which is why loops and branches work.
- **"`jax.grad(f)` computes a gradient."** It returns a function. The gradient is computed
  when that function is called.
- **"Gradients accumulate, so I must zero them."** There is no `.grad` buffer. Every call
  returns a fresh result.
- **"`jacfwd` and `jacrev` give different answers."** They give the same matrix (up to
  rounding) at different cost: $n$ passes against $m$ passes.
- **"A Hessian-vector product needs the Hessian."** It is one JVP of the gradient
  function.
- **"`stop_gradient` changes the value."** The forward value is identical; only the
  derivative is replaced by zero.
- **"`where` protects the branch I did not take."** Both branches are differentiated;
  make the input safe before the risky operation.
- **"A smaller finite-difference step is always more accurate."** Below $h^\ast$ rounding
  error dominates and the estimate gets worse.

## References

From the notebook:

- [Automatic differentiation](https://docs.jax.dev/en/latest/automatic-differentiation.html): the official tutorial on `grad`, `value_and_grad`, `has_aux` and nested parameters.
- [The Autodiff Cookbook](https://docs.jax.dev/en/latest/notebooks/autodiff_cookbook.html): Jacobians, Hessians, `jvp`, `vjp` and Hessian-vector products in depth.
- [jax.grad](https://docs.jax.dev/en/latest/_autosummary/jax.grad.html): reference for `argnums` and `has_aux`.
- [jax.value_and_grad](https://docs.jax.dev/en/latest/_autosummary/jax.value_and_grad.html): reference for the loss-and-gradient call used in training steps.
- [jax.lax.stop_gradient](https://docs.jax.dev/en/latest/_autosummary/jax.lax.stop_gradient.html): reference, with examples.
- [FAQ: gradients contain NaN where using `where`](https://docs.jax.dev/en/latest/faq.html#gradients-contain-nan-where-using-where): why the "safe branch" pitfall happens and how to fix it.
- [Automatic differentiation in machine learning: a survey](https://arxiv.org/abs/1502.05767): Baydin et al., forward and reverse mode explained from first principles.
- [HIPS/autograd](https://github.com/HIPS/autograd): the NumPy autodiff library that JAX's `grad` grew out of.

Added for this document:

- [jax.jvp](https://docs.jax.dev/en/latest/_autosummary/jax.jvp.html): reference for the forward-mode Jacobian-vector product.
- [jax.vjp](https://docs.jax.dev/en/latest/_autosummary/jax.vjp.html): reference for the reverse-mode vector-Jacobian product.
- [jax.hessian](https://docs.jax.dev/en/latest/_autosummary/jax.hessian.html): reference for the forward-over-reverse Hessian.
