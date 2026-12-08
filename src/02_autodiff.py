# %% [markdown]
# # 02 · Automatic differentiation
#
# **Goal.** Use `jax.grad` and its relatives fluently: gradients of functions
# with several arguments and nested parameters, auxiliary outputs, Jacobians,
# Hessians, and stopping gradients.
#
# **Prerequisites.** Notebook 01.
#
# **Runtime.** CPU.

# %%
import os

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

SMOKE = os.environ.get("SMOKE") == "1"
print("jax", jax.__version__)

# %% [markdown]
# ## `grad` transforms a function into a function
#
# In PyTorch, differentiation is something you do to a **value**: you compute
# `loss`, call `loss.backward()`, and gradients appear in `param.grad`.
#
# In JAX, differentiation is something you do to a **function**: `jax.grad(f)`
# returns a new function that computes the gradient of `f`. Nothing is
# recorded on the arrays and there is no `.grad` attribute, no
# `zero_grad()`, and no `requires_grad`.

# %%
def f(x):
    return x**3 + 2.0 * x


df = jax.grad(f)        # 3x^2 + 2
d2f = jax.grad(df)      # 6x
d3f = jax.grad(d2f)     # 6

print(f(2.0), df(2.0), d2f(2.0), d3f(2.0))

# %% [markdown]
# Because the result is an ordinary function, you can differentiate it again.
# Higher-order derivatives need no special mode.
#
# The three functions plotted over an interval show that they fit together.
# `df` is `3x^2 + 2`, so it never drops below 2 and `f` always increases.
# `d2f` is the line `6x`: it crosses zero at `x = 0`, where `df` has its
# minimum and `f` stops curving down and starts curving up.

# %%
curve_x = jnp.linspace(-2.0, 2.0, 200)

plt.figure(figsize=(6, 3.5))
plt.plot(curve_x, f(curve_x), label="f(x) = x^3 + 2x")
plt.plot(curve_x, jax.vmap(df)(curve_x), label="df = jax.grad(f)")       # vmap: evaluate at
plt.plot(curve_x, jax.vmap(d2f)(curve_x), label="d2f = jax.grad(df)")    # many points (notebook 04)
plt.axhline(0.0, color="gray", linewidth=0.8)
plt.xlabel("x")
plt.ylabel("value")
plt.title("A function and its first two derivatives")
plt.legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# `grad` requires a **scalar** output and a **floating point** input.

# %%
try:
    jax.grad(f)(2)  # integer input
except TypeError as error:
    print("TypeError:", str(error).splitlines()[0])

# %% [markdown]
# ## Which argument?
#
# By default `grad` differentiates with respect to the first argument. Use
# `argnums` to choose another, or several.

# %%
def loss(w, b, x, y):
    return jnp.mean((x @ w + b - y) ** 2)


key = jax.random.key(0)
x = jax.random.normal(key, (8, 3))
y = x @ jnp.array([1.0, -2.0, 0.5]) + 0.3
w, b = jnp.zeros(3), 0.0

print("dw      ", jax.grad(loss)(w, b, x, y))
print("db      ", jax.grad(loss, argnums=1)(w, b, x, y))
dw, db = jax.grad(loss, argnums=(0, 1))(w, b, x, y)
print("dw, db  ", dw, db)

# %% [markdown]
# ## Gradients of nested structures
#
# Listing every parameter as a separate argument does not scale. Put the
# parameters in a dict (or any nesting of dicts, lists and tuples) and
# differentiate with respect to that. The gradient comes back with **the same
# structure**.

# %%
def predict(params, x):
    hidden = jnp.tanh(x @ params["hidden"]["w"] + params["hidden"]["b"])
    return hidden @ params["out"]["w"] + params["out"]["b"]


def mse(params, x, y):
    return jnp.mean((predict(params, x) - y) ** 2)


k1, k2 = jax.random.split(jax.random.key(1))
params = {
    "hidden": {"w": jax.random.normal(k1, (3, 4)) * 0.5, "b": jnp.zeros(4)},
    "out": {"w": jax.random.normal(k2, (4,)) * 0.5, "b": 0.0},
}

grads = jax.grad(mse)(params, x, y)
print({name: {k: jnp.shape(v) for k, v in layer.items()} for name, layer in grads.items()})

# %% [markdown]
# Such a nested container is called a **pytree**, and it is how every JAX
# library represents model parameters. Notebook 05 covers pytrees properly.

# %% [markdown]
# ## `value_and_grad`: the loss and the gradient together
#
# You nearly always want the loss value too. Calling `mse` and `grad(mse)`
# separately would run the forward pass twice.

# %%
loss_value, grads = jax.value_and_grad(mse)(params, x, y)
print(loss_value)

# %% [markdown]
# ## `has_aux`: returning extra outputs
#
# A loss function often computes things you want to log, such as predictions
# or accuracy. `grad` needs a scalar, so return a pair `(loss, aux)` and pass
# `has_aux=True`. Only the first element is differentiated.

# %%
def mse_with_aux(params, x, y):
    prediction = predict(params, x)
    loss_value = jnp.mean((prediction - y) ** 2)
    return loss_value, {"prediction": prediction, "max_error": jnp.max(jnp.abs(prediction - y))}


(loss_value, aux), grads = jax.value_and_grad(mse_with_aux, has_aux=True)(params, x, y)
print(loss_value, aux["max_error"])

# %% [markdown]
# This is the signature you will use in every training step for the rest of
# the course.

# %% [markdown]
# ## A complete gradient descent loop
#
# With `grad` and a nested parameter structure you can already train a model.
# The update is a pure function: old parameters in, new parameters out.

# %%
def sgd_step(params, x, y, learning_rate=0.1):
    loss_value, grads = jax.value_and_grad(mse)(params, x, y)
    new_params = jax.tree.map(lambda p, g: p - learning_rate * g, params, grads)
    return new_params, loss_value


steps = 20 if SMOKE else 200
trained = params
loss_history = []
for step in range(steps):
    trained, loss_value = sgd_step(trained, x, y)
    loss_history.append(float(loss_value))
    if step % (steps // 5) == 0:
        print(f"step {step:3d}  loss {loss_value:.5f}")

assert loss_value < mse(params, x, y)

# %% [markdown]
# The left panel is the loss at every step, on a log scale. The right panel
# compares predictions with targets for the 8 training points, before and
# after training: a perfect model puts every point on the dashed diagonal.
# The trained points are, on average, closer to it than the initial ones,
# which is what a lower mean squared error means.

# %%
figure, (left, right) = plt.subplots(1, 2, figsize=(10, 3.5))

left.semilogy(loss_history)
left.set_xlabel("gradient descent step")
left.set_ylabel("MSE loss")
left.set_title("Training loss")

right.scatter(y, predict(params, x), label="before training")
right.scatter(y, predict(trained, x), label="after training")
low, high = float(y.min()) - 0.5, float(y.max()) + 0.5
right.plot([low, high], [low, high], color="gray", linestyle="--", label="prediction = target")
right.set_xlabel("target y")
right.set_ylabel("prediction")
right.set_title("Predictions versus targets")
right.legend()

plt.tight_layout()
plt.show()

# %% [markdown]
# `jax.tree.map` applies a function to every leaf of one or more pytrees with
# matching structure. It replaces the `for p in model.parameters()` loop.

# %% [markdown]
# ## Stopping gradients
#
# `jax.lax.stop_gradient(x)` returns `x` unchanged in the forward pass and
# treats it as a constant in the backward pass. It is the equivalent of
# `tensor.detach()`.
#
# A typical use is a target that depends on the parameters but should not be
# differentiated through, as in TD learning or a teacher network.

# %%
def td_loss(w, state, next_state, reward):
    value = state @ w
    target = reward + 0.9 * (next_state @ w)
    return (value - jax.lax.stop_gradient(target)) ** 2


def naive_td_loss(w, state, next_state, reward):
    value = state @ w
    target = reward + 0.9 * (next_state @ w)
    return (value - target) ** 2


w = jnp.array([0.5, -0.5])
state, next_state = jnp.array([1.0, 2.0]), jnp.array([2.0, 1.0])
print("with stop_gradient   ", jax.grad(td_loss)(w, state, next_state, 1.0))
print("without stop_gradient", jax.grad(naive_td_loss)(w, state, next_state, 1.0))

# %% [markdown]
# ## Jacobians and Hessians
#
# `grad` handles scalar outputs. For vector outputs use `jacfwd` or `jacrev`.
# They return the same matrix and differ only in cost:
#
# - `jacrev` (reverse mode) is efficient when there are **few outputs**, which
#   is why a scalar loss uses it.
# - `jacfwd` (forward mode) is efficient when there are **few inputs**.

# %%
def g(x):
    return jnp.array([x[0] * x[1], jnp.sin(x[0]), x[1] ** 2, x[0] + x[1]])


point = jnp.array([1.0, 2.0])
jac_forward = jax.jacfwd(g)(point)
jac_reverse = jax.jacrev(g)(point)
print(jac_forward)
np.testing.assert_allclose(jac_forward, jac_reverse, rtol=1e-6)

# %% [markdown]
# A Hessian is the Jacobian of the gradient. Forward-over-reverse is the
# efficient combination, and `jax.hessian` is exactly that.

# %%
def bowl(x):
    return jnp.sum(x**2) + x[0] * x[1]


manual_hessian = jax.jacfwd(jax.jacrev(bowl))(point)
print(manual_hessian)
np.testing.assert_allclose(manual_hessian, jax.hessian(bowl)(point))

# %% [markdown]
# ## The building blocks: `jvp` and `vjp`
#
# Everything above is built from two primitives. You rarely call them
# directly, but they are worth recognising because a full Jacobian or Hessian
# is often too large to build.
#
# - `jax.jvp(f, (x,), (v,))` returns `f(x)` and the **Jacobian-vector
#   product** `J @ v`: one forward pass, one direction.
# - `jax.vjp(f, x)` returns `f(x)` and a function computing the
#   **vector-Jacobian product** `u @ J`: this is backpropagation.

# %%
tangent = jnp.array([1.0, 0.0])
value, directional = jax.jvp(g, (point,), (tangent,))
print("J @ v", directional)                 # first column of the Jacobian

value, pullback = jax.vjp(g, point)
(row,) = pullback(jnp.array([1.0, 0.0, 0.0, 0.0]))
print("u @ J", row)                         # first row of the Jacobian

# %% [markdown]
# ### Hessian-vector products without the Hessian
#
# For a model with a million parameters the Hessian has 10^12 entries. A
# Hessian-vector product costs about as much as two gradient evaluations and
# never builds the matrix. Second-order optimizers and sharpness analysis rely
# on this.

# %%
def hvp(function, x, v):
    return jax.jvp(jax.grad(function), (x,), (v,))[1]


direction = jnp.array([1.0, -1.0])
np.testing.assert_allclose(hvp(bowl, point, direction), manual_hessian @ direction, rtol=1e-6)
print(hvp(bowl, point, direction))

# %% [markdown]
# ## Checking a gradient numerically
#
# When a gradient looks wrong, compare it against finite differences. JAX
# ships a helper that does this for you.

# %%
from jax.test_util import check_grads

check_grads(bowl, (point,), order=2)   # raises if analytic and numeric disagree
print("gradients verified to second order")

# %% [markdown]
# Finite differences are a check, not a replacement for `grad`. The plot
# below estimates `df(2.0)` with the central difference
# `(f(x + h) - f(x - h)) / (2h)` for many step sizes `h` and shows the error
# against the exact value from `jax.grad`. With a large `h` the formula itself
# is inaccurate. With a tiny `h` the subtraction loses digits to `float32`
# rounding. The usable step sizes are the dip in between.

# %%
step_sizes = jnp.logspace(-5, 0, 26)
finite_difference = (f(2.0 + step_sizes) - f(2.0 - step_sizes)) / (2.0 * step_sizes)
fd_error = jnp.abs(finite_difference - df(2.0))
print(f"smallest error {fd_error.min():.1e} at h = {step_sizes[jnp.argmin(fd_error)]:.1e}")
print(f"error at smallest h {fd_error[0]:.1e}, at largest h {fd_error[-1]:.1e}")

plt.figure(figsize=(6, 3.5))
plt.loglog(step_sizes, fd_error, "o-")
plt.xlabel("step size h")
plt.ylabel("|finite difference - jax.grad|")
plt.title("Finite-difference error for df(2.0) in float32")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Common pitfalls
#
# - **Non-scalar output.** `grad` needs a scalar; reduce with `mean`/`sum`, or
#   use `jacrev`/`jacfwd`.
# - **Integer inputs.** Differentiate with respect to floats only.
# - **Forgetting `has_aux=True`.** Returning a tuple without it raises an
#   error about a non-scalar output.
# - **NaN gradients from "safe" branches.** `jnp.where(x > 0, jnp.sqrt(x), 0.0)`
#   still differentiates `sqrt` at negative `x` and produces NaN. Make the
#   input safe first: `jnp.sqrt(jnp.where(x > 0, x, 1.0))`.
# - **Looking for `.grad`.** It does not exist; gradients are return values.

# %%
def unsafe(x):
    return jnp.where(x > 0, jnp.sqrt(x), 0.0)


def safe(x):
    positive = jnp.where(x > 0, x, 1.0)
    return jnp.where(x > 0, jnp.sqrt(positive), 0.0)


print("unsafe grad at 0:", jax.grad(unsafe)(0.0))
print("safe grad at 0:  ", jax.grad(safe)(0.0))

# %% [markdown]
# ## Exercises
#
# 1. Implement logistic regression: write `bce_loss(params, x, y)` for
#    `params = {"w": ..., "b": ...}` and train it with `sgd_step`-style updates
#    on a small synthetic dataset. Return accuracy through `has_aux`.
# 2. For `f(x) = sum(tanh(x))` on a vector of length 5, compute the Hessian
#    with `jax.hessian` and confirm it is diagonal. Why is it?
# 3. Write `grad_norm(params, x, y)` returning the global L2 norm of the
#    gradient of `mse`. Use `jax.tree.leaves`.
# 4. Take `naive_td_loss` above and explain, using the two printed gradients,
#    what goes wrong when the target is not detached.

# %% [markdown]
# ### Solutions

# %%
def bce_loss(params, x, y):
    logits = x @ params["w"] + params["b"]
    loss_value = jnp.mean(jnp.logaddexp(0.0, logits) - y * logits)
    accuracy = jnp.mean((logits > 0) == (y > 0.5))
    return loss_value, accuracy


kx, _ = jax.random.split(jax.random.key(2))
features = jax.random.normal(kx, (200, 2))
targets = (features[:, 0] + features[:, 1] > 0).astype(jnp.float32)
logistic = {"w": jnp.zeros(2), "b": 0.0}

for _ in range(20 if SMOKE else 200):
    (loss_value, accuracy), grads = jax.value_and_grad(bce_loss, has_aux=True)(
        logistic, features, targets
    )
    logistic = jax.tree.map(lambda p, g: p - 0.5 * g, logistic, grads)
print(f"logistic regression accuracy: {accuracy:.3f}")
assert accuracy > 0.9

hessian = jax.hessian(lambda v: jnp.sum(jnp.tanh(v)))(jnp.linspace(-1.0, 1.0, 5))
assert jnp.allclose(hessian, jnp.diag(jnp.diag(hessian)))   # each output term depends on one input


def grad_norm(params, x, y):
    grads = jax.grad(mse)(params, x, y)
    return jnp.sqrt(sum(jnp.sum(leaf**2) for leaf in jax.tree.leaves(grads)))


print("gradient norm:", grad_norm(params, x, y))

# %% [markdown]
# ## References
#
# - [Automatic differentiation](https://docs.jax.dev/en/latest/automatic-differentiation.html): the official tutorial on `grad`, `value_and_grad`, `has_aux` and nested parameters.
# - [The Autodiff Cookbook](https://docs.jax.dev/en/latest/notebooks/autodiff_cookbook.html): Jacobians, Hessians, `jvp`, `vjp` and Hessian-vector products in depth.
# - [jax.grad](https://docs.jax.dev/en/latest/_autosummary/jax.grad.html): reference for `argnums` and `has_aux`.
# - [jax.value_and_grad](https://docs.jax.dev/en/latest/_autosummary/jax.value_and_grad.html): reference for the loss-and-gradient call used in training steps.
# - [jax.lax.stop_gradient](https://docs.jax.dev/en/latest/_autosummary/jax.lax.stop_gradient.html): reference, with examples.
# - [FAQ: gradients contain NaN where using `where`](https://docs.jax.dev/en/latest/faq.html#gradients-contain-nan-where-using-where): why the "safe branch" pitfall happens and how to fix it.
# - [Automatic differentiation in machine learning: a survey](https://arxiv.org/abs/1502.05767): Baydin et al., forward and reverse mode explained from first principles.
# - [HIPS/autograd](https://github.com/HIPS/autograd): the NumPy autodiff library that JAX's `grad` grew out of.

# %% [markdown]
# **Next:** [03 · `jit` and control flow](../03_jit_and_control_flow/03_jit_and_control_flow.ipynb)
