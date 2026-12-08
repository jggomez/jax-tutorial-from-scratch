# 06 · Optax and scaling up — Theory

A companion to [`06_optax_and_scaling.ipynb`](06_optax_and_scaling.ipynb). The notebook assembles an
optimizer from Optax parts, trains with mini-batches and runs the same step on four simulated
devices. This document derives the update rules behind those parts and explains what sharding
computes.

## What this document covers

- The Optax interface: an optimizer as a pair of pure functions, and a chain as function composition.
- Mini-batch gradients: what they estimate, and why the last partial batch is dropped.
- Adam, step by step, including the bias correction and a worked first step.
- Gradient clipping by global norm.
- Weight decay: the L2 penalty, decoupled decay (AdamW), and why they differ under Adam.
- The warmup-cosine schedule, with the notebook's numbers.
- Masks, `multi_transform` (freezing) and `MultiSteps` (gradient accumulation).
- Data parallelism with a mesh and shardings: why the sharded gradient equals the single-device one.
- Compile time versus steady-state time.

## 1. An optimizer is a pair of pure functions

A PyTorch optimizer is an object that holds references to the parameters and mutates them. Optax
separates the three things that object mixes together:

| Piece | What it is |
|---|---|
| `params` | a pytree you own |
| `opt_state` | a pytree returned by `optimizer.init(params)`: moments, counters |
| the rule | `updates, opt_state = optimizer.update(grads, opt_state, params)` |

`updates` is a pytree with the structure of `params`, and `optax.apply_updates` adds it leaf by leaf:
$\theta \leftarrow \theta + u$. The sign is inside the update, so for plain gradient descent
$u = -\eta\, g$.

A **gradient transformation** is any such `(init, update)` pair. `optax.chain(t1, t2, t3)` builds a
new transformation whose state is the tuple of the three states and whose update feeds the output of
each link into the next:

$$
u = T_3\bigl(T_2\bigl(T_1(g)\bigr)\bigr) .
$$

Named optimizers are chains. The notebook rebuilds `adamw` by hand to show it:

```mermaid
flowchart LR
    G["grads from value_and_grad"] --> C["clip_by_global_norm(1.0)"]
    C --> A["scale_by_adam: divide first moment by root of second"]
    A --> W["add_decayed_weights: add lambda * params"]
    W --> L["scale_by_learning_rate: multiply by -schedule(step)"]
    L --> U["updates"]
    U --> P["apply_updates: params + updates"]
    subgraph adamw ["optax.adamw"]
        A
        W
        L
    end
```

Because every link is pure and every state is a pytree, the whole optimizer goes through `jit`,
`scan` and `vmap` like the hand-written `TrainState` of lab 05. The notebook builds its jitted step
with a factory, `make_train_step(optimizer)`, so that the optimizer is an argument captured on
purpose and not a global that the trace happens to read.

**In the notebook:** "Optax in one picture": `make_train_step`, `optimizer.init`, and later the
`handmade_adamw` cell.

## 2. Mini-batches

The quantity we want to minimize is the mean loss over the $N$ training examples,
$L(\theta) = \tfrac{1}{N} \sum_{i} \ell_i(\theta)$. A mini-batch $\mathcal{B}$ of $B$ examples drawn at
random gives the estimate

$$
\hat{g} = \frac{1}{B} \sum_{i \in \mathcal{B}} \nabla \ell_i(\theta) , \qquad
\mathbb{E}[\hat{g}] = \nabla L(\theta) .
$$

It is unbiased, and its variance falls roughly as $1/B$: a batch four times larger halves the noise
of the gradient at four times the cost. The notebook's `batches` generator draws one random
permutation per epoch and cuts it into consecutive slices, so within an epoch every example is used
at most once.

`optax.softmax_cross_entropy_with_integer_labels` returns one loss per example (the formula is
derived in lab 05's theory document). The `.mean()` in `loss_fn` is the $\tfrac{1}{B}\sum$ above; `grad`
needs a scalar.

**Why the partial batch is dropped.** A jitted function is compiled per input shape (lab 03). A
final batch of a different size would compile a second program. The arithmetic at the notebook's
full size: 10240 examples, 80% for training gives 8192, and $8192 / 128 = 64$ batches with nothing
left over. At `SMOKE=1` there are 1638 training examples, 12 full batches, and 102 examples are
skipped in each epoch. With 10 epochs the full-size run takes $10 \times 64 = 640$ optimizer steps, a
number that returns in section 6.

**In the notebook:** "A dataset and a mini-batch loop": `make_dataset`, `batches` and the first
training loop with plain Adam.

## 3. Adam

Write $g_t$ for the gradient at step $t = 1, 2, \dots$ All operations below are elementwise: each
parameter has its own $m$ and $v$.

**Two moving averages.** Adam keeps an exponential moving average of the gradient and of its square:

$$
m_t = \beta_1 m_{t-1} + (1 - \beta_1)\, g_t , \qquad
v_t = \beta_2 v_{t-1} + (1 - \beta_2)\, g_t^2 ,
$$

with $m_0 = v_0 = 0$ and defaults $\beta_1 = 0.9$, $\beta_2 = 0.999$.

**Bias correction.** Unroll the first recursion: $m_t = (1 - \beta_1) \sum_{i=1}^{t} \beta_1^{\,t-i} g_i$.
If the gradients have a common expected value $\mathbb{E}[g]$, then

$$
\mathbb{E}[m_t] = \mathbb{E}[g]\,(1 - \beta_1) \sum_{i=1}^{t} \beta_1^{\,t-i} = \mathbb{E}[g]\,\bigl(1 - \beta_1^{\,t}\bigr) .
$$

The average starts at zero and is therefore too small by the factor $1 - \beta_1^{\,t}$. Dividing
removes the bias:

$$
\hat{m}_t = \frac{m_t}{1 - \beta_1^{\,t}} , \qquad \hat{v}_t = \frac{v_t}{1 - \beta_2^{\,t}} .
$$

The same argument applies to $v$. The correction for $v$ lasts much longer because $\beta_2$ is
closer to 1: at $t = 100$ the factor $1/(1 - 0.999^{100})$ is still about 10.5, while the factor for
$m$ is 1 to four decimals.

**The update.**

$$
u_t = -\eta\, \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon} .
$$

`optax.scale_by_adam` computes the fraction; `scale_by_learning_rate` multiplies by $-\eta$.

**Worked first step.** At $t = 1$: $m_1 = 0.1\, g_1$ and $v_1 = 0.001\, g_1^2$. After correction,
$\hat{m}_1 = g_1$ and $\hat{v}_1 = g_1^2$, so

$$
u_1 = -\eta\, \frac{g_1}{|g_1| + \epsilon} \approx -\eta\, \operatorname{sign}(g_1) .
$$

Every parameter moves by the learning rate on the first step, whatever the size of its gradient: a
gradient of 123 and a gradient of 0.001 both produce a step of $10^{-3}$ when $\eta = 10^{-3}$.

**What this buys.** The ratio $\hat{m} / \sqrt{\hat{v}}$ has no units: multiplying the loss by 1000
leaves the update unchanged. Its magnitude is at most about 1 and measures how consistent the
gradient is. A parameter whose gradient always has the same sign moves about $\eta$ per step; one
whose gradient is pure noise around zero has $|\hat{m}| \ll \sqrt{\hat{v}}$ and barely moves. This
per-parameter normalization is why Adam needs little tuning across layers with very different
gradient scales, and also why the learning rate in Adam is directly a step size in parameter units.

![Left: the bias-correction factors for beta one and beta two against the step on logarithmic axes; the first reaches one within about fifty steps, the second takes a few thousand. Right: a noisy sequence with mean one, the raw moving average rising slowly from zero, and the corrected average near one from the first step.](figures/adam_bias_correction.png)

*Left: the factor $1/(1 - \beta^t)$ for the two default decay rates. Right: the raw and the corrected
first moment on a synthetic gradient sequence with mean 1.*

![Left: contour lines of an elongated quadratic with the path of gradient descent zig-zagging across the valley and the path of Adam heading diagonally towards the minimum and circling it. Right: distance to the minimum per coordinate against the step for both methods.](figures/sgd_vs_adam.png)

*Plain gradient descent and Adam on a toy quadratic with curvatures 1 and 50. Gradient descent's
single learning rate is limited by the steep direction, so the flat one converges slowly. Adam
advances at a similar rate in both coordinates, then overshoots and oscillates around the minimum
because its step size does not shrink with the gradient; that residual motion is what a decaying
learning rate removes. Two-parameter illustration, not a result from the notebook.*

**In the notebook:** the first run with `optax.adam(learning_rate=1e-3)`; `scale_by_adam` in the
`handmade_adamw` cell.

## 4. Clipping by global norm

`optax.clip_by_global_norm(c)` treats the whole gradient pytree as one vector with norm
$\lVert g \rVert = \sqrt{\sum_k \sum_i g_{k,i}^2}$ and rescales it when it is too long:

$$
g \leftarrow g \cdot \min\!\left(1,\ \frac{c}{\lVert g \rVert}\right) .
$$

The direction is preserved; only an occasional very large gradient is shortened. Lab 05's exercise 1
implements this by hand, and its theory document has a figure.

The position in the chain matters. Clipping is placed **before** `scale_by_adam`, so Adam's moments
are computed from clipped gradients. Placed after Adam it would act on a vector that is already
normalized per parameter, and the threshold would mean something else entirely. The learning-rate
scaling is last, so that the schedule sets the final step size.

**In the notebook:** "Composing optimizers with `chain`".

## 5. Weight decay: L2 penalty versus decoupled decay

**L2 penalty.** Adding $\tfrac{\lambda}{2} \lVert \theta \rVert^2$ to the loss adds $\lambda \theta$ to
the gradient. With plain SGD the update becomes

$$
\theta \leftarrow \theta - \eta\,(g + \lambda \theta) = (1 - \eta \lambda)\,\theta - \eta\, g ,
$$

so each step multiplies the weights by $1 - \eta\lambda$: they "decay".

**The problem under Adam.** If $\lambda\theta$ is added to the gradient before Adam, it passes
through the division by $\sqrt{\hat{v}}$. Consider the steady situation in which a weight sees a
constant total gradient $g + \lambda \theta$. Then $\hat{m} / \sqrt{\hat{v}} = \operatorname{sign}(g + \lambda\theta)$
and the part of the step that is due to the penalty is

$$
\eta\, \frac{\lambda\, |\theta|}{|g + \lambda \theta|} .
$$

The shrinkage depends on the size of the loss gradient. Weights with large gradients are hardly
regularized, and weights with tiny gradients are regularized at nearly the full step $\eta$.

**Decoupled decay (AdamW).** Loshchilov and Hutter proposed applying the decay outside the adaptive
scaling. In Optax's chain `add_decayed_weights` comes after `scale_by_adam`:

$$
u_t = -\eta_t \left( \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon} + \lambda\, \theta_t \right) ,
$$

so every decayed weight shrinks by the factor $1 - \eta_t \lambda$ per step regardless of its
gradient. Two details follow from the formula:

- the decay is multiplied by the scheduled learning rate $\eta_t$, so it warms up and decays with it;
- the transformation needs the current parameters, which is why `update` takes `params` as its third
  argument. Pass it always.

With the notebook's values, at the peak learning rate the per-step factor is
$1 - 3 \times 10^{-3} \times 10^{-4} = 1 - 3 \times 10^{-7}$. Over 640 steps that is a very small
effect, which is why the exercise's comment says `adamw` "can" end up very close to `adam` and
prints the gap instead of assuming it. Note that the defaults differ between libraries:
`optax.adamw` uses `weight_decay=1e-4` and `torch.optim.AdamW` uses `1e-2`.

![Shrinkage of a weight per step against the size of its loss gradient on logarithmic axes: a flat line for decoupled decay and a curve for the L2 penalty that is a hundred times higher at small gradients and falls below the flat line at large gradients.](figures/weight_decay_coupled_vs_decoupled.png)

*Per-step shrinkage of a weight $w = 1$ in the steady-state analysis above. Decoupled decay is the
same for every weight; an L2 term fed through Adam depends on the gradient scale by orders of
magnitude.*

**In the notebook:** `optax.adamw(learning_rate=schedule, weight_decay=1e-4)` and the
`handmade_adamw` chain.

## 6. The learning-rate schedule

A schedule is a function from the step count to a number. Optax accepts one wherever it accepts a
learning rate, and the transformation keeps the step count in its own state; there is no scheduler
object to advance.

`warmup_cosine_decay_schedule` has two phases. With initial value $\eta_0$, peak $\eta_{\max}$, end
value $\eta_{\text{end}}$, $T_w$ warmup steps and $T$ total steps (`decay_steps` counts from step 0
and includes the warmup):

During warmup, for $t < T_w$, the value rises linearly:

$$
\eta(t) = \eta_0 + (\eta_{\max} - \eta_0)\, \frac{t}{T_w} .
$$

Afterwards, for $T_w \le t \le T$, it follows half a period of a cosine:

$$
\eta(t) = \eta_{\text{end}} + \frac{\eta_{\max} - \eta_{\text{end}}}{2} \left( 1 + \cos\!\left( \pi\, \frac{t - T_w}{T - T_w} \right) \right) .
$$

The notebook uses $\eta_0 = 0$, $\eta_{\max} = 3 \times 10^{-3}$, $\eta_{\text{end}} = 10^{-5}$,
$T = 640$ at full size and $T_w = T / 10 = 64$, exactly the first epoch. Some values:

| Step $t$ | Phase | $\eta(t)$ |
|---|---|---|
| 0 | start of warmup | $0$ |
| 32 | halfway through warmup | $1.5 \times 10^{-3}$ |
| 64 | peak | $3 \times 10^{-3}$ |
| 352 | halfway through the cosine, $\cos(\pi/2) = 0$ | $(3 \times 10^{-3} + 10^{-5}) / 2 = 1.505 \times 10^{-3}$ |
| 640 | end, $\cos(\pi) = -1$ | $10^{-5}$ |

Why this shape:

- **Warmup.** Section 3 showed that Adam's first steps have size $\eta$ in every parameter, based on
  second-moment estimates built from one or a few gradients. Starting with a small $\eta$ limits the
  damage while those estimates settle. Step 0 has $\eta = 0$ and changes nothing.
- **Decay.** With a constant learning rate the iterate ends up bouncing around a minimum at a
  distance set by $\eta$ and the gradient noise (the circling in the figure of section 3). Lowering
  $\eta$ shrinks that region. The cosine spends a long time near the peak and near the end, with the
  fastest decrease in the middle.

![The learning rate rising linearly from zero to three thousandths over 64 steps, then following half a cosine down to nearly zero at step 640, with a dashed horizontal line at one thousandth.](figures/warmup_cosine_schedule.png)

*The notebook's schedule at full size, computed from the formula above, with the constant $10^{-3}$
of the first Adam run for comparison. The schedule is above that constant from about step 21 to
about step 415.*

**In the notebook:** the `schedule` cell and its plot; the comparison plot of the two training runs.

## 7. Treating parameters differently

All three tools below take a pytree that mirrors the parameters.

**Mask.** `adamw(..., mask=decay_mask)` with `decay_mask = [{"w": True, "b": False}, ...]` applies
`add_decayed_weights` only where the mask is `True`. In the formula of section 5, $\lambda$ becomes 0
for biases. Biases and normalization scales are usually exempt: there are few of them, and
shrinking them does not make the function smoother.

**`multi_transform`.** A label tree assigns each leaf to a named transformation. The notebook maps
the first layer to `optax.set_to_zero()`, whose update is $u = 0$, and the rest to `adam(1e-3)`. The
frozen layer still receives a gradient (the backward pass still computes it), but the update
discards it. To also save the computation you would stop the gradient in the model; lab 11 freezes
layers in Flax NNX. The same mechanism gives discriminative learning rates: two labels, two Adam
instances with different $\eta$.

**`MultiSteps` (gradient accumulation).** With `every_k_schedule=k`, the wrapper keeps a running
mean of the gradients it receives. For $k - 1$ calls it returns zero updates; on the $k$-th call it
passes the mean to the inner optimizer and resets. If the $k$ mini-batches have $B$ examples each:

$$
\bar{g} = \frac{1}{k} \sum_{j=1}^{k} \left( \frac{1}{B} \sum_{i \in \mathcal{B}_j} \nabla \ell_i \right)
= \frac{1}{kB} \sum_{i \in \mathcal{B}_1 \cup \dots \cup \mathcal{B}_k} \nabla \ell_i ,
$$

which is the gradient of one batch of $kB$ examples, provided the parameters did not change in
between, and they did not, because the intermediate updates were zero. The memory cost is that of a
batch of $B$; the price is $k$ forward and backward passes per parameter update. The inner optimizer
and its schedule advance once per real update, so a schedule written in optimizer steps must be
planned with that in mind.

**In the notebook:** "Weight decay on weights only", "Different treatment for different
parameters", "Gradient accumulation"; exercise 2 (linear probe) and exercise 3 (a custom
transformation built with `optax.GradientTransformation`).

## 8. Scaling to several devices

### Mesh, partition spec, sharding

- A **mesh** is a named grid of devices. The notebook's is one axis called `"data"` with 4 devices.
- A **`PartitionSpec`** has one entry per array dimension: a mesh axis name to split that dimension
  along it, or `None` to leave it whole. `P("data")` on an array of shape `(128, 20)` splits
  dimension 0 into 4 blocks of 32 rows; trailing dimensions that are not mentioned are not split.
  `P()` splits nothing: the array is **replicated**, every device holds all of it.
- A **`NamedSharding`** is a mesh together with a spec. `jax.device_put(x, sharding)` places the
  pieces. The result is still one `jax.Array` of shape `(128, 20)`; the sharding is metadata about
  where its bytes live.

![Left: a batch of 128 rows and 20 columns divided into four horizontal bands of 32 rows, one per device. Right: four device boxes, each holding a full copy of the parameters and its own 32 rows of the batch.](figures/sharding_layout.png)

*Left: the batch under `P("data")`. Right: what each of the four devices holds when the parameters
are replicated with `P()`.*

### Why the gradient is the same

Split the batch of $B$ examples into $D$ shards $\mathcal{S}_1, \dots, \mathcal{S}_D$ of $B / D$
examples each. The mean loss regroups as

$$
L(\theta) = \frac{1}{B} \sum_{i=1}^{B} \ell_i(\theta)
= \frac{1}{D} \sum_{d=1}^{D} \underbrace{\frac{D}{B} \sum_{i \in \mathcal{S}_d} \ell_i(\theta)}_{L_d(\theta)} ,
$$

and since differentiation is linear,

$$
\nabla L(\theta) = \frac{1}{D} \sum_{d=1}^{D} \nabla L_d(\theta) .
$$

Each $\nabla L_d$ depends only on the parameters and on shard $d$, so device $d$ can compute it
alone. One combination across devices gives the full gradient. This is the same algebra as
PyTorch's `DistributedDataParallel`. The difference is who writes it: in JAX you call the unchanged
`loss_fn` on sharded inputs, and the compiler partitions the program and inserts the cross-device
reduction. The notebook confirms the result with `assert_allclose` against the single-device
gradient; the tolerance is there because summing in a different order changes floating-point
rounding.

```mermaid
flowchart TD
    X["batch x, y: P('data'), 32 rows per device"] --> D0["device 0: forward + backward on its shard"]
    X --> D1["device 1: forward + backward on its shard"]
    X --> D2["device 2: forward + backward on its shard"]
    X --> D3["device 3: forward + backward on its shard"]
    PR["params: P(), replicated"] --> D0
    PR --> D1
    PR --> D2
    PR --> D3
    D0 --> R["combine across devices"]
    D1 --> R
    D2 --> R
    D3 --> R
    R --> GR["gradient, replicated on every device"]
    GR --> O["optimizer update, identical on every device"]
```

The gradient comes back replicated, the optimizer update is a function of replicated values, and so
the new parameters are replicated again. A data-parallel training step is the ordinary step called
with sharded inputs, which is what the notebook's `sharded_step` does.

Constraints that follow directly: the split dimension must be divisible by the number of devices on
that axis ($128 / 4 = 32$), and the effective batch per device is $B / D$. This is **data
parallelism**. When the model itself does not fit on one device, parameters are sharded too, along
a second mesh axis.

The notebook's four devices are simulated: `jax.config.update("jax_num_cpu_devices", 4)` splits the
host CPU into four logical devices, and it must run before JAX initializes its backend. This shows
that the program is correct, not that it is faster; four logical devices on one CPU share the same
cores.

**In the notebook:** "Scaling to several devices": the mesh, `x_sharded`, `grad_fn`, `sharded_step`.

## 9. Measuring performance

**Compile once, run many times.** The first call of a jitted step traces and compiles; later calls
with the same shapes and dtypes reuse the program. If compilation costs $C$ and a step costs $s$,
then $n$ steps cost

$$
C + n\, s , \qquad \text{average per step} = s + \frac{C}{n} .
$$

For a training run with many steps only $s$ matters; for a benchmark of three calls $C$ dominates.
Always time the two separately, as the notebook does.

**Wait for the result.** JAX dispatches work asynchronously: a call can return before the
computation has finished. Timing without `jax.block_until_ready` may measure only the dispatch. The
notebook blocks on the first call, and after its 50-step loop it blocks on the last output before
stopping the clock, then divides by 50.

**Watch for recompilation.** Each new input shape, dtype or pytree structure adds an entry to the
cache. If `step._cache_size()` grows during training, something is changing: a ragged last batch, a
Python scalar that is sometimes `int` and sometimes `float`, a static argument that varies.

**In the notebook:** "Measuring performance".

## How it maps to PyTorch / Keras

| Concept | Optax / JAX (this lab) | PyTorch | Keras 3 |
|---|---|---|---|
| Create | `opt = optax.adam(1e-3)`; `state = opt.init(params)` | `opt = torch.optim.Adam(model.parameters(), 1e-3)` | `keras.optimizers.Adam(1e-3)` |
| One step | `update` then `apply_updates` | `zero_grad(); loss.backward(); opt.step()` | `optimizer.apply(grads, variables)` |
| Loss reduction | per example; call `.mean()` | `reduction="mean"` by default | reduced by default |
| Schedule | a function passed as `learning_rate` | `lr_scheduler` object, `scheduler.step()` | a `LearningRateSchedule` passed as `learning_rate` |
| Clip by global norm | `optax.clip_by_global_norm(1.0)` in the chain | `torch.nn.utils.clip_grad_norm_(params, 1.0)` | `global_clipnorm=1.0` |
| Decoupled weight decay | `optax.adamw`, default `1e-4` | `torch.optim.AdamW`, default `1e-2` | `keras.optimizers.AdamW` |
| No decay on biases | `mask=` pytree | parameter groups | `exclude_from_weight_decay` |
| Freeze layers | `multi_transform` with `set_to_zero` | `requires_grad_(False)` | `layer.trainable = False` |
| Gradient accumulation | `optax.MultiSteps(opt, k)` | call `step()` every `k` batches | `gradient_accumulation_steps=k` |
| Several devices | mesh + `NamedSharding`, same step | `DistributedDataParallel` | `tf.distribute` strategies |

## Common misunderstandings

- **"The optimizer holds my parameters."** It holds nothing. If you do not keep the returned
  `params` and `opt_state`, the step did not happen.
- **"`updates` are gradients."** They are the final increments, sign and learning rate included.
  `apply_updates` adds them.
- **"Calling `optimizer.init` again is harmless."** It resets the moments and the step count, and
  with it the schedule.
- **"The order of links in `chain` is cosmetic."** It is function composition. Clipping before Adam,
  decay after Adam and learning rate last each mean something different from the alternatives.
- **"AdamW is Adam plus an L2 term."** That is exactly what it is not; see section 5.
- **"A frozen layer costs nothing."** `set_to_zero` discards the update, not the backward pass.
- **"`MultiSteps` with `k = 4` gives four times the steps."** It gives one parameter update per four
  calls, with the gradient of a four times larger batch.
- **"Sharding the batch makes each device train its own model."** The parameters stay replicated
  and identical; the devices jointly compute one gradient.
- **"Simulated CPU devices show the speed-up."** They show that the sharded program is correct.

## References

From the notebook:

- [Optax: getting started](https://optax.readthedocs.io/en/latest/getting_started.html): the `init` / `update` / `apply_updates` loop on a small example.
- [Optax: combining optimizers](https://optax.readthedocs.io/en/latest/api/combining_optimizers.html): reference for `chain` and `multi_transform`.
- [Optax: optimizer schedules](https://optax.readthedocs.io/en/latest/api/optimizer_schedules.html): reference for `warmup_cosine_decay_schedule` and the other schedules.
- [Optax: optimizer wrappers](https://optax.readthedocs.io/en/latest/api/optimizer_wrappers.html): reference for `MultiSteps` and masking.
- [Optax: losses](https://optax.readthedocs.io/en/latest/api/losses.html): reference for `softmax_cross_entropy_with_integer_labels` and the rest.
- [Distributed arrays and automatic parallelization](https://docs.jax.dev/en/latest/parallel.html): the official guide to meshes, `NamedSharding` and `shard_map`.
- [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980): Kingma and Ba (2014).
- [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101): Loshchilov and Hutter (2017), the AdamW paper.

Added for this document:

- [SGDR: Stochastic Gradient Descent with Warm Restarts](https://arxiv.org/abs/1608.03983): Loshchilov and Hutter (2016), the origin of cosine learning-rate decay.
- [On the difficulty of training recurrent neural networks](https://arxiv.org/abs/1211.5063): Pascanu, Mikolov and Bengio (2013), which introduced gradient norm clipping.
- [jax.sharding module](https://docs.jax.dev/en/latest/jax.sharding.html): reference for `Mesh`, `NamedSharding` and `PartitionSpec`.
