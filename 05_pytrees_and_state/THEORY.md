# 05 · Pytrees and state — Theory

A companion to [`05_pytrees_and_state.ipynb`](05_pytrees_and_state.ipynb). The notebook uses pytrees
to train an MLP in pure JAX; this document explains the data structure, the functional treatment of
state, and the mathematics of the training step.

## What this document covers

- The precise definition of a pytree: nodes, leaves, the structure descriptor and the flattening order.
- How `jax.tree.map`, `flatten` / `unflatten` and `ravel_pytree` follow from that definition.
- How `grad`, `jit`, `vmap` and `scan` treat a pytree argument.
- Custom nodes: data fields versus static fields in a registered dataclass.
- State as an explicit value: the `new_state, metrics = step(state, batch)` contract.
- The mathematics of the notebook's training step: softmax cross-entropy, momentum, dropout keys.
- `jax.lax.scan` as a compiled training loop, and why it computes the same thing as the Python loop.
- What a checkpoint of a pytree contains, and the theory behind the exercises (global-norm clipping,
  L2 weight decay, exponential moving average).

## 1. What a pytree is

JAX keeps a registry of **container types** it knows how to take apart and rebuild. Out of the box
it contains `tuple`, `list`, `dict`, `NamedTuple` classes and `None`. A pytree is defined recursively:

- a value whose type is in the registry is a **node**; its children are pytrees;
- any other value is a **leaf**.

So "leaf" is not a property of being an array. It means "not a registered container". Arrays, Python
numbers, strings and arbitrary objects are all leaves. Whether a leaf is *acceptable* is decided
later by the transformation that receives it: `grad` wants floating-point arrays, `jit` wants
anything it can turn into an array.

Every pytree splits into two parts:

$$
\text{tree} \;\longleftrightarrow\; \bigl(\,[\ell_0, \ell_1, \dots, \ell_{n-1}],\ \text{structure}\,\bigr)
$$

a flat list of leaves and a **structure** (a `PyTreeDef`) that records the containers and where each
leaf goes. `jax.tree.flatten` computes the pair; `jax.tree.unflatten(structure, leaves)` inverts it.

The order of the leaves is deterministic: lists and tuples are visited in order, and **dicts are
visited in sorted key order**, not insertion order. For the notebook's first example:

```mermaid
flowchart TD
    T["dict: encoder, head, step"] --> E["encoder: list of 2"]
    T --> H["head: tuple of 2"]
    T --> S(["leaf 6 · step = 0"])
    E --> E0["dict: b, w"]
    E --> E1["dict: b, w"]
    E0 --> L0(["leaf 0 · b, shape (4,)"])
    E0 --> L1(["leaf 1 · w, shape (3, 4)"])
    E1 --> L2(["leaf 2 · b, shape (4,)"])
    E1 --> L3(["leaf 3 · w, shape (4, 4)"])
    H --> L4(["leaf 4 · shape (4, 2)"])
    H --> L5(["leaf 5 · shape (2,)"])
```

Seven leaves. Inside each layer dict, `b` comes before `w` because of the sorting, although the
source writes `w` first. The last leaf is the Python integer `0`.

Two consequences are worth remembering:

- `None` is a node with zero children. It contributes no leaf, so `tree.map` never calls your
  function on it and returns `None` in the same place.
- A list and a tuple with the same contents have different structures. Functions that combine
  several trees compare structures and reject the mismatch.

**In the notebook:** "What is a pytree", the `tree` cell that prints the leaf count, the leaf shapes
and the structure.

## 2. The `jax.tree` toolbox as flatten, apply, unflatten

Every function in the toolbox can be described with the pair from section 1.

**`jax.tree.map(f, tree, *rest)`** flattens all the trees, checks that they share one structure,
applies `f` to the leaves position by position and rebuilds:

$$
\operatorname{map}(f, a, b) = \operatorname{unflatten}\bigl(\text{structure},\ [\,f(a_0, b_0),\ f(a_1, b_1),\ \dots\,]\bigr) .
$$

The SGD update from notebook 02 is this with $f(p, g) = p - \eta g$: it is the vector equation
$\theta \leftarrow \theta - \eta\, \nabla L$ written leaf by leaf, so the code never needs to know how
many layers there are.

**`jax.tree.leaves`** returns only the list; **`jax.tree.reduce`** folds over it. Counting
parameters is a reduction: for the notebook's `arrays_only` tree,

$$
4 + 12 + 4 + 16 + 8 + 2 = 46 .
$$

The notebook builds `arrays_only` without the `"step"` entry because that leaf is a Python `int`,
which has no `.size` attribute; a tree you intend to treat as "the parameters" should contain only
arrays.

**`ravel_pytree`** goes one step further than `flatten`: it also reshapes every leaf to one
dimension and concatenates them, giving a single vector $\theta \in \mathbb{R}^{P}$ plus a function
`unravel` that restores the tree. This is the bridge to algorithms stated for vectors: a SciPy
optimizer, a line search, a Hessian-vector product, an eigenvalue estimate of the Hessian.

![A horizontal bar divided into six segments of sizes 4, 12, 4, 16, 8 and 2, each labelled with the path and shape of a leaf, with the starting offset under each boundary.](figures/flatten_layout.png)

*Where each leaf of the notebook's `arrays_only` tree lands in the flat vector of 46 numbers. Leaf
$k$ occupies a contiguous slice; `unravel` cuts the vector at these offsets and reshapes.*

**`jax.tree.map_with_path`** passes the path as well as the leaf. A path is a tuple of key objects
(a dict key, a sequence index, an attribute name). The notebook's `decay_weights_only` looks for a
dict key equal to `"w"` and multiplies only those leaves by $0.9$, leaving biases alone. Selecting
leaves by path is the mechanism behind masks and labels in Optax (notebook 06).

**In the notebook:** "The `jax.tree` toolbox": the `doubled` / `shapes` / `updated` cell, the
`flatten` and `ravel_pytree` cell, and `decay_weights_only`.

## 3. How transformations see a pytree

A JAX transformation flattens its inputs, works on the list of leaves, and unflattens its outputs.
The details differ per transformation:

| Transformation | What it does with a pytree argument |
|---|---|
| `jax.grad(f)(tree, ...)` | differentiates with respect to every leaf of the first argument and returns a tree **with the same structure** holding the gradients; leaves must be floating-point arrays |
| `jax.jit(f)` | traces the leaves as arrays; the structure is part of the cache key, so a new structure means a new compilation |
| `jax.vmap(f, in_axes=0)` | applies the axis spec to every leaf (notebook 04, the ensemble) |
| `jax.lax.scan(body, carry, xs)` | the carry may be any pytree, with structure, shapes and dtypes fixed across iterations; outputs are stacked leaf by leaf |

The gradient having the same structure as the parameters is what makes
`jax.tree.map(lambda p, g: p - lr * g, params, grads)` type-check: both trees flatten to lists of the
same length with matching shapes.

Mathematically nothing new happens. If the leaves have $P$ numbers in total, the function is
$L : \mathbb{R}^{P} \to \mathbb{R}$ and the gradient is a vector in $\mathbb{R}^{P}$. The pytree is a
way of keeping that vector cut into named, shaped pieces.

**In the notebook:** every later cell; first made explicit by `grad_of_layer` in "Your own classes
as pytrees".

## 4. Your own classes: data fields and static fields

A `NamedTuple` is already in the registry, so `LinearParams(weight, bias)` is a pytree with two
leaves and attribute access.

For a dataclass you register the type and declare, per field, on which side of the
leaves/structure split it lives:

- a **data field** becomes a child, so its arrays are leaves: traced by `jit`, differentiated by
  `grad`, batched by `vmap`;
- a **static field** (the notebook marks it with `metadata=dict(static=True)`) is stored inside the
  structure. It is never traced. It must be hashable and comparable, because the structure is part
  of the `jit` cache key.

The notebook's first attempt, `Dense`, leaves `activation: str` as a data field. The tree then has
three leaves, one of which is the string `"relu"`, and a transformation would reject it as not a
valid JAX type. `DenseLayer` marks it static: two leaves, and the string moves into the structure.

Two practical consequences of "static means part of the structure":

- `layer.activation == "relu"` inside `__call__` is an ordinary Python comparison on a constant at
  trace time. It is allowed under `jit`, like the `if key is not None` test of notebook 04.
- Calling a jitted function with `activation="relu"` and then with `activation="identity"` compiles
  two programs. Changing the weights compiles nothing.

The gradient of a function with respect to a `DenseLayer` is itself a `DenseLayer`: its `weight` and
`bias` hold $\partial / \partial W$ and $\partial / \partial b$, and its static field is copied
unchanged. That is the "model is a pytree" design the notebook attributes to Equinox and Flax NNX.

**In the notebook:** "Your own classes as pytrees": `LinearParams`, `Dense`, `DenseLayer`.

## 5. State without mutation

A PyTorch training step changes objects in place: `optimizer.step()` rewrites the parameters and the
momentum buffers, dropout advances a global generator, and a counter is incremented somewhere. A
jitted JAX function cannot do any of that, because it is traced once and must be pure (notebook 03).

The functional alternative is to make the state a value. Write $s_t$ for everything that changes
during training. A step is a function

$$
(s_{t+1},\ m_t) = \operatorname{step}(s_t,\ \text{batch}_t) ,
$$

where $m_t$ are the metrics. Training is the repeated application of this function. The notebook's
state is a `NamedTuple` with four fields:

$$
s_t = (\theta_t,\ v_t,\ t,\ k_t)
$$

parameters, momentum buffers with the same structure as the parameters, a step counter and a random
key. All four are pytrees or arrays, so $s_t$ is one pytree.

```mermaid
flowchart LR
    S["state: params, velocity, step, key"] --> SP["split key"]
    SP -->|"dropout key"| G["value_and_grad of cross_entropy"]
    S -->|"params"| G
    B["batch x, y"] --> G
    G -->|"grads"| V["velocity = momentum * velocity + grads"]
    S -->|"velocity"| V
    V --> P["params = params - learning_rate * velocity"]
    S -->|"params"| P
    P --> N["new state: params, velocity, step + 1, new key"]
    V --> N
    SP -->|"carried key"| N
    G -->|"loss, accuracy"| M["metrics"]
```

Nothing is hidden: the diagram is the whole dependency graph of one step, and that is why the whole
step can be compiled, differentiated through, vmapped over (for example over several seeds) or
placed inside `scan`.

**In the notebook:** "State without mutation": `TrainState` and `train_step`.

## 6. The mathematics of the training step

### The model

`forward` is an MLP with layer sizes `[2, 64, 64, 3]`. For a row vector $x$:

$$
h_1 = \operatorname{relu}(x W_1 + b_1), \qquad
h_2 = \operatorname{relu}(h_1 W_2 + b_2), \qquad
z = h_2 W_3 + b_3 ,
$$

with $z \in \mathbb{R}^{3}$ the logits. The parameter count per leaf, in flattening order, is

| Leaf | `[0]['b']` | `[0]['w']` | `[1]['b']` | `[1]['w']` | `[2]['b']` | `[2]['w']` | total |
|---|---|---|---|---|---|---|---|
| Shape | (64,) | (2, 64) | (64,) | (64, 64) | (3,) | (64, 3) | |
| Count | 64 | 128 | 64 | 4096 | 3 | 192 | 4547 |

The middle matrix holds $4096 / 4547 \approx 90\%$ of the parameters, which is why the notebook's bar
chart uses a logarithmic axis. Weights are drawn with standard deviation $\sqrt{2 / \text{fan\_in}}$
(He initialization, derived in the theory document of lab 04).

### Softmax cross-entropy

The logits become class probabilities through the softmax:

$$
p_c = \frac{e^{z_c}}{\sum_{j} e^{z_j}} , \qquad
\log p_c = z_c - \log \sum_{j} e^{z_j} .
$$

The second form is what `jax.nn.log_softmax` computes; it is numerically stable where
`log(softmax(z))` is not, because it never forms a probability that underflows to 0. For an example
whose true class is $y$, the loss is the negative log-probability of that class,

$$
\ell(z, y) = -\log p_y = -z_y + \log \sum_{j} e^{z_j} ,
$$

and the batch loss is the mean over examples. In the code,
`jnp.take_along_axis(log_probs, y[:, None], axis=1)` picks $\log p_{y_i}$ from row $i$.

Differentiate with respect to a logit $z_c$. The first term gives $-1$ if $c = y$ and 0 otherwise.
The second gives $e^{z_c} / \sum_j e^{z_j} = p_c$. So

$$
\frac{\partial \ell}{\partial z_c} = p_c - \mathbb{1}[c = y] .
$$

The gradient at the output is "prediction minus target". It is bounded between $-1$ and $1$, it
vanishes only when the model puts probability 1 on the true class, and its components sum to zero.

Worked example with $z = (2, 1, -1)$ and $y = 1$: the exponentials are $(7.389, 2.718, 0.368)$ with
sum $10.475$, so $p = (0.705, 0.259, 0.035)$, the loss is $-\ln 0.259 = 1.349$, and the gradient is
$(0.705, -0.741, 0.035)$. A model that knows nothing and predicts $p_c = 1/3$ has loss
$\ln 3 \approx 1.10$; a 3-class loss well above that means the model is confidently wrong.

![Left: the curve minus log p falling from large values near p equal to zero to zero at p equal to one, with the point for a uniform three-class guess marked. Right: bars of the softmax probabilities, the one-hot target and their difference for logits two, one and minus one.](figures/cross_entropy.png)

*Left: the loss for one example as a function of the probability given to the true class. Right: the
worked example above; the orange bars are the gradient with respect to the logits.*

### Momentum

Plain gradient descent uses only the current gradient $g_t = \nabla L(\theta_t)$. The notebook's
update keeps a velocity:

$$
v_{t+1} = \mu\, v_t + g_t , \qquad \theta_{t+1} = \theta_t - \eta\, v_{t+1} ,
$$

with momentum $\mu = 0.9$ and learning rate $\eta = 0.05$. Both lines are `jax.tree.map` calls over
trees of the same structure, which is why `velocity` is initialized as `tree.map(zeros_like, params)`.
Unrolling the recursion from $v_0 = 0$:

$$
v_{t+1} = \sum_{i=0}^{t} \mu^{\,t-i}\, g_i .
$$

The velocity is a sum of past gradients with geometrically decaying weights. Two cases show what it
does:

- If the gradient is constant, $v \to g\,(1 + \mu + \mu^2 + \dots) = g / (1 - \mu)$. With $\mu = 0.9$
  the step is ten times larger: the effective learning rate along a consistent direction is
  $0.05 / 0.1 = 0.5$.
- If the gradient flips sign every step, $v \to g / (1 + \mu)$, about half a gradient: oscillating
  components are damped.

Loss surfaces of neural networks typically have directions of very different curvature. The learning
rate must be small enough for the steepest direction, which makes progress along the flat ones slow.
Momentum speeds up exactly those flat, consistent directions.

![Left: contour lines of an elongated quadratic with two optimization paths, one creeping along the valley floor and one swinging across it and reaching the minimum. Right: loss against step on a logarithmic axis for both.](figures/momentum_trajectories.png)

*The notebook's update rule on a toy quadratic whose curvatures differ by a factor of 25, with the
same learning rate for both runs. Without momentum the iterate settles in the valley and crawls; with
momentum it overshoots and oscillates but covers far more distance in 60 steps. This is an
illustration on a two-parameter function, not a result from the notebook.*

This is the same form of momentum as `torch.optim.SGD(momentum=0.9)` and `optax.sgd(momentum=0.9)`.

### Dropout and the key in the state

`forward` applies inverted dropout with rate 0.1 after each hidden layer when a key is supplied.
`train_step` begins with

```python
key, dropout_key = jax.random.split(state.key)
```

uses `dropout_key` for this step's masks and stores `key` in the new state. This is the idiom from
lab 04, carried across steps by the state. If the new key were not stored, every step would split
the same parent and use the same masks: dropout would become a fixed sub-network.

The notebook calls `train_step` with the whole dataset each time, so the gradient itself has no
sampling noise. The only randomness in the training curves is dropout, which is why the notebook
describes them as "a little noisy" and evaluates separately with `key=None`.

**In the notebook:** `init_mlp`, `forward`, `cross_entropy`, `train_step`, and the training loop
with its plots.

## 7. The training loop as a `scan`

`jax.lax.scan(body, init, xs, length)` has these semantics:

```python
carry, outputs = init, []
for x in xs:                      # or `length` times when xs is None
    carry, y = body(carry, x)
    outputs.append(y)
return carry, stack(outputs)
```

The difference from this loop is that `body` is traced **once** and the iteration happens inside the
compiled program. The notebook's `train_many` passes the `TrainState` as the carry, `xs=None`, and
`train_step` as the body. It returns the final state and `history`, a dict whose leaves have a new
leading axis of length `num_steps`.

Three rules follow from "traced once":

- **The carry is type-stable.** The state that comes out of `body` must have the same structure,
  shapes and dtypes as the one that went in. `TrainState` satisfies this by construction: every field
  is replaced by a value of the same type.
- **The length is static.** The compiled program contains a loop of fixed length, so `num_steps` is
  declared with `static_argnames`; a different value compiles a new program.
- **No Python between steps.** You cannot print or append to a list inside the loop. Per-step values
  leave through the stacked outputs.

Why bother? In the Python loop, each iteration returns control to the interpreter, and
`float(metrics["loss"])` waits for the device and copies a number to the host. When a step is
cheap, as it is for a 4547-parameter model, that overhead can exceed the step itself. Inside `scan`
there is one call and one transfer.

Does it compute the same thing? Mathematically yes: both loops apply the same function `train_step`
the same number of times to the same initial state, including the same key, so they generate the
same sequence $s_0, s_1, s_2, \dots$ The notebook checks this by overlaying the two loss curves and
printing the largest difference between them over the scanned steps.

**In the notebook:** "Running the whole loop on the device": `train_many` and the comparison plot.

## 8. Saving a pytree

A checkpoint has to store the leaves; the structure can be recreated by the program. The notebook's
minimal version is:

1. `leaves, structure = jax.tree.flatten(params)`;
2. write the leaves in order with `np.savez`;
3. read them back in the same order and `jax.tree.unflatten(structure, leaves)`.

The file contains anonymous arrays `arr_0, arr_1, ...`. Their meaning comes entirely from the
flattening order, which section 1 showed to be deterministic. The weakness is equally clear: if the
code changes so that the structure differs (a renamed dict key changes the sorted order, a new layer
shifts every index), an old file is restored into the wrong places, and shapes that happen to match
will not raise an error. Storing each leaf under its path (`jax.tree.leaves_with_path` and
`jax.tree_util.keystr`, both used earlier in the notebook) removes that risk; checkpoint libraries
such as Orbax, used in notebook 08, handle this along with the rest of the state.

To resume training exactly you must save the whole `TrainState`, not only the parameters: without
the velocity the first steps after a restart differ, and without the key the dropout masks do.

**In the notebook:** "Saving a pytree".

## 9. Theory for the exercises

### Global norm and clipping (exercise 1)

Treat the whole tree as one vector. Its Euclidean norm is

$$
\lVert g \rVert = \sqrt{\sum_{\text{leaves } k}\ \sum_{i} g_{k,i}^2 } ,
$$

the same number as the norm of `ravel_pytree(g)[0]`. Clipping to a maximum norm $c$ multiplies every
leaf by the same scalar:

$$
g \leftarrow g \cdot \min\!\left(1,\ \frac{c}{\lVert g \rVert}\right) .
$$

If $\lVert g \rVert \le c$ nothing changes. Otherwise the result has norm exactly $c$ and the same
direction. Clipping each leaf separately would change the direction of the overall update; clipping
globally does not. The solution adds $10^{-9}$ to the denominator to avoid dividing by zero.

![Left: the scale factor equal to one up to the maximum norm and falling as its reciprocal beyond, and the resulting norm capped at the maximum. Right: arrows in the plane; those longer than the unit circle are shortened onto it, shorter ones are unchanged.](figures/global_norm_clipping.png)

*Clipping by global norm: one scale factor for the whole tree (left), which shortens long vectors
without turning them (right).*

### L2 weight decay on weights only (exercise 3)

Adding the penalty $\tfrac{\lambda}{2} \lVert W \rVert^2$ to the loss adds $\lambda W$ to the gradient
of $W$. The solution does this directly on the gradient tree for `"w"` leaves and passes `"b"`
leaves through. Biases are usually exempt because they are few and shrinking them does not reduce
the model's sensitivity to its inputs.

### Exponential moving average of parameters (exercise 4)

The averaged parameters follow

$$
e_t = d\, e_{t-1} + (1 - d)\, \theta_t ,
$$

another `tree.map` over two trees of the same structure. Unrolled,
$e_t = (1 - d) \sum_{k \ge 0} d^{\,k}\, \theta_{t-k}$ plus a vanishing contribution $d^{\,t} e_0$ from
the starting value. The weights sum to 1 and their mean age is $d / (1 - d)$ steps: 99 steps for the
solution's $d = 0.99$. The average removes step-to-step noise but lags behind the current
parameters, so early in training it is worse than them and late in training it is often better.

The solution wraps the existing state in a second `NamedTuple`, `EmaState(train, ema_params)`, and
calls the unchanged `train_step` inside `ema_step`. Extending the state without touching the old
step is a direct benefit of the explicit-state design.

![Left: two straight lines on a logarithmic axis showing how fast the weight of a past value decays for decay 0.9 and 0.99. Right: a noisy rising sequence with a fast average that follows it closely and a slow average that is smooth but late.](figures/exponential_moving_average.png)

*Left: the weight an EMA gives to a value as a function of its age. Right: the trade-off on a
synthetic sequence; a higher decay is smoother and slower.*

**In the notebook:** "Exercises" and "Solutions".

## How it maps to PyTorch / Keras

| Concept | JAX (this lab) | PyTorch | Keras 3 |
|---|---|---|---|
| Container of parameters | any pytree | `model.state_dict()` (flat, ordered by name) | `model.get_weights()` (flat list) |
| Apply a function to every parameter | `jax.tree.map(f, params)` | a loop over `model.parameters()` | `keras.tree.map_structure(f, weights)` |
| Parameters with names | `jax.tree.leaves_with_path` | `model.named_parameters()` | `model.variables` and their `.path` |
| One flat vector | `ravel_pytree(params)` | `torch.nn.utils.parameters_to_vector` | concatenate the weights by hand |
| Model class | registered dataclass, Equinox or NNX module | `nn.Module` | `keras.Model` |
| Configuration that is not trained | static field | plain attribute on the module | plain attribute or `get_config()` |
| Optimizer buffers | a field of your state pytree | inside the optimizer object | inside the optimizer object |
| Train step | `state, metrics = train_step(state, batch)` | `zero_grad(); backward(); step()` | `model.train_on_batch` |
| Loop on the device | `jax.lax.scan` | no equivalent in eager mode | `steps_per_execution` in `compile` |
| Checkpoint | save the leaves, rebuild the structure | `torch.save(model.state_dict())` | `model.save_weights` |

## Common misunderstandings

- **"A pytree is a JAX class."** There is no pytree type. Any nesting of registered containers
  qualifies, and the leaves can be anything.
- **"Leaves keep the order I wrote them in."** Dict keys are sorted. Do not rely on insertion order
  when you index into `jax.tree.leaves(...)`.
- **"`None` is a leaf with a missing value."** It is an empty subtree and is skipped by `tree.map`.
- **"A string field is harmless."** As a data field it is a leaf and breaks `grad` and `jit`. As a
  static field it is fine, and changing it triggers a recompilation.
- **"`tree.map` over two trees pairs leaves by name."** It pairs them by position after checking
  that the structures are equal.
- **"Functional state means copying all the parameters every step."** `train_step` returns new
  arrays, but under `jit` the compiler decides where they live and can reuse buffers. The functional
  form is a statement about the program's meaning, not about memory traffic.
- **"`scan` is an optimization that changes results."** It changes where the loop runs. The sequence
  of states is defined by the same function.
- **"A checkpoint of the parameters is enough to resume."** Only for evaluation. Resuming needs the
  optimizer buffers, the step and the key as well.

## References

From the notebook:

- [Pytrees](https://docs.jax.dev/en/latest/pytrees.html): the official guide, including custom node registration and common gotchas.
- [jax.tree module](https://docs.jax.dev/en/latest/jax.tree.html): reference for `map`, `leaves`, `flatten`, `unflatten`, `reduce` and `map_with_path`.
- [jax.tree_util.register_dataclass](https://docs.jax.dev/en/latest/_autosummary/jax.tree_util.register_dataclass.html): reference for data fields versus static metadata fields.
- [jax.flatten_util.ravel_pytree](https://docs.jax.dev/en/latest/_autosummary/jax.flatten_util.ravel_pytree.html): reference for flattening a pytree into one vector.
- [Stateful computations](https://docs.jax.dev/en/latest/stateful-computations.html): the official tutorial on carrying state through pure functions.
- [jax.lax.scan](https://docs.jax.dev/en/latest/_autosummary/jax.lax.scan.html): reference for the loop used by `train_many`.
- [Equinox: neural networks in JAX via callable PyTrees and filtered transformations](https://arxiv.org/abs/2111.00254): Kidger and Garcia (2021), the "model is a pytree" design.

Added for this document:

- [On the importance of initialization and momentum in deep learning](https://proceedings.mlr.press/v28/sutskever13.html): Sutskever, Martens, Dahl and Hinton (2013), on momentum in neural network training.
- [On the difficulty of training recurrent neural networks](https://arxiv.org/abs/1211.5063): Pascanu, Mikolov and Bengio (2013), which introduced gradient norm clipping.
