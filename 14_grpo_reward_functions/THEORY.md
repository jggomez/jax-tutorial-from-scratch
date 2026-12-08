# 14 · GRPO and reward functions — Theory

This is the companion to the notebook [`14_grpo_reward_functions.ipynb`](14_grpo_reward_functions.ipynb).
The notebook writes reward functions and runs Tunix's `GRPOLearner`; this document develops
the mathematics it relies on. Statements about Tunix 0.1.8 repeat what the notebook's source
says and checks; the formulas marked "paper" are the ones of the GRPO and PPO papers.

## What this document covers

- Why a language model is a policy, and how the policy gradient is derived.
- Why a baseline is needed, and how GRPO gets one from a group of samples.
- How to design reward functions, and how models exploit badly designed ones.
- The group-relative advantage: formula, worked numbers, invariances, and the groups that
  give no gradient.
- The update: importance ratio, PPO's clipped objective, and the KL term to a reference policy.
- Why sample diversity (temperature, seeds) is a requirement and not a detail.
- How to read the metrics of a run.

## 1. From targets to rewards: the policy gradient

### A language model is a policy

A causal language model with parameters $\theta$ assigns a probability to a completion
$y = (y_1, \dots, y_T)$ given a prompt $x$:

$$\pi_\theta(y \mid x) = \prod_{t=1}^{T} \pi_\theta(y_t \mid x, y_{<t})$$

In reinforcement learning words: the model is the **policy** (Tunix calls it the *actor*),
choosing a token is an **action**, the text so far is the **state**, and a sampled completion
is a **rollout**. A reward function $R(x, y)$ gives a number to a finished completion.

Supervised fine-tuning (notebook 13) has a target $y^\star$ for each prompt and minimises
$-\log \pi_\theta(y^\star \mid x)$. Here there is no target. The goal is to raise the expected
reward of what the model itself writes:

$$J(\theta) = \mathbb{E}_{x \sim \mathcal{D}} \; \mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)} \big[ R(x, y) \big]$$

### Why backpropagation alone does not work

Two steps between $\theta$ and the reward are not differentiable. Sampling a token is a
discrete choice, and $R$ is ordinary Python (a regular expression, a comparison with an
integer). `jax.grad` cannot go through either. The policy gradient avoids both: it needs the
gradient of the **log-probability** of the sample, never the gradient of the reward.

### Derivation

Write the expectation as a sum over all completions and use
$\nabla_\theta \pi_\theta = \pi_\theta \nabla_\theta \log \pi_\theta$ (the log-derivative trick):

$$
\begin{aligned}
\nabla_\theta J
&= \nabla_\theta \sum_{y} \pi_\theta(y \mid x)\, R(x, y)
 = \sum_{y} \pi_\theta(y \mid x)\, \nabla_\theta \log \pi_\theta(y \mid x)\, R(x, y) \\
&= \mathbb{E}_{y \sim \pi_\theta} \big[ R(x, y)\, \nabla_\theta \log \pi_\theta(y \mid x) \big]
\end{aligned}
$$

$R$ does not depend on $\theta$, so it is a plain weight. Since
$\log \pi_\theta(y \mid x) = \sum_t \log \pi_\theta(y_t \mid x, y_{<t})$, the estimate from one
sample is

$$\hat{g} = R(x, y) \sum_{t=1}^{T} \nabla_\theta \log \pi_\theta(y_t \mid x, y_{<t})$$

This is the REINFORCE estimator. Compare it with supervised learning: the gradient of the
SFT loss is $-\nabla_\theta \log \pi_\theta(y^\star \mid x)$, the same expression with weight 1
on a given answer. RL is "weighted maximum likelihood on your own samples": sample an answer,
then do a likelihood step on it, scaled by how good it was.

### A worked example

Reduce the model to one decision: the first token is `<` (the answer will start with the
tag) or `The` (it will start with an explanation). The probabilities are
$\pi = (0.3, 0.7)$ and the rewards are $R = (1, 0)$. For a softmax over logits $z$,
$\partial \log \pi_a / \partial z_k = \mathbb{1}[a = k] - \pi_k$.

Exact gradient for the logit of `<`: $\pi_1 (1 - \pi_1)(R_1 - R_2) = 0.3 \cdot 0.7 \cdot 1 = 0.21$.

Single-sample estimates $R \cdot (\mathbb{1}[a = 1] - \pi_1)$:

| Sampled token | Probability | Estimate without baseline | Estimate with baseline $b = 0.3$ |
|---|---|---|---|
| `<` | 0.3 | $1 \cdot 0.7 = 0.70$ | $(1 - 0.3) \cdot 0.7 = 0.49$ |
| `The` | 0.7 | $0 \cdot (-0.3) = 0$ | $(0 - 0.3) \cdot (-0.3) = 0.09$ |
| Mean | | $0.21$ | $0.147 + 0.063 = 0.21$ |
| Variance | | $0.103$ | $0.034$ |

Both columns have the right mean. The second has a third of the variance, and in it a bad
sample also teaches something: its log-probability is pushed down. That column uses a
**baseline**, the subject of the next subsection.

### Baselines and advantages

For any $b$ that does not depend on the sampled $y$:

$$\mathbb{E}_{y \sim \pi_\theta}\big[ b\, \nabla_\theta \log \pi_\theta(y \mid x) \big] = b\, \nabla_\theta \sum_y \pi_\theta(y \mid x) = b\, \nabla_\theta 1 = 0$$

So $R$ can be replaced by $R - b$ without changing the expected gradient. The quantity
$A = R - b$ is the **advantage**: how much better this sample is than what is expected for
this prompt. A good baseline is the expected reward of the prompt, $b(x) \approx \mathbb{E}_y[R(x, y)]$.
Without it, a prompt on which every answer scores between 10 and 13 produces huge gradients
that mostly cancel.

![Histogram of gradient estimates for a three-armed bandit: with no baseline the estimates spread from about -2 to 3.5, with a baseline they concentrate around the exact gradient 0.42](figures/baseline_variance.png)

*A three-armed bandit with rewards 10, 11 and 13. Each estimate averages 16 samples. Both estimators have the same mean (dashed line); subtracting the expected reward cuts the standard deviation from 1.23 to 0.16.*

PPO learns the baseline with a second network, the critic $V_\phi(x)$. **GRPO takes it from
the data**: sample $G$ completions of the same prompt and use their mean reward. No critic,
no second set of weights to train; the price is $G$ generations per prompt.

```mermaid
flowchart LR
    D["Batch of prompts<br/>(+ extra columns)"] --> R["Rollout: sample G completions<br/>per prompt, temperature > 0"]
    R --> W["Reward functions<br/>plain Python, summed"]
    W --> A["Group advantage<br/>(r - mean) / std per prompt"]
    A --> L["Loss: clipped objective<br/>- beta * KL to the reference"]
    REF["Reference model<br/>frozen"] --> L
    L --> U["Optax update of the<br/>LoRA adapters only"]
    U -->|"next step: new policy"| R
```

**In the notebook:** the section "From targets to rewards" states the four-step loop and the
PPO/GRPO table; the derivation above is what stands behind step 4.

## 2. The task and its reward functions

### What a reward function is in Tunix

The notebook gives the signature: `fn(prompts, completions, **kwargs) -> list[float]`, one
float per sampled completion. Extra dataset columns arrive as keyword arguments, repeated to
line up with the completions, and a function receives only the keyword arguments it names
unless it declares `**kwargs`. Several functions are **added** and each one is logged under
its `__name__`.

The task is arithmetic with a strict output format, `<answer>N</answer>` and nothing else.
The two functions give this total:

| Completion | `format_reward` | `correctness_reward` | Total |
|---|---|---|---|
| `<answer>42</answer>`, target 42 | 1.0 | 2.0 | 3.0 |
| `The result is <answer>42</answer>.` | 0.5 | 2.0 | 2.5 |
| `<answer>41</answer>` | 1.0 | 0.0 | 1.0 |
| `The result is <answer>41</answer>.` | 0.5 | 0.0 | 0.5 |
| `42` (no tags) | 0.0 | 0.0 | 0.0 |

### Design rules

**1. The reward defines the task.** The optimiser maximises the function you wrote, not the
intention behind it. Each property you care about needs a term, and the terms must rank
the outcomes in the order you want. Here: perfect > correct with extra text > well-formed
but wrong > anything without tags.

**2. Dense beats sparse.** GRPO learns from *differences inside a group*. If almost every
sample scores 0, almost every group is constant and contributes nothing (section 3). Partial
credit, like the 0.5 for tags surrounded by text, creates differences between samples that
are all still wrong.

**3. Only ratios matter.** Section 3 shows that advantages do not change when all rewards
are shifted or multiplied by a positive constant. What you control is the *relative* weight
of the terms: 2.0 against 1.0 says that a correct number is worth twice a clean format.

**4. Decompose.** Small functions that each check one thing can be tested one by one, and
their separate curves tell you which behaviour is being learned.

**5. Test them as code.** A reward bug raises no error. Training runs, the curve goes up,
and the model has learned the bug. The notebook's table of hand-written cases is a unit
test, and it runs before any model is loaded.

### Reward hacking

Reward hacking (also called specification gaming) is the policy finding a high-reward
behaviour that the designer did not want. It is not a failure of the optimiser; it is the
optimiser working on a wrong specification. Typical openings in text rewards:

| Flaw | What the model learns |
|---|---|
| The answer is searched anywhere in the text | list many numbers; one of them will match |
| Reward for length or for "reasoning" keywords | pad the reply, repeat the keywords |
| Only the format is rewarded | perfectly formatted wrong answers |
| A judge model gives the score | phrases the judge likes, whatever the content |
| A failed check counts as a pass | make the check fail |

The notebook's functions close the first opening on purpose: `correctness_reward` reads the
number **only from inside the first tag pair**, so a bare `42` earns nothing, and a reply
with ten tag pairs is scored on the first and gets only the 0.5 format credit. The defence
that always applies is to read samples, not only curves: a rising reward together with
strange text is the signature of a hacked reward.

### A reward that cannot score a sample

A reward that depends on a sandbox or a judge can fail. The notebook checks, in a real run,
what Tunix 0.1.8 does with a `NaN`: it is added as 0 to the per-sample sum, and returning
`None` raises an error (issue #3290). "Could not score" becomes "scored zero", the sample
gets a below-average advantage whenever the rest of the group scored above zero, and the
logs do not show it. Mathematically the right treatment would be to leave the sample out of
its group's mean and standard deviation. Since that is not available, the notebook's
`with_fallback` wrapper makes the choice explicit: you pick the neutral value, and a counter
records how often it was used.

**In the notebook:** "The task", "Reward functions", "Test rewards before training" and "A
reward that cannot score a sample (issue #3290)"; the NaN behaviour is verified in "The NaN
check".

## 3. Group advantages

### The formula

For one prompt, the $G$ sampled completions have summed rewards $r_1, \dots, r_G$. With

$$\bar{r} = \frac{1}{G} \sum_{j=1}^{G} r_j \qquad s = \sqrt{\frac{1}{G - 1} \sum_{j=1}^{G} (r_j - \bar{r})^2}$$

the advantage of completion $i$ is

$$A_i = \frac{r_i - \bar{r}}{s + \varepsilon}$$

The notebook states that Tunix uses the sample standard deviation (`ddof=1`, the $G - 1$
above) and $\varepsilon = 10^{-6}$, and checks its NumPy version against
`tunix.rl.advantages.compute_advantages`. Every token of completion $i$ gets the same $A_i$:
the reward judges the whole answer, so there is no per-token credit.

### Worked numbers

Prompt A of the notebook, rewards $(3, 1, 0.5, 0)$:

- $\bar{r} = 4.5 / 4 = 1.125$
- deviations: $(1.875, -0.125, -0.625, -1.125)$
- squares: $(3.5156, 0.0156, 0.3906, 1.2656)$, sum $5.1875$
- $s = \sqrt{5.1875 / 3} = 1.315$
- $A = (1.43, -0.10, -0.48, -0.86)$

Prompt B, rewards $(3, 3, 3, 1)$: $\bar{r} = 2.5$, deviations $(0.5, 0.5, 0.5, -1.5)$, sum of
squares $3$, $s = 1$, so $A = (0.5, 0.5, 0.5, -1.5)$. The three best-possible answers get a
small push; the one failure gets a large one.

Prompt C, rewards $(1, 1, 1, 1)$: every deviation is 0, so $A = 0 / (0 + 10^{-6}) = 0$.

![Two bar charts: rewards of three groups of four answers with their group means, and below them the standardised advantages, which are zero for the group with equal rewards](figures/group_advantages.png)

*The three groups of the notebook. Advantages sum to zero inside each group; the group with equal rewards produces no update at all.*

### Properties

**Zero sum.** $\sum_i A_i = 0$ in every group. Some answers are pushed up and others down,
always.

**Shift invariance.** Adding a constant $c$ to all rewards of a group changes $\bar{r}$ by
$c$ and leaves $r_i - \bar{r}$ and $s$ unchanged. A reward term that is the same for the
whole group has no effect.

**Scale invariance.** Multiplying the rewards of a group by $k > 0$ multiplies both
$r_i - \bar{r}$ and $s$ by $k$. The advantages stay the same (up to $\varepsilon$). Hence
design rule 3, and hence each prompt contributes gradients of similar size whether its
rewards differ by 0.1 or by 10.

**Bounded size.** With `ddof=1` the largest advantage occurs for one winner among equal
losers and equals $(G - 1) / \sqrt{G}$: 1.5 for $G = 4$. For $G = 2$ the advantages are
always $\pm 1/\sqrt{2} \approx \pm 0.71$ when the two rewards differ, whatever their size.

**Is the group mean a valid baseline?** Section 1 required a baseline that does not depend
on the sample, and $\bar{r}$ contains $r_i$. Separating it out:

$$r_i - \bar{r} = \frac{G - 1}{G} \Big( r_i - \frac{1}{G - 1} \sum_{j \ne i} r_j \Big)$$

The term in parentheses uses the mean of the *other* samples, which is independent of
sample $i$ and therefore a valid baseline. So the centred reward is an unbiased advantage
times the constant $(G - 1)/G$. Dividing by $s$ is a different matter: it rescales each
group by a data-dependent factor, which changes how much each prompt weighs. That is a
deliberate normalisation, not an unbiased estimate.

### Groups that give no gradient

A group with equal rewards is wasted compute: $G$ generations, zero update. For a 0/1 reward
that a sample earns with probability $p$, independently:

$$P(\text{all equal}) = p^G + (1 - p)^G$$

For $p = 0.05$: $0.815$ with $G = 4$, $0.663$ with $G = 8$, $0.440$ with $G = 16$. The
notebook's exercise 3 measures the same quantity on simulated rewards.

![Curves of the probability that all rewards in a group are equal as a function of the success probability, for group sizes 2, 4, 8 and 16; the curves are high near 0 and 1 and lowest at 0.5](figures/zero_gradient_groups.png)

*Share of groups without gradient for a 0/1 reward. Signal is lost at both ends: when the task is too hard for every sample and when it is already solved. Larger groups help; partial credit removes the problem at its source.*

The same thing happens when the $G$ completions are the same text, which is why section 5
treats sampling diversity as a requirement.

**In the notebook:** "Group advantages by hand", the three observations under its figure,
and exercises 2 and 3.

## 4. The update: clipped objective and KL term

### The probability ratio

The rollout was sampled from the policy as it was at sampling time, $\pi_{\text{old}}$. To
evaluate a *changed* policy $\pi_\theta$ on those same samples, importance sampling reweights
each sampled token $o_t$ by

$$\rho_t(\theta) = \frac{\pi_\theta(o_t \mid x, o_{<t})}{\pi_{\text{old}}(o_t \mid x, o_{<t})} = \exp\big(\log \pi_\theta(o_t \mid \cdot) - \log \pi_{\text{old}}(o_t \mid \cdot)\big)$$

The surrogate objective is $L(\theta) = \mathbb{E}[\rho_t(\theta)\, A]$. Because
$\nabla_\theta \rho_t = \rho_t \nabla_\theta \log \pi_\theta$, at $\theta = \theta_{\text{old}}$ (where
$\rho_t = 1$) its gradient is $A\, \nabla_\theta \log \pi_\theta(o_t \mid \cdot)$: the policy
gradient of section 1. The surrogate is the same first step, written so that it stays
meaningful for a few more steps on the same data.

### Clipping

Importance weights are reliable only near $\rho = 1$. Far from it, the old samples say
little about the new policy, and maximising $\rho A$ without limit would push the
probability of a good token towards 1 on the evidence of one sample. PPO bounds the gain:

$$L^{\text{clip}}_t = \min\big( \rho_t A,\; \operatorname{clip}(\rho_t,\, 1 - \epsilon,\, 1 + \epsilon)\, A \big)$$

| Advantage | Ratio | Value | Gradient |
|---|---|---|---|
| $A > 0$ | $\rho \le 1 + \epsilon$ | $\rho A$ | pushes the token's probability up |
| $A > 0$ | $\rho > 1 + \epsilon$ | $(1 + \epsilon) A$ | zero: already raised enough |
| $A < 0$ | $\rho \ge 1 - \epsilon$ | $\rho A$ | pushes the probability down |
| $A < 0$ | $\rho < 1 - \epsilon$ | $(1 - \epsilon) A$ | zero: already lowered enough |

The $\min$ makes the bound one-sided. A change in the *wrong* direction (a good token made
less likely, a bad one more likely) is never clipped, so the gradient can always undo it.

Example with $\epsilon = 0.2$ and $A = 1.43$: a token sampled with probability 0.30 that now
has probability 0.33 gives $\rho = 1.1$ and contributes $1.573$; at probability 0.39,
$\rho = 1.3$, the contribution is capped at $1.2 \cdot 1.43 = 1.716$ and its gradient is zero.

![Two panels showing the clipped objective as a function of the probability ratio for advantage +1 and -1, with the unclipped line dashed and the flat zero-gradient region shaded](figures/clipped_objective.png)

*The clipped objective for a positive and a negative advantage. In the shaded region the objective is flat, so the token stops contributing to the gradient.*

In the textbook algorithm $\rho = 1$ for every token on the first gradient pass over a batch
of rollouts, so clipping can only bind on later passes; `num_iterations` in `GRPOConfig` is
the number of passes, and the notebook uses 1. The fraction of tokens in the flat region is
the `actor/pg_clipfrac` metric that the notebook plots.

### The KL term to the reference policy

Clipping limits each step. It does not limit the sum of many steps: after a thousand
bounded steps the model can be anywhere, including a place where it scores well on the
reward and has lost its general language ability. GRPO adds a penalty for the distance to
a **frozen reference policy** $\pi_{\text{ref}}$, the pretrained model:

$$\mathrm{KL}\big(\pi_\theta \parallel \pi_{\text{ref}}\big) = \sum_{v} \pi_\theta(v \mid \cdot)\, \log \frac{\pi_\theta(v \mid \cdot)}{\pi_{\text{ref}}(v \mid \cdot)}$$

summed over the vocabulary, at each position. The paper does not compute this sum. It uses
an estimator that needs only the probability of the sampled token under both models:

$$\widehat{\mathrm{KL}}_t = \frac{\pi_{\text{ref}}(o_t \mid \cdot)}{\pi_\theta(o_t \mid \cdot)} - \log \frac{\pi_{\text{ref}}(o_t \mid \cdot)}{\pi_\theta(o_t \mid \cdot)} - 1$$

Call the ratio $u$. When $o_t \sim \pi_\theta$, $\mathbb{E}[u] = \sum_v \pi_\theta(v)\, \pi_{\text{ref}}(v) / \pi_\theta(v) = 1$,
so $\mathbb{E}[u - \log u - 1] = \mathbb{E}[\log(\pi_\theta / \pi_{\text{ref}})]$, which is the
KL divergence: the estimator is unbiased. And $u - \log u - 1 \ge 0$ for every $u > 0$, with
equality only at $u = 1$, so each token's penalty is non-negative, unlike the plain log-ratio.

![Left: KL divergence between a two-token actor distribution and a reference, for reference probabilities 0.5 and 0.9, zero where the two agree. Right: the per-token estimator x minus log x minus 1 against log x, compared with half the squared log ratio](figures/kl_penalty.png)

*Left: the exact KL for a two-token vocabulary is zero where actor and reference agree and grows as the actor moves away. Right: the per-token estimator of the paper; near zero it behaves like half the squared log-ratio.*

The paper's full objective, to maximise, for a prompt with $G$ sampled outputs $o_i$:

$$J_{\text{GRPO}}(\theta) = \frac{1}{G} \sum_{i=1}^{G} \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} \Big[ \min\big( \rho_{i,t} A_i,\; \operatorname{clip}(\rho_{i,t}, 1 - \epsilon, 1 + \epsilon)\, A_i \big) - \beta\, \widehat{\mathrm{KL}}_{i,t} \Big]$$

The notebook describes Tunix's loss in the same terms (the clipped objective per token plus
$\beta \cdot \mathrm{KL}$ to the frozen reference) and sets $\beta = 0.04$, $\epsilon = 0.2$.
The two safeguards have different jobs:

| | Clipping ($\epsilon$) | KL term ($\beta$) |
|---|---|---|
| Compared with | the policy that sampled the rollout | the frozen pretrained model |
| Limits | the size of one update | the total drift over training |
| Resets every step | yes | no |

**In the notebook:** "The update" (the clipped-objective figure), the `beta` and `epsilon`
rows of the settings table in "Wiring the engine", and exercise 4 (`beta=0.0`).

## 5. Sampling diversity and the seed

The advantage is a comparison, so the group must contain different answers. Three things
control that:

- **Temperature.** Greedy decoding gives $G$ identical completions, equal rewards and
  $A = 0$. The rollout must sample; the notebook uses temperature 0.9 with `top_p=1.0`.
  Higher temperature explores more and also produces more nonsense.
- **The random key.** `RolloutConfig.seed` defaults to `None`, and the sampler turns `None`
  into key 0 on every call (issue #2398). In this notebook the $G$ answers of a prompt are
  rows of one batch, so they differ; but every training step would reuse the same random
  numbers. The notebook patches `Sampler.__call__` to draw a new seed per call. In
  notebook 15, where each answer is its own call, the same default makes all $G$ samples
  identical.
- **The policy itself.** As training succeeds the policy concentrates, groups become
  uniform, and the gradient fades. This is the right-hand end of the curve in the figure
  of section 3.

**In the notebook:** "Fixing the seed before training (issue #2398)" and the `temperature`
argument in "Wiring the engine".

## 6. Actor and reference, and what is trained

GRPO needs $\pi_\theta$ (the actor) and $\pi_{\text{ref}}$ (frozen). The notebook builds the
actor as the reference plus LoRA adapters, so both share the frozen weights and only the
adapters are new memory and receive gradients. A LoRA adapter starts as a zero update (in
the LoRA paper one of its two matrices is initialised to zero), so at step 0 the actor
equals the reference: the notebook notes that KL starts at zero and grows as the adapters
move. A third copy for $\pi_{\text{old}}$ is not needed, because
$\pi_{\text{old}}$ only enters through the log-probabilities of the sampled tokens.

**In the notebook:** "Models".

## 7. Data, configuration and reading a run

**Batches.** The learner iterates over dictionaries with a `"prompts"` array and any other
columns. In this single-turn learner the prompts are already rendered with the chat
template. Each column is repeated `num_generations` times with `np.repeat`, which is why
the values must be NumPy arrays. One step therefore samples
$\text{prompts per step} \times G$ completions: $4 \times 4 = 16$ in the full configuration.

**Cost.** Generation dominates: every step first samples all completions token by token,
then does the gradient pass. Raising $G$ improves the baseline and reduces the share of
dead groups, and costs generation time in proportion.

**Metrics.** The notebook reads them from `engine.actor_trainer.metrics_logger`:

| Metric | What it tells you |
|---|---|
| `rewards/<function name>` | mean of one reward term: *what* is being learned |
| `rewards/score/mean` | mean total reward of the batch; noisy, because each step has new prompts |
| `completions/mean_length` | tokens per completion; falls when the model stops explaining |
| `actor/kl` | distance to the reference; starts at 0 |
| `actor/pg_clipfrac` | share of tokens in the flat region of the clipped objective |

**Evaluation.** The training reward is measured on *sampled* answers to *changing* prompts.
The notebook's before/after comparison uses greedy decoding on a fixed held-out set: that
measures the mode of the policy, and it is comparable between runs. Keep both; they answer
different questions.

**In the notebook:** "The dataset", "Before training", "Wiring the engine", "What happened"
and "After training".

## How it maps to PyTorch / Keras

| Concept | PyTorch ecosystem | This notebook (JAX / Tunix) |
|---|---|---|
| Policy gradient loss | `-(advantage * dist.log_prob(action)).mean()` with `torch.distributions` | inside `GRPOLearner` |
| Baseline | a critic `nn.Module` trained with an MSE loss (PPO) | group mean and std, `tunix.rl.advantages.compute_advantages` |
| GRPO trainer | `GRPOTrainer` in Hugging Face TRL | `tunix.GRPOLearner` + `tunix.GRPOConfig` |
| Reward functions | plain Python callables | plain Python callables, `fn(prompts, completions, **kwargs)` |
| Rollout | `model.generate(do_sample=True, num_return_sequences=G)` | the Tunix sampler, configured by `RolloutConfig` |
| Trainable subset | PEFT `LoraConfig` + `get_peft_model` | `qwix.LoraProvider` + `qwix.apply_lora_to_model` |
| Optimizer with clipping | `torch.optim.AdamW` + `clip_grad_norm_` | `optax.chain(optax.clip_by_global_norm, optax.adamw)` |
| Keras | no built-in equivalent; a custom `train_step` | the same learner |

## Common misunderstandings

- **"A reward of 3.0 is a strong signal."** Only the comparison inside the group counts. In
  prompt B the perfect answers get $+0.5$ and the single failure gets $-1.5$.
- **"Adding a small bonus to every answer encourages the model."** A constant inside a
  group is removed by the mean. It has no effect.
- **"GRPO has no baseline."** It has no *learned* baseline. The group mean is the baseline.
- **"The KL term and the clipping do the same thing."** Clipping is relative to the policy
  of the current step and resets each step; the KL term is relative to the pretrained model
  and accumulates.
- **"The reward function must be differentiable."** It is never differentiated. Only
  $\log \pi_\theta$ of the sampled tokens is.
- **"A rising reward curve means the model got better at the task."** It means the model
  got better at the reward. Whether that is the task depends on the reward; read samples.
- **"Greedy rollouts would be less noisy."** They would give identical answers per prompt,
  zero advantages and no learning.
- **"NaN means the sample is skipped."** In Tunix 0.1.8 it is counted as a reward of 0.
- **"More generations per prompt is always better."** It costs generation time linearly.
  With a fixed budget it trades prompts per step against baseline quality.

## References

From the notebook:

- [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300): Shao et al., the paper that introduces GRPO.
- [DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948): GRPO with format and accuracy rewards at scale.
- [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347): Schulman et al., the clipped objective.
- [Tunix on GitHub](https://github.com/google/tunix) and the [Tunix documentation](https://tunix.readthedocs.io/en/latest/): `GRPOLearner`, `RLEngine`.
- [Qwix on GitHub](https://github.com/google/qwix): LoRA for the actor.
- Tunix issues: [#2398](https://github.com/google/tunix/issues/2398) (every sampler call uses key 0 by default) and [#3290](https://github.com/google/tunix/issues/3290) (a NaN reward counts as 0).
- [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct): the model card.

Added for the theory:

- [Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning](https://doi.org/10.1007/BF00992696): Williams, 1992, the REINFORCE estimator and baselines.
- [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/the-book-2nd.html): Sutton and Barto, 2nd edition; chapter 13 covers policy gradient methods.
- [Trust Region Policy Optimization](https://arxiv.org/abs/1502.05477): Schulman et al., the surrogate objective that PPO simplifies.
- [High-Dimensional Continuous Control Using Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438): Schulman et al., advantages and the bias/variance trade-off.
- [Concrete Problems in AI Safety](https://arxiv.org/abs/1606.06565): Amodei et al., section on reward hacking.
- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685): Hu et al.
