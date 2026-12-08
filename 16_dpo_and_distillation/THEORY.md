# 16 · DPO and distillation (optional) — Theory

A companion to the notebook `16_dpo_and_distillation.ipynb`. The notebook computes two
losses by hand and runs two Tunix trainers; this document derives those losses and explains
the choices that the notebook has no room to justify.

## What this document covers

- Where preference optimization sits among the four ways to fine-tune a language model.
- Why full fine-tuning needs `float32` weights: the arithmetic of a `bfloat16` update.
- The Bradley-Terry model of pairwise preferences and the RLHF objective.
- The derivation of the DPO loss from those two, the implicit reward, the role of $\beta$,
  the gradient, the failure mode that the loss cannot see, and label smoothing.
- The response log-probability: chain rule, the one-position shift, padding sides, and why
  raw log-probabilities of responses of different lengths cannot be compared.
- ORPO: odds, the odds-ratio term, and how a supervised term replaces the reference model.
- Knowledge distillation: soft targets, temperature, the $T^2$ factor, the mixed loss with
  $\alpha$, the direction of the KL divergence, and top-k distillation.
- A student built from the teacher's layers, the size of the embedding table, and the
  padding problem of an unmasked mean.
- How the pieces map to PyTorch and Keras, common misunderstandings, references.

Every statement about Tunix 0.1.8 below comes from the notebook source or from the
project's API notes; this document does not describe Tunix internals beyond them.

---

## 1. Four ways to fine-tune

All four methods of Part 3 change the same thing, the next-token distribution
$\pi_\theta(y_t \mid x, y_{\lt t})$ of a language model. They differ in what the data says
about that distribution.

| Method | What one training example asserts |
|---|---|
| Supervised (lab 13) | "the right continuation of $x$ is exactly $y$" |
| GRPO (labs 14, 15) | "of the answers you just sampled, this one scored higher" |
| DPO / ORPO | "$y_c$ is better than $y_r$" for two given answers |
| Distillation | "at this position the next-token distribution should be $p_{\text{teacher}}$" |

Two consequences follow directly from the table.

**Cost per step.** GRPO has to generate text to obtain its signal, so a step contains a
sampling loop. The other three only need forward and backward passes on text that already
exists (teacher forcing). The notebook states this as "neither method generates text while
training".

**Extra models in memory.** DPO compares the model with a frozen reference copy;
distillation compares it with a teacher; ORPO and supervised training need nothing else.

A preference pair is weaker information than a target: it says nothing about what the
ideal answer is, only which of two is better. In exchange it is cheap to collect. The
notebook's example is a style preference: both answers of a pair contain the correct
number, the chosen one is the bare number and the rejected one is a chatty sentence.
Because the two responses differ only in style, style is the only thing the gradient can
attribute the preference to. Section 3.6 returns to why that design matters.

```mermaid
flowchart LR
    D["What do you have?"] --> T["A target answer per prompt"] --> S["Supervised: PeftTrainer"]
    D --> R["A function that scores an answer"] --> G["GRPO: GRPOLearner"]
    D --> P["Pairs: a better and a worse answer"] --> Q{"Room for a second model?"}
    Q -->|"yes"| DPO["DPO: DPOTrainer with ref_model"]
    Q -->|"no"| ORPO["ORPO: algorithm='orpo', ref_model=None"]
    D --> M["A larger model that already does the task"] --> K["Distillation: DistillationTrainer"]
```

**In the notebook:** the comparison table in "Four ways to fine-tune".

---

## 2. Why this lab loads the model in float32

Labs 12 to 15 keep the checkpoint in `bfloat16`. That format has 16 bits: 1 sign bit,
8 exponent bits and 7 stored fraction bits (8 significant bits with the implicit leading
one). The spacing between neighbouring representable numbers in the binade
$[2^e, 2^{e+1})$ is $2^{e-7}$.

Take the notebook's example, a weight $w = 0.02$ and an update $u = 2\times10^{-5}$.
Since $2^{-6} = 0.015625 \le 0.02 \lt 2^{-5}$, the spacing around $w$ is

$$
2^{-6-7} = 2^{-13} \approx 1.22\times10^{-4} .
$$

A sum is rounded to the nearest representable number, so any update smaller than half the
spacing, about $6.1\times10^{-5}$, returns the same weight. The update $2\times10^{-5}$ is
three times too small: $w + u = w$ exactly, and the step is lost. In relative terms an
update must be at least between $1/512$ and $1/256$ of the weight to register, which is
the "about 1/256" in the notebook. `float32` has 24 significant bits; the same sum gives
$0.02002$.

Adam-style optimizers produce updates of roughly the size of the learning rate, so with a
learning rate of $3\times10^{-5}$ most updates to most weights would vanish in `bfloat16`.

LoRA training (lab 13 and the DPO half of this lab) does not hit this, because the
trained parameters are new, small `float32` matrices and the frozen base weights are never
added to. Distillation in this lab trains every weight of the student, so both models are
loaded with `load_dtype="float32"`.

**In the notebook:** "The model, in float32" (the cell with the two asserts on
`weight + update`).

---

## 3. Preference optimization: from Bradley-Terry to the DPO loss

### 3.1 Notation

- $x$: a prompt; $y$: a full response, a token sequence $y_1, \dots, y_{n}$ of length
  $n = \lvert y \rvert$.
- $\pi_\theta(y \mid x)$: the probability that the model being trained assigns to the whole
  response. By the chain rule,

$$
\log \pi_\theta(y \mid x) = \sum_{t=1}^{n} \log \pi_\theta(y_t \mid x, y_{\lt t}) .
$$

- $\pi_{\text{ref}}$: a frozen copy of the model before training.
- $(x, y_c, y_r)$: a preference pair, with $y_c$ the chosen and $y_r$ the rejected response.
- $\sigma(z) = 1/(1+e^{-z})$: the logistic function. Two identities are used repeatedly:
  $1 - \sigma(z) = \sigma(-z)$ and $-\log\sigma(z) = \log(1 + e^{-z})$.

### 3.2 The Bradley-Terry model

The Bradley-Terry model is the standard way to turn pairwise comparisons into scores. Give
every item $i$ a positive strength $s_i$ and assume

$$
P(i \text{ beats } j) = \frac{s_i}{s_i + s_j} .
$$

Write the strength as $s = e^{r}$, with $r$ a real-valued score. Dividing numerator and
denominator by $e^{r_i}$:

$$
P(i \text{ beats } j) = \frac{e^{r_i}}{e^{r_i} + e^{r_j}} = \frac{1}{1 + e^{-(r_i - r_j)}} = \sigma(r_i - r_j) .
$$

So Bradley-Terry is logistic regression on a score difference. Only differences matter:
adding the same constant to every score changes nothing. For language models the "items"
are responses and the score is a reward $r(x, y)$:

$$
P(y_c \succ y_r \mid x) = \sigma\big(r(x, y_c) - r(x, y_r)\big) .
$$

### 3.3 The RLHF objective and its closed-form solution

Classical reinforcement learning from human feedback has two stages. First fit a reward
model $r_\phi$ by maximum likelihood under the Bradley-Terry formula above. Then train the
policy with reinforcement learning to maximise that reward while staying close to where it
started:

$$
\max_{\pi} \ \mathbb{E}_{y \sim \pi(\cdot \mid x)}\big[r(x, y)\big] - \beta \ \mathrm{KL}\big(\pi(\cdot \mid x) \parallel \pi_{\text{ref}}(\cdot \mid x)\big) .
$$

$\beta \gt 0$ is the price of moving away from the reference. This is the same kind of
penalty as the KL term of GRPO in lab 14.

For a fixed prompt this problem has an exact solution. Define

$$
\pi^\star(y \mid x) = \frac{1}{Z(x)} \pi_{\text{ref}}(y \mid x) \exp\big(r(x, y)/\beta\big), \qquad Z(x) = \sum_{y} \pi_{\text{ref}}(y \mid x) \exp\big(r(x, y)/\beta\big) .
$$

Then $r = \beta \log \pi^\star - \beta \log \pi_{\text{ref}} + \beta \log Z$, and substituting
this into the objective gives

$$
\begin{aligned}
\mathbb{E}_{\pi}[r] - \beta \ \mathbb{E}_{\pi}\Big[\log \frac{\pi}{\pi_{\text{ref}}}\Big]
&= \beta \ \mathbb{E}_{\pi}\Big[\log \frac{\pi^\star}{\pi_{\text{ref}}} - \log \frac{\pi}{\pi_{\text{ref}}}\Big] + \beta \log Z \\
&= -\beta \ \mathrm{KL}(\pi \parallel \pi^\star) + \beta \log Z(x) .
\end{aligned}
$$

$Z(x)$ does not depend on $\pi$ and a KL divergence is zero only when its two arguments
are equal, so the maximiser is $\pi = \pi^\star$: the reference distribution, reweighted by
$e^{r/\beta}$. A large $\beta$ flattens that weight (stay near the reference); a small
$\beta$ sharpens it (follow the reward).

### 3.4 The DPO step: solve for the reward instead

Read the solution backwards. Any policy $\pi$ is the optimum of the RLHF objective for the
reward

$$
r(x, y) = \beta \log \frac{\pi(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x) .
$$

Insert this reward into the Bradley-Terry probability. The term $\beta \log Z(x)$ depends
only on the prompt, is the same for both responses, and cancels in the difference:

$$
P(y_c \succ y_r \mid x) = \sigma\Big(\beta \log \frac{\pi(y_c \mid x)}{\pi_{\text{ref}}(y_c \mid x)} - \beta \log \frac{\pi(y_r \mid x)}{\pi_{\text{ref}}(y_r \mid x)}\Big) = \sigma(\beta \delta)
$$

with

$$
\delta = \big[\log \pi(y_c) - \log \pi_{\text{ref}}(y_c)\big] - \big[\log \pi(y_r) - \log \pi_{\text{ref}}(y_r)\big] .
$$

The cancellation matters: $Z(x)$ is a sum over all possible responses and could never be
computed. Maximum likelihood on the observed preferences is then the **DPO loss**

$$
L_{\text{DPO}} = -\log \sigma(\beta \delta) = \log\big(1 + e^{-\beta\delta}\big) .
$$

The two stages of RLHF, a reward model and an RL loop, have become one supervised loss on
the policy itself. The policy is its own reward model, which is the claim in the title of
the DPO paper. The quantity

$$
\hat r(x, y) = \beta \log \frac{\pi(y \mid x)}{\pi_{\text{ref}}(y \mid x)}
$$

is called the **implicit reward**. It explains the names of the metrics that `DPOTrainer`
logs: `rewards/chosen` and `rewards/rejected` are $\hat r$ for the two responses,
`rewards/margin` is their difference $\beta\delta$, and `rewards/accuracy` is the share of
pairs with a margin above zero.

**Worked example** (the numbers of the notebook's assert). Take $\log\pi(y_c) = -5$,
$\log\pi(y_r) = -9$, $\log\pi_{\text{ref}}(y_c) = -6$, $\log\pi_{\text{ref}}(y_r) = -7$ and
$\beta = 0.1$:

$$
\delta = (-5 + 6) - (-9 + 7) = 1 + 2 = 3, \qquad L = \log\big(1 + e^{-0.3}\big) = 0.554 .
$$

The chosen response gained 1 nat relative to the reference and the rejected one lost 2.
The Bradley-Terry probability that this model prefers the chosen answer is
$\sigma(0.3) = 0.574$.

### 3.5 Reading the loss: start value, gradient and the role of beta

![Left panel: the DPO loss as a function of delta for beta 0.05, 0.1 and 0.5; all three curves pass through ln 2 at delta zero. Right panel: the size of the gradient with respect to delta, a falling sigmoid whose height is beta](figures/dpo_loss_margin.png)

*The DPO loss of one pair and the size of its gradient, as functions of $\delta$, for three values of $\beta$.*

**The start value.** With LoRA the trained model equals the reference at step 0 (the
adapters start as an exact zero change), so $\delta = 0$ for every pair and
$L = \log 2 \approx 0.693$ regardless of the data. This is a wiring check: the notebook
asserts it for the first training loss and the first held-out loss. The same fact makes
the accuracy at step 0 meaningless, because every margin is zero up to rounding and the
metric counts margins strictly above zero.

**The gradient.** Differentiating with respect to $\delta$:

$$
\frac{\partial L}{\partial \delta} = -\beta \ \sigma(-\beta\delta) = -\frac{\beta}{1 + e^{\beta\delta}} .
$$

By the chain rule the parameter gradient is this scalar times
$\nabla_\theta \log\pi_\theta(y_c) - \nabla_\theta \log\pi_\theta(y_r)$: raise the chosen
response, lower the rejected one, with a weight that depends on how wrong the pair
currently is. A pair the model already ranks correctly by a wide margin has a weight near
zero and is left alone; a pair it ranks wrongly has a weight near $\beta$.

**What beta does.** $\beta$ appears twice in that weight, and the two effects are worth
separating:

- It sets **where the loss is satisfied**. The loss of a pair falls below a level
  $\ell$ when $\delta \gt -\log(e^{\ell} - 1)/\beta$. For $\ell = 0.1$ that is
  $\delta \gt 2.25/\beta$: 45 nats for $\beta = 0.05$, 22.5 for $\beta = 0.1$, 4.5 for
  $\beta = 0.5$ (exercise 1 of the notebook). A large $\beta$ is content with a small
  $\delta$, so the policy stops close to the reference. That is the sense in which
  **larger $\beta$ is more conservative**, consistent with $\beta$ being the KL price in
  the RLHF objective of section 3.3.
- It sets **the initial slope**. At $\delta = 0$ the gradient size is $\beta/2$, so a
  larger $\beta$ pushes harder at the very start and then switches off sooner. The right
  panel of the figure shows both: the tall narrow curve is the large $\beta$.

**What the loss cannot see.** $L$ depends on the four log-probabilities only through
$\delta$. Shifting $\log\pi(y_c)$ and $\log\pi(y_r)$ by the same amount leaves it
unchanged, which the notebook checks with $(-5, -9)$ against $(-25, -29)$. So the loss is
equally happy if the model makes *both* responses less likely, as long as the rejected one
falls faster. This is why the notebook plots the change of each log-probability separately
and recomputes both on the same held-out pairs before and after training.

### 3.6 What the pairs teach, and what they do not

The gradient direction is $\nabla\log\pi(y_c) - \nabla\log\pi(y_r)$. Whatever the two
responses have in common contributes to both terms with opposite signs and largely
cancels; what differs between them is what gets learned. In the notebook both responses
contain the correct number, so nothing in the loss rewards arithmetic. That is why the
evaluation there reports four numbers, including two the pairs did not target: whether the
right result still appears, and the reply length on questions of a kind that is not in the
preference data.

### 3.7 Label smoothing

Human preference data contains mislabelled pairs. Suppose a fraction $s$ of the labels is
flipped. Maximum likelihood under that assumption gives the smoothed loss that
`DPOTrainingConfig(label_smoothing=s)` refers to (exercise 2):

$$
L_s = -(1 - s)\log\sigma(\beta\delta) - s \log\sigma(-\beta\delta) .
$$

Write $u = \beta\delta$. Using $\tfrac{d}{du}\log\sigma(u) = \sigma(-u)$,

$$
\frac{dL_s}{du} = -(1-s)\sigma(-u) + s \ \sigma(u) = \sigma(u) - (1 - s) ,
$$

which is zero at $\sigma(u) = 1 - s$, that is

$$
\delta^\star = \frac{1}{\beta}\log\frac{1-s}{s} .
$$

For $s = 0.1$ and $\beta = 0.1$: $\delta^\star = \log(9)/0.1 = 22.0$ nats, and the loss at
the minimum is the binary entropy of $s$, $0.325$. Without smoothing the loss decreases for
ever as $\delta$ grows; with smoothing it has a minimum and then rises, so the model is
told to be confident at the level $1 - s$ and no more.

![The smoothed DPO loss for beta 0.1 and smoothing 0, 0.1 and 0.2; the unsmoothed curve decays to zero, the smoothed ones have minima at delta 22.0 and 13.9 and rise afterwards](figures/dpo_label_smoothing.png)

*Label smoothing puts a minimum in the loss at $\delta^\star = \log((1-s)/s)/\beta$.*

**In the notebook:** "The DPO loss by hand" (the function `dpo_loss`, the two-panel plot
and the two asserts), "DPO with Tunix" (the metrics table and the $\ln 2$ assert),
"Checking the trainer against the by-hand formula", and exercises 1 and 2.

---

## 4. The response log-probability and the data path

Everything in DPO is built from one number per response, $\log\pi(y \mid x)$.

```mermaid
flowchart TD
    B["Batch of strings: prompts, chosen_responses, rejected_responses"] --> TOK["Tokenise as given; prompt padded on the left, responses on the right"]
    TOK --> C1["prompt + chosen"]
    TOK --> C2["prompt + rejected"]
    C1 --> PI["Trained model (base + LoRA)"]
    C2 --> PI
    C1 --> REF["Reference model (frozen base)"]
    C2 --> REF
    PI --> LP["log pi(y_c), log pi(y_r)"]
    REF --> LR["log pi_ref(y_c), log pi_ref(y_r)"]
    LP --> DEL["delta"]
    LR --> DEL
    DEL --> LOSS["loss = -log sigmoid(beta * delta)"]
    LOSS --> GR["Gradient reaches the LoRA parameters only"]
```

**The shift.** A causal language model's logits at position $t$ are a prediction for the
token at position $t + 1$. If the prompt has $P$ positions and the response $R$, the
concatenated sequence has $P + R$ positions, and the predictions for the $R$ response
tokens sit at positions $P - 1, \dots, P + R - 2$ (counting from zero). With negative
indices that is the slice `logits[:, -R-1:-1]`, which is what the notebook's
`response_logprobs` takes before applying `log_softmax` and picking the log-probability of
each actual response token.

**Padding sides.** Prompts are padded on the left and responses on the right. The reason
is geometric: after concatenation the real tokens of a row form one contiguous run,
`[pad, pad, prompt..., response..., pad]`, so the last prompt token is always directly
followed by the first response token. The response mask then removes the padded positions
from the sum. In Tunix 0.1.8 that mask is "token is not the pad token", and Qwen's pad
token is `<|endoftext|>`, so that token must not be used as the terminator of a response;
the notebook ends responses with `<|im_end|>`.

**Truncation.** A sequence longer than its limit is cut silently and the cut keeps the
first tokens. For a chat-templated prompt the first tokens are the system message; the
question and the marker that hands the turn to the assistant are at the end and are what
gets lost. The notebook demonstrates this with a limit of 16 and measures both limits from
the data instead of guessing them.

**Two things the trainer does not add.** The strings are tokenised as given. The chat
template must already be applied to the prompt, and each response must end with the
end-of-turn token. Without the latter the chosen response `42` teaches the model to begin
with `42` but says nothing about stopping there.

**Length.** $\log\pi(y \mid x)$ is a sum of $n$ negative numbers. If an average token costs
$1.5$ nats, a 2-token answer scores about $-3$ and a 20-token answer about $-30$, even if
the long one is the more natural reply. Raw log-probabilities of responses of different
lengths are therefore not comparable. DPO never compares them directly: each response is
measured against the reference model's log-probability *of the same response*, so the
length-dependent part appears in both terms of each bracket of $\delta$ and drops out.
ORPO has no reference, so it has to deal with length differently (section 5).

**In the notebook:** "The task: answer, do not chat", "Data for the trainer" (including
the `process_dpo_record` demonstration with a limit of 16) and "The response
log-probability".

---

## 5. ORPO: preference optimization without a reference model

DPO holds two models in memory and runs both on every batch. ORPO removes the reference
and needs a replacement for the two jobs the reference did: anchoring the model, and
cancelling the length effect.

**Length.** ORPO works with a length-normalised likelihood. In the ORPO paper the
log-likelihood of a response is the average of its token log-probabilities, so

$$
p(y) = \exp\Big(\frac{1}{\lvert y \rvert}\sum_{t} \log\pi_\theta(y_t \mid x, y_{\lt t})\Big) ,
$$

the geometric mean of the token probabilities, a number in $(0, 1)$ that does not shrink
with length. The notebook calls it the per-token average probability of the response.

**Odds.** The odds of an event of probability $p$ are

$$
\mathrm{odds}(p) = \frac{p}{1 - p} ,
$$

"how many times more likely than not". The odds ratio of the two responses is
$\mathrm{OR} = \mathrm{odds}(p_c)/\mathrm{odds}(p_r)$ and its logarithm is a difference of
log-odds (logits):

$$
\log \mathrm{OR} = \log\frac{p_c}{1 - p_c} - \log\frac{p_r}{1 - p_r} = \log\frac{p_c}{p_r} + \log\frac{1 - p_r}{1 - p_c} .
$$

The first part is the plain log-probability ratio; the second grows without bound as
$p_c \to 1$, so the log-odds ratio keeps separating two responses even when both are
likely.

**The loss.**

$$
L_{\text{ORPO}} = \underbrace{-\frac{1}{\lvert y_c \rvert}\log\pi_\theta(y_c \mid x)}_{L_{\text{SFT}}} + \lambda \cdot \underbrace{\big(-\log\sigma(\log\mathrm{OR})\big)}_{L_{\text{OR}}} .
$$

$L_{\text{SFT}}$ is ordinary supervised fine-tuning on the chosen response and equals
$-\log p_c$. It is the anchor: it ties the model to real text, which is the role the KL to
the reference played in DPO. $L_{\text{OR}}$ has the same logistic form as the DPO loss
with $\beta\delta$ replaced by $\log\mathrm{OR}$; it is $\log 2$ when $p_c = p_r$ and falls
towards zero as the chosen response becomes the more likely one. $\lambda$
(`lambda_orpo`, 0.1 in the notebook) weights the preference term.

**Worked example.** With $p_c = 0.6$ and $p_r = 0.3$: the odds are $1.5$ and $0.429$,
$\mathrm{OR} = 3.5$, $\log\mathrm{OR} = 1.253$, $\sigma(1.253) = 3.5/4.5 = 0.778$ and
$L_{\text{OR}} = 0.251$. The supervised term is $-\log 0.6 = 0.511$, so with
$\lambda = 0.1$ the loss is $0.511 + 0.025 = 0.536$. The supervised term dominates, which
is why the ORPO loss does **not** start at $\log 2$; the notebook asserts that too.

![Left panel: log p and log-odds of p against p; the log-odds curve diverges upward as p approaches 1 while log p approaches zero. Right panel: the ORPO preference term against the chosen probability for three values of the rejected probability; each curve crosses ln 2 where the two probabilities are equal](figures/orpo_odds_ratio.png)

*Left: log-odds against log-probability. Right: the preference term of ORPO as a function of $p_c$ for three fixed values of $p_r$.*

**Consequences for reading the metrics.** ORPO's "accuracy" compares the per-token average
log-probabilities of the two responses with no reference involved. It is a different
quantity from DPO's accuracy, which compares gains over the reference, and the two do not
belong on one axis. For the same reason the ORPO loss and the DPO loss are not comparable
numbers; compare the two methods on generated text, as the notebook does.

**In the notebook:** "ORPO: no reference model" and "What changed in the text".

---

## 6. Knowledge distillation

### 6.1 Soft targets

Ordinary language-model training shows the student one right answer per position: a
one-hot target. A trained teacher knows more than that. At each position it has a whole
distribution over the vocabulary, and the relative probabilities of the tokens it did
*not* pick carry information: which alternatives are plausible, which are absurd. A
one-hot target carries at most $\log V$ nats per position and no information about
alternatives; a full distribution has $V - 1$ free numbers. **Logit distillation** trains
the student to reproduce the teacher's distribution, position by position. That requires
the two models to share a vocabulary, since the distributions are matched index by index.

### 6.2 Temperature

A softmax with temperature $T$ divides the logits $z$ by $T$ first:

$$
p^{T}_i = \frac{\exp(z_i/T)}{\sum_j \exp(z_j/T)} .
$$

$T = 1$ is the ordinary softmax, $T \to \infty$ tends to the uniform distribution and
$T \to 0$ to a one-hot on the largest logit. The ranking of the tokens never changes; the
contrast does.

**Worked example.** Teacher logits $(3, 1, 0)$:

| $T$ | $p^T$ |
|---|---|
| 1 | $(0.844, 0.114, 0.042)$ |
| 2 | $(0.629, 0.231, 0.140)$ |
| 4 | $(0.481, 0.292, 0.227)$ |

At $T = 1$ the third token contributes almost nothing to any loss. At $T = 2$ it is a
visible part of the target, so the student receives a gradient about it.

### 6.3 The gradient of the soft term and the factor T squared

Let $v$ be the teacher's logits and $z$ the student's, with softened distributions
$p = \mathrm{softmax}(v/T)$ and $q = \mathrm{softmax}(z/T)$. The soft term is

$$
\mathrm{KL}(p \parallel q) = \sum_i p_i \log p_i - \sum_i p_i \log q_i .
$$

Only the second sum depends on the student. With $\log q_i = z_i/T - \log\sum_j e^{z_j/T}$
and $\sum_i p_i = 1$,

$$
\frac{\partial}{\partial z_k}\mathrm{KL}(p \parallel q) = -\frac{p_k}{T} + \frac{q_k}{T} = \frac{1}{T}\big(q_k - p_k\big) .
$$

This is the familiar "prediction minus target" of a cross-entropy, with a factor $1/T$
from the chain rule. There is a second, hidden factor. For large $T$ expand the
exponentials to first order, $e^{z_i/T} \approx 1 + z_i/T$. With $N$ tokens and logits that
are centred (a softmax ignores a constant shift, so this loses nothing),

$$
q_k \approx \frac{1 + z_k/T}{N}, \qquad p_k \approx \frac{1 + v_k/T}{N}, \qquad \frac{\partial\mathrm{KL}}{\partial z_k} \approx \frac{1}{N T^2}\big(z_k - v_k\big) .
$$

The gradient of the soft term shrinks as $1/T^2$: one factor from the chain rule, one
because the softened distributions themselves get closer. Multiplying the term by $T^2$
cancels that, so the balance between the soft and the hard term stays roughly the same
when you change the temperature. The same expansion shows what distillation becomes at
high temperature: matching the logits themselves, in the squared-error sense.

![Left panel: grouped bars of the softmax of eight toy logits at temperatures 1, 2 and 4; the top token falls from 0.75 to 0.29 while the tail grows. Right panel: on log-log axes the gradient norm of the KL term falls with slope one over T squared, and stays roughly flat once multiplied by T squared](figures/distillation_temperature.png)

*Left: temperature flattens a distribution without changing its ranking. Right: the gradient of the soft term with respect to the student logits, on toy random logits, with and without the factor $T^2$.*

### 6.4 The mixed loss and alpha

The loss the notebook writes by hand, and checks against `LogitStrategy.compute_loss` on
random logits, is

$$
L = \alpha \cdot T^2 \cdot \mathrm{KL}\big(p^{T}_{\text{teacher}} \parallel p^{T}_{\text{student}}\big) + (1 - \alpha)\cdot \mathrm{CE}\big(\text{labels}, p_{\text{student}}\big) .
$$

The cross-entropy term uses the ordinary softmax ($T = 1$) and the hard labels; both terms
are averaged over positions. $\alpha$ balances the two: $\alpha = 0$ is plain supervised
training on the labels, $\alpha = 1$ is pure imitation of the teacher.

**Worked example.** Teacher logits $(3, 1, 0)$, student logits $(2, 2, 0)$, label = token
1, $T = 2$, $\alpha = 0.5$. The softened distributions are $p = (0.629, 0.231, 0.140)$ and
$q = (0.422, 0.422, 0.155)$, so

$$
\mathrm{KL}(p \parallel q) = 0.629\log\frac{0.629}{0.422} + 0.231\log\frac{0.231}{0.422} + 0.140\log\frac{0.140}{0.155} = 0.250 - 0.139 - 0.014 = 0.096 .
$$

The student's ordinary softmax gives token 1 a probability of $0.468$, so
$\mathrm{CE} = -\log 0.468 = 0.759$. The loss is
$0.5 \cdot 4 \cdot 0.096 + 0.5 \cdot 0.759 = 0.193 + 0.379 = 0.572$.

Two properties of this loss are needed to read the notebook's curves:

- **Its value depends on $\alpha$ and $T$.** Training losses of runs with different
  $\alpha$ or temperature are different quantities and cannot be compared. In Tunix 0.1.8
  the training `loss` in the history is this mixed loss, while the evaluation `loss` is the
  hard cross-entropy only, for any $\alpha$; that one is comparable across students.
- **A perfect copy scores zero on the soft term.** The notebook asserts that the loss of
  the teacher against itself with $\alpha = 1$ is zero.

In the notebook the training text is written by the teacher itself, by greedy decoding.
On the answer positions the hard label is then the teacher's most likely token, and the
soft target is the full distribution around it. The comparison of `alpha = 0.0` with
`alpha = 0.5` isolates exactly the extra information in that distribution.

### 6.5 The direction of the KL divergence

The KL divergence is not symmetric. Distillation uses the **forward** direction, teacher
first:

$$
\mathrm{KL}(p \parallel q) = \sum_i p_i \log\frac{p_i}{q_i} = \underbrace{-\sum_i p_i\log q_i}_{\text{cross-entropy } H(p, q)} - \underbrace{\Big(-\sum_i p_i \log p_i\Big)}_{\text{entropy } H(p)} .
$$

The teacher's entropy is a constant for the student, so minimising the forward KL is the
same as minimising a cross-entropy with soft targets: an expectation under the *teacher's*
distribution, which is fixed and needs no sampling from the student. The forward direction
punishes the student wherever the teacher has mass and the student does not
($p_i \gt 0$, $q_i \to 0$ makes the term blow up), so a student that cannot match the
teacher exactly spreads out to cover everything the teacher considers possible.

The **reverse** direction, $\mathrm{KL}(q \parallel p)$, is an expectation under the
student. It punishes mass where the teacher has none and is indifferent to teacher modes
the student ignores, so a limited student concentrates on one mode. This is the direction
of the KL penalty in RL methods such as GRPO, where the expectation is taken over what the
policy itself generates.

In the worked example above, $\mathrm{KL}(p \parallel q) = 0.096$ and
$\mathrm{KL}(q \parallel p) = 0.102$: close here, but different numbers.

![Two panels with the same two-peaked teacher density in grey. Left: the single Gaussian that minimises KL teacher to student is wide and centred between the peaks. Right: the single Gaussian that minimises KL student to teacher sits on one peak and ignores the other](figures/kl_direction.png)

*A toy case that makes the difference visible: a student restricted to one Gaussian, fitted to a two-mode teacher under each direction of the KL.*

### 6.6 Top-k distillation

With a vocabulary of 151,936 tokens almost all of the teacher's distribution is a long
tail of tiny probabilities, which is mostly noise. `LogitStrategy(distill_top_k=k)`
restricts the soft term to the teacher's $k$ most likely tokens: both distributions are
renormalised over that set before the KL is computed.

Continuing the worked example with $k = 2$: the teacher's top two tokens are tokens 1 and
2. Renormalised, the teacher is $(0.731, 0.269)$ and the student $(0.5, 0.5)$, and the KL
between them is $0.111$. This is a KL between a *different* pair of distributions than the
full one ($0.096$), so the values for different $k$ are not ordered; the notebook's
exercise 3 says the same about its three measurements. What changes is what the soft term
is blind to: with top-k it ignores everything the student does outside the teacher's top
$k$, and the hard cross-entropy term is what keeps the rest of the vocabulary down.

**In the notebook:** "Distillation" (the temperature plot on a real next-token
distribution), "The loss by hand" (`distillation_loss` against
`LogitStrategy.compute_loss`), "Training two students" and exercises 3 and 5.

---

## 7. A student made from the teacher

The student must share the teacher's vocabulary. The simplest student that does is the
teacher's own architecture with fewer transformer blocks:
`dataclasses.replace(teacher_model.config, num_layers=k)`.

**Initialisation.** A student with random weights would have to learn language from a few
hundred steps. Instead the notebook copies the teacher's embedding, its final norm, and
$k$ evenly spaced layers. The layer indices come from
`np.linspace(0, teacher_layers - 1, STUDENT_LAYERS).round()`. Qwen2.5-0.5B has 24 layers,
so for 6 student layers:

$$
\text{linspace}(0, 23, 6) = (0, 4.6, 9.2, 13.8, 18.4, 23) \ \rightarrow\ (0, 5, 9, 14, 18, 23) .
$$

The first and last layers are always kept: the first reads the embeddings and the last
feeds the final norm and the output projection. The copy works because of the residual
structure of a transformer: every block reads from and adds to the same residual stream,
so removing blocks leaves the remaining ones with inputs in a familiar representation,
though no longer the exact ones they were trained on. The student starts degraded, not
random, and distillation repairs the gaps. DistilBERT was initialised the same way.

**Why the parameter count does not fall with the layer count.** The embedding table has
`vocab_size × embed_dim` entries. With the 151,936-token vocabulary and an embedding
width of 896 that is $151{,}936 \times 896 = 136{,}134{,}656$ parameters, shared between
the input lookup and the output projection, and it is the same in teacher and student. A
student with a quarter of the layers therefore has much more than a quarter of the
parameters; the notebook prints the exact counts. The compute saving is closer to the
layer ratio, because looking up an embedding row costs almost nothing, while every
transformer block is paid in full at every position.

**Copying by reference.** `nnx.update(student.embedder, nnx.state(teacher.embedder))`
makes the student's variables hold the teacher's arrays, not copies of them. That is safe
because JAX arrays are immutable: an optimizer step builds a new array for the student and
cannot modify the teacher's. The notebook asserts that a teacher kernel is bit-identical
before and after both trainings.

**In the notebook:** "A student made from the teacher" and "The corpus: what the teacher
says".

---

## 8. The padding problem

`LogitStrategy` in Tunix 0.1.8 has no padding mask: every term is a plain mean over all
positions it is given. Sequences in a batch have different lengths, so some positions are
padding, and an unmasked mean would train the student to imitate whatever the teacher
outputs after the end of the text.

The notebook solves this inside the three functions it passes to the strategy. At a
padded position:

- both forward functions return **all-zero logits**. Then
  $\mathrm{softmax}(0/T)$ is the uniform distribution for teacher and student alike, and
  the KL between two identical distributions is exactly $0$;
- the label vector is **all zeros** instead of one-hot, so
  $\mathrm{CE} = -\sum_i 0 \cdot \log q_i = 0$.

The replaced logits are constants, so no gradient flows through padded positions either.
The same functions apply the one-position shift of section 4: logits at $t$ are paired
with the token at $t + 1$, and a position counts as real when the token it *predicts* is
real (`input_mask[:, 1:]`).

What remains is a scale. The padded positions add zero to the sum but still count in the
denominator. If $\rho$ is the share of real positions,

$$
L_{\text{reported}} = \frac{1}{B \cdot L}\sum_{\text{real}} \ell_{b,t} = \rho \cdot \underbrace{\frac{1}{\rho B L}\sum_{\text{real}} \ell_{b,t}}_{\text{per-token loss}} .
$$

**Worked example.** A batch with 10 positions of which 4 are real, each with a
cross-entropy of $2.0$: the per-token loss is $2.0$ and the reported loss is
$0.4 \times 2.0 = 0.8$. The notebook verifies this relation on its own run: the trainer's
last held-out loss divided by the share of real tokens matches the per-token cross-entropy
that `token_statistics` measures directly.

Two side effects are worth knowing. The gradient is scaled by the same $\rho$, so a batch
with more padding takes a smaller step; with batches of similar composition this acts as a
slightly lower learning rate. And reported losses of runs with different padding shares
are not comparable until divided by $\rho$.

**Memory.** The labels are one-hot vectors, not token ids, so they have the shape of the
logits: `[batch, length, vocabulary]`. With batch 8, 50 positions and 151,936 tokens,
one such `float32` array is $8 \times 50 \times 151{,}936 \times 4$ bytes, about 243 MB,
and the teacher logits, the student logits, the labels and their softmaxes are alive at
the same time. Sequence length and batch size are the levers.

```mermaid
flowchart LR
    X["TrainingInput: input_tokens, input_mask"] --> TF["teacher_forward_fn (not trained)"]
    X --> SF["student_forward_fn (all Param trained)"]
    X --> LF["labels_fn: one-hot of token t+1"]
    TF --> Z1["teacher logits, zero at padding"]
    SF --> Z2["student logits, zero at padding"]
    LF --> Y["labels, all-zero at padding"]
    Z1 --> KL["T^2 * KL(teacher^T || student^T)"]
    Z2 --> KL
    Z2 --> CE["CE(labels, student)"]
    Y --> CE
    KL --> MIX["alpha * soft + (1 - alpha) * hard, mean over all positions"]
    CE --> MIX
```

**In the notebook:** "Forward functions, and the padding problem" (`forward_logits`,
`next_token_labels`, `token_statistics`), "Curves" (the assert that connects the two
scales) and "Results".

---

## 9. How it maps to PyTorch / Keras

| Concept | This lab (JAX, Flax NNX, Tunix 0.1.8) | PyTorch / Keras habit |
|---|---|---|
| DPO loss from four log-probabilities | `np.logaddexp(0.0, -beta * delta)` by hand; `tunix.DPOTrainer` | `-F.logsigmoid(beta * delta)`; a DPO trainer from a library such as TRL |
| Frozen reference | `ref_model=base_model`; the trained model is LoRA on the same base | a second copy of the model in `eval()` under `torch.no_grad()` |
| Response log-probability | `jax.nn.log_softmax` + `jnp.take_along_axis`, masked sum | `F.log_softmax` + `torch.gather`, masked sum |
| Soft term | by hand: `exp(teacher_soft) * (teacher_soft - student_soft)` summed over the vocabulary | `F.kl_div(student_log_soft, teacher_soft, reduction="batchmean") * T**2`; `keras.losses.KLDivergence` |
| Loss definition for distillation | a `LogitStrategy` with three functions; `with_loss_fn` is not supported by `DistillationTrainer` | a custom `train_step` or training loop |
| Copying teacher layers into a student | `nnx.update(student_layer, nnx.state(teacher_layer))`, sharing immutable arrays | `student_layer.load_state_dict(teacher_layer.state_dict())`, which copies; sharing tensors directly would need `clone()` |
| Precision for full fine-tuning | `load_dtype="float32"` | the same concern with `torch.bfloat16` weights |
| Padding in the loss | zeroed logits and labels, because the strategy has no mask | `ignore_index=-100` in `F.cross_entropy`, or an explicit mask |
| Hard labels | one-hot `[B, L, V]` arrays | integer class ids |

The `F.kl_div` row hides a classic mistake that also exists here in another form: that
function expects **log-probabilities for the student and probabilities for the teacher**,
in that argument order. Swapping them, or passing probabilities twice, runs without an
error and optimises something else.

---

## 10. Common misunderstandings

- **"DPO makes the chosen answer more likely."** It makes the *gap* larger. The loss sees
  only $\delta$ and is satisfied by lowering both log-probabilities with the rejected one
  falling faster. Check each side separately.
- **"A smaller $\beta$ is gentler."** The opposite: a small $\beta$ needs a large $\delta$
  before the loss is satisfied, and the only way to produce it is to move far from the
  reference. Larger is more conservative.
- **"The loss should start high and fall."** A DPO loss starts at exactly $\log 2$ when
  the trained model equals the reference. Any other first value means a wiring problem. An
  ORPO loss does not start there, because most of it is a cross-entropy.
- **"`rewards/*` are rewards from a reward function."** There is no reward function. They
  are implicit rewards, $\beta$ times a log-ratio between the trained model and the
  reference.
- **"`perplexity` tells me how good the DPO model is."** The trainer inherits that metric
  from `PeftTrainer`; it is $\exp(\text{loss})$, which has no meaning for a logistic loss
  on a margin.
- **"The response with the higher log-probability is the one the model prefers."** Not
  across different lengths. A log-probability is a sum over tokens.
- **"ORPO accuracy and DPO accuracy measure the same thing."** One compares
  length-normalised log-probabilities of the two responses, the other compares gains over
  a reference.
- **"Preference pairs teach the model to be right."** They teach whatever distinguishes
  chosen from rejected. If both are correct, correctness is not trained and can degrade;
  if chosen answers are also the correct ones, style and correctness are trained together
  and cannot be told apart afterwards.
- **"Temperature in distillation is the sampling temperature."** It is only applied inside
  the loss, to both models. The student is used at $T = 1$ afterwards.
- **"$T^2$ is a tuning constant."** It compensates for the $1/T^2$ decay of the soft
  gradient, so that changing $T$ does not silently change the balance set by $\alpha$.
- **"The KL is a distance, so the order of its arguments does not matter."** The forward
  and reverse directions have different minimisers when the student cannot match the
  teacher exactly.
- **"A student with a quarter of the layers is a quarter of the size."** The embedding
  table does not shrink.
- **"Zeroing the padded positions makes the loss a per-token loss."** It removes their
  contribution but not their count; the reported value is the per-token loss times the
  share of real positions.
- **"Any teacher can be distilled into any student this way."** Logit distillation matches
  distributions index by index, so both models need the same vocabulary.

---

## References

From the notebook:

- [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290): Rafailov et al., DPO.
- [ORPO: Monolithic Preference Optimization without Reference Model](https://arxiv.org/abs/2403.07691): Hong et al.
- [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531): Hinton et al., temperature and soft targets.
- [DistilBERT, a distilled version of BERT](https://arxiv.org/abs/1910.01108): Sanh et al., a student initialised from the teacher's layers.
- [Tunix on GitHub](https://github.com/google/tunix) and the [Tunix documentation](https://tunix.readthedocs.io/en/latest/): `DPOTrainer`, `DistillationTrainer`.
- [Qwix on GitHub](https://github.com/google/qwix): LoRA.
- [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct): the model card.

Added for this document:

- [Deep Reinforcement Learning from Human Preferences](https://arxiv.org/abs/1706.03741): Christiano et al., learning a reward model from pairwise comparisons with the Bradley-Terry likelihood.
- [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155): Ouyang et al., the two-stage RLHF pipeline that DPO replaces.
- [Rethinking the Inception Architecture for Computer Vision](https://arxiv.org/abs/1512.00567): Szegedy et al., the origin of label smoothing.
- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685): Hu et al., the adapters whose zero initialisation makes the first DPO loss equal $\ln 2$.
