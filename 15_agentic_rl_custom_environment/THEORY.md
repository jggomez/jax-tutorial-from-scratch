# 15 · Agentic RL with a custom environment — Theory

This is the companion to the notebook
[`15_agentic_rl_custom_environment.ipynb`](15_agentic_rl_custom_environment.ipynb). The
notebook writes an environment, an agent and a tool, and trains with Tunix's
`AgenticGRPOLearner`. This document develops the theory behind it: episodes as a decision
process, returns, how GRPO carries over from answers to episodes, the token budget, and tool
use. It builds on [the theory of lab 14](../14_grpo_reward_functions/THEORY.md) (policy
gradient, group advantages, clipped objective, KL term) and does not repeat it. Statements
about Tunix 0.1.8 repeat what the notebook's source says and checks.

## What this document covers

- A multi-turn conversation as a Markov decision process: state, action, observation,
  reward, trajectory, return.
- The policy gradient for trajectories, and why the environment needs no gradient.
- The guessing game: what an optimal player does and what the reward pays for.
- Why environments are tested with scripted policies before a model is involved.
- How an episode becomes one training sequence, and the episode token budget.
- GRPO over groups of episodes.
- Tool use as an extension of the action space.

## 1. From one answer to an episode

### The decision process

Lab 14 was a one-step problem: prompt in, completion out, reward. An interactive task has a
loop, and the standard model for it is the **Markov decision process** (MDP):

| Symbol | Name | In an LLM episode |
|---|---|---|
| $s_k$ | state | everything the model can see before turn $k$: system prompt, first user message, all earlier turns and replies |
| $a_k$ | action | the text the model writes at turn $k$ (a sequence of tokens up to the end-of-turn token) |
| $o_k$ | observation | the environment's reply to $a_k$ |
| $r_k$ | reward | the number the environment attaches to that step |
| $P$ | dynamics | the rules of the environment: how $(o_k, r_k)$ and termination follow from the history and $a_k$ |
| $\pi_\theta(a_k \mid s_k)$ | policy | the language model |

The state grows by concatenation, $s_{k+1} = (s_k, a_k, o_k)$. An **episode** runs until
the environment says it is done or a limit stops it, and its record is the **trajectory**

$$\tau = (s_1, a_1, r_1, o_1, a_2, r_2, o_2, \dots, a_K, r_K)$$

Two remarks on the formalism.

*Hidden state.* The environment knows things the model does not: the secret number, the
price list. Strictly this is a partially observable MDP. Taking the **whole conversation**
as the state repairs the Markov property from the model's side: the history contains
everything the model will ever know, and a transformer conditions on all of it.

*Two time scales.* An action is one turn, but the model produces it token by token. The
probability of a turn is the product of its token probabilities,

$$\log \pi_\theta(a_k \mid s_k) = \sum_{t=1}^{|a_k|} \log \pi_\theta(a_{k,t} \mid s_k, a_{k,<t})$$

so everything from lab 14 about token log-probabilities still applies inside a turn.

### Return

The **return** is the sum of the rewards of an episode. From turn $k$ onwards, with a
discount factor $\gamma \in (0, 1]$:

$$G_k = \sum_{j=k}^{K} \gamma^{\,j-k}\, r_j \qquad R(\tau) = G_1 \text{ with } \gamma = 1$$

$G_k$ is the *reward-to-go*. Tunix stores it per step as `mc_return`, and the notebook
describes it as the sum of rewards from that step to the end (no discounting).
`trajectory.reward` is $R(\tau)$, the undiscounted sum over the whole episode.

Example, the notebook's binary search episode for secret 13 (guesses 10, 15, 12, 13): the
step rewards are $(0, 0, 0, 1.2)$, so $G_k = 1.2$ at every step and $R(\tau) = 1.2$. An
episode with rewards $(0, -0.2, -0.1, 0, 0, 1.0)$ has
$G = (0.7, 0.7, 0.9, 1.0, 1.0, 1.0)$: the penalties are in the future of turns 1 and 2 and
in the past of turns 4 to 6.

![Two panels with step rewards as bars and reward-to-go as a line: a binary search episode that wins on turn 4 with return 1.2, and a sloppy episode with two penalties that wins on turn 6 with return 0.7](figures/episode_returns.png)

*Step rewards and reward-to-go for two episodes of the guessing game with secret 13. The episode return is the first point of the line.*

### The policy gradient for trajectories

The probability of a trajectory factorises into policy terms and environment terms:

$$p_\theta(\tau) = \prod_{k=1}^{K} \pi_\theta(a_k \mid s_k)\; P(o_k, r_k \mid s_k, a_k)$$

Take the log and differentiate. The environment terms do not contain $\theta$, so they
vanish:

$$\nabla_\theta \log p_\theta(\tau) = \sum_{k=1}^{K} \nabla_\theta \log \pi_\theta(a_k \mid s_k)$$

With the log-derivative trick of lab 14, applied to $J(\theta) = \mathbb{E}_{\tau}[R(\tau)]$:

$$\nabla_\theta J = \mathbb{E}_{\tau \sim p_\theta} \Big[ R(\tau) \sum_{k=1}^{K} \nabla_\theta \log \pi_\theta(a_k \mid s_k) \Big]$$

This is the reason an environment can be arbitrary Python, a sandbox, or a remote API:
its rules are never differentiated and never even need to be known. Only the model's own
choices carry gradient.

Two refinements are standard. A turn cannot change rewards that were given before it, so
$R(\tau)$ may be replaced by $G_k$ for turn $k$ (lower variance, same expectation). And a
baseline may be subtracted. The notebook states what Tunix's learner does: **an episode gets
one number**, $R(\tau)$, and GRPO standardises it within the group of episodes that started
from the same task (section 6). Every turn of an episode therefore gets the same weight.
That is simple and needs no critic; the cost is coarse credit assignment, since a good
first guess in a lost episode is pushed down together with the bad later ones.

### Agent, environment, engine

```mermaid
sequenceDiagram
    participant E as Engine (TrajectoryCollectEngine)
    participant G as Agent (GuessAgent)
    participant M as model_call (LLM or scripted policy)
    participant V as Environment (GuessEnv)
    E->>V: reset
    V-->>E: first observation (the task row)
    E->>G: observation
    loop until done, max_steps or the token budget
        G-->>E: chat messages so far
        E->>M: messages
        M-->>E: reply text
        E->>G: update_from_model(reply)
        G-->>E: Action, for example guess 10
        E->>V: step(action)
        V-->>E: observation, reward, done, info
        E->>G: observation (becomes a user message)
    end
    E-->>E: trajectory with step rewards, mc_return and status
```

The split of responsibilities is the important design decision:

- The **agent** owns the conversation and the parsing. It decides what the model sees and
  how free text becomes a structured action. In the notebook, `GuessAgent.update_from_model`
  extracts the integer from `<guess>N</guess>` and returns `{"guess": N}` or `{"guess": None}`.
- The **environment** owns the rules and the reward. It receives a structured action, never
  raw text (unless the agent passes it on), and knows the hidden parts of the task.
- The **engine** runs the loop and does the bookkeeping. `AgenticGRPOLearner` adds the
  algorithm.

Keeping the parser out of the environment means the same environment works with another
model family or output format, and the same agent can be tested against another game.

**In the notebook:** "From one answer to an episode" (both comparison tables) and the code
of `GuessEnv` and `GuessAgent` in "The game".

## 2. The game and its reward

### What an optimal player does

The secret is one of $N = 20$ numbers and each wrong guess returns one bit: higher or
lower. A guess has three outcomes (correct, higher, lower), so with $k$ guesses a player can
separate at most $2^k - 1$ numbers: one at the root of a binary tree, two at the next level,
and so on. $2^4 - 1 = 15 < 20 \le 31 = 2^5 - 1$, so five guesses are necessary and
sufficient in the worst case, which fits in the six turns of the game. Guessing the middle
of the remaining range achieves it: a wrong middle guess leaves at most
$\lfloor n / 2 \rfloor$ of $n$ candidates, while a wrong guess at one end leaves $n - 1$.

### What the reward pays for

| Event | Reward |
|---|---|
| Correct guess on turn $t$ | $1.0 + 0.1\,(6 - t)$ |
| A guess the earlier hints already ruled out | $-0.1$ |
| A reply without a readable guess | $-0.2$ |
| Any other guess | $0$ |

A win on turn $t$ with no penalties returns $1.6 - 0.1\,t$: from 1.5 on the first turn to
1.0 on the last. The bonus plays the role that a discount factor $\gamma < 1$ plays in
textbook RL, making early success worth more than late success, written as an explicit
term because the return is not discounted.

Binary search finds 1 secret on turn 1, then 2, 4, 8, and the remaining 5 on turn 5. Its
mean number of turns is $(1 + 4 + 12 + 32 + 25) / 20 = 3.7$ and its mean return is
$1.6 - 0.37 = 1.23$. Since the return falls with every extra turn, a player maximises the
mean return by minimising the mean number of turns, and a tree that fills each level
completely before the next cannot be beaten; the notebook's exercise 2 confirms with a
recursion that binary search is optimal for this reward. For comparison, counting
$1, 2, 3, \dots$ wins only for secrets 1 to 6 and averages $7.5 / 20 = 0.375$, and a player
that never writes a readable guess collects $6 \times (-0.2) = -1.2$.

![Left: episode return for every secret from 1 to 20 for binary search, a player that moves one number at a time from 15, and a counting player, with the floor of -1.2 for a player with no readable guess. Right: candidates still possible in the worst case after each wrong guess, halving for middle guesses and decreasing by one for end guesses](figures/scripted_players.png)

*Left: returns that follow from the reward table for three deterministic players (computed by the figure script from the rules, not by a model). Right: why halving matters when only six turns are available.*

### Why the two penalties exist

They are partial credit below a win, for the reason given in lab 14: GRPO learns from
differences inside a group. Without the penalties every episode that does not win returns
0, whether the model played sensibly or wrote prose. With them the losing episodes are
ordered: all guesses useful (0) > some guesses wasted > unreadable replies (down to $-1.2$).
The ruled-out penalty also rewards the *mechanism* of the task, using the hints, before the
model is good enough to win often.

**In the notebook:** "The game" and its "Rewards" table; the right panel of the
scripted-players figure ("What the reward pays for"); exercises 2 and 3.

## 3. Testing without a model

An environment is a program, and its reward is a specification. Both can be wrong, and a
training run is the most expensive possible way to find out. The engine asks a `model_call`
function for the next reply, and nothing requires that function to be a model. A **scripted
policy** is a plain function from the chat messages to text. Running scripted policies
through the same engine the learner uses gives three things:

1. **A correctness test of the plumbing.** Parsing, step counting, termination, the
   statuses (`SUCCEEDED`, `MAX_STEPS_REACHED`, ...), the rewards per step.
2. **A check of the reward design.** If the reward ranks a slow win above a fast one, or
   lets a degenerate player score well, the table of scripted players shows it.
3. **A calibrated scale.** The mean returns of known players are reference points for the
   training curve: near the counting player means "follows the format, searches badly";
   the binary search value is the ceiling.

This is the multi-turn version of "test rewards before training". It also finds library
bugs cheaply: the notebook's `finish` crash (section 7) was reproduced with two lines of
fake model output.

**In the notebook:** "Test without a model": `run_episode`, the four scripted players, and
the assertions on their win rates, returns and statuses.

## 4. How an episode becomes training data

### One sequence, with a mask

For training, the episode is one token sequence: the prompt, then every model turn and
every environment reply in order. The model computes next-token probabilities at every
position, but the loss is taken **only at the positions the model sampled**:

$$L(\theta) = -\sum_{t} m_t\, \ell_t(\theta)$$

where the mask $m_t$ is 1 when token $t$ was sampled by the model and 0 when it belongs to
the prompt, an environment reply or the chat template, and $\ell_t$ is the per-token GRPO
term of lab 14 (clipped objective minus $\beta \cdot \mathrm{KL}$). The masked tokens are context: they shape the probabilities of
later tokens through attention, but the model is not trained to produce them. This matches
the trajectory gradient of section 1, in which only $\log \pi_\theta(a_k \mid s_k)$ appears.

The notebook measures the proportions for one episode: most of the sequence is context,
because a guess is a handful of tokens and each environment reply costs more once the
chat-template tokens around it are counted.

### The episode token budget

In lab 14, `max_tokens_to_generate` limited one completion. Here the corresponding number,
`max_response_length`, is a budget for **everything after the prompt in the whole episode**:
model turns and environment replies together. With $m_k$ sampled tokens in turn $k$ and
$e_k$ tokens for the environment reply (text plus template), the budget $B$ must satisfy

$$\sum_{k=1}^{K} (m_k + e_k) \le B$$

The notebook sizes it as turns × (allowance per model turn + tokens per environment
reply), with an allowance of 16 tokens and the reply length measured with the tokenizer.
For illustration, with 24 tokens per reply that is $6 \times (16 + 24) = 240$. The KV cache
must hold the prompt plus the budget; `RolloutConfig.max_tokens_to_generate` must equal
`max_response_length`.

The budget is not only a memory limit. It changes the task:

- When it runs out, the episode ends on the spot, with status `MAX_CONTEXT_LIMIT_REACHED`.
- If that happens right after a model turn, the environment never sees the last action, so
  it is **never scored**.

That creates an opening for reward hacking through truncation. The notebook reports a trial
with a budget that was too small, in which a rambling episode ended one turn early and so
collected one penalty fewer than its neighbour. In a group, that episode gets the higher
advantage: rambling is reinforced. An episode limit is part of the reward design, and the
budget should be large enough that it almost never binds; the notebook counts the episodes
that were cut short for this reason.

![Two horizontal bars of token segments against a budget line at 240: an episode with short model turns uses about two thirds of the budget in six turns, an episode with 50-token turns exhausts it inside its fourth turn](figures/token_budget.png)

*Illustrative token accounting (round numbers, not measurements). Environment replies count against the same budget as the model's own tokens; a verbose episode runs out mid-game and its last action is never scored.*

**In the notebook:** "How an episode becomes training data" (the measured version of this
figure) and "The token budget" (`MAX_RESPONSE_LENGTH`, `MAX_PROMPT_LENGTH`).

## 5. The seed, the models, and a model as a player

**Diversity is again a requirement.** A group of identical episodes has equal returns and
zero advantages. In this learner each turn of each episode is its own sampler call, so the
seed default of issue #2398 (a missing seed becomes key 0 on every call) makes all $G$
episodes of a group the same episode. The notebook applies the same patch as lab 14.

**Models.** The same pair as in lab 14: a frozen reference and an actor made of the
reference plus LoRA adapters.

**Greedy evaluation is exhaustive here.** A fixed model that decodes greedily is a
deterministic policy, and the environment is deterministic given the secret. Playing each
of the 20 secrets once therefore describes the greedy policy completely; it is not a
sample. Wrapping the model as a function from messages to text lets the notebook reuse the
evaluation code of the scripted players unchanged. That evaluation path re-encodes the
whole conversation at each turn, while the learner (as the notebook notes) keeps the token
ids and the KV cache of the episode and only feeds the new tokens.

**In the notebook:** "The seed patch (issue #2398)", "Models" and "A model as a player".

## 6. GRPO over episodes

### Groups

A **task** is one row of the dataset, here a first message and a secret. The learner plays
$G$ episodes of each task. They start from the same state $s_1$ and differ only through
sampling. With returns $R_1, \dots, R_G$:

$$A_i = \frac{R_i - \bar{R}}{\operatorname{std}(R) + \varepsilon}$$

This is the formula of lab 14 with returns in place of rewards. Every sampled token of
episode $i$, in every turn, carries $A_i$. Example: four episodes for one secret with
returns $(1.3, 1.0, 0.0, -0.3)$ have mean $0.5$ and sample standard deviation
$\sqrt{1.78 / 3} = 0.770$, so $A = (1.04, 0.65, -0.65, -1.04)$.

![Four rows of token blocks, one per episode of a group: model turns coloured by the advantage of the episode, environment replies hatched grey, with return and advantage written at the right](figures/episode_advantages.png)

*One task, four episodes. The group turns four returns into four advantages; each one weighs all the model turns of its episode, and the environment replies are masked out.*

Grouping by task is what makes the comparison fair. A secret of 10 can be won on the first
turn by a player that always opens with 10, and a secret of 1 is reached by binary search
only on turn 4. Comparing returns across secrets would mostly measure luck. Inside a
group the secret is the same, so differences in return come from the model's choices.

### What the learner needs

| Setting | Why |
|---|---|
| `RolloutConfig.return_logprobs=True` | the learner reuses the log-probabilities recorded while sampling: these are the $\log \pi_{\text{old}}$ of the ratio $\rho$ in the clipped objective |
| `max_tokens_to_generate == max_response_length` | one number, the episode budget of section 4 |
| `"prompts"` as plain text | the agent builds the messages and the chat parser renders them; a pre-templated prompt would be templated twice |
| other columns of the row | task data for the environment; this is how the secret reaches `GuessEnv` without the model seeing it |
| `agent_class`, `env_class` and their kwargs | built per episode; the environment is built as `env_class(task, group_id=..., pair_index=..., **env_kwargs)` |

Inside the learner every field of the task arrives as a one-element NumPy array, so the
environment unwraps it before comparing.

### Reward functions here

`reward_fns` still exist in the agentic learner, and they are **added** to the
environment's reward. But the notebook's probe shows that such a function receives as
`completions` only the **first assistant message** of each episode. For a multi-turn task
that is the wrong object. Rewards that depend on the course of the episode belong in the
environment, which sees every step.

### Cost

One training step plays $\text{tasks per step} \times G$ episodes, and each episode makes one
model call per turn: in the full configuration $4 \times 4 = 16$ episodes of up to 6 turns
per step. Over 60 steps that is at most $60 \times 16 \times 6 = 5{,}760$ model calls.
Generation, not the gradient pass, is where the time goes.

### Reading a run

The averaged metrics live in the trainer's logger; the environment's own log has every
step. The second is the more useful one, and it exists because the environment is your
code. The notebook reconstructs per-step statistics from `group_id` (tasks are numbered in
order, so `group_id // PROMPTS_PER_STEP` is the training step) and `pair_index` (the
episode within the group), and asserts that the mean of its own step rewards equals the
logged `rewards/env`. The breakdown of steps by outcome (correct, useful, ruled out,
unreadable) says *what* changed, which a single return curve cannot.

**In the notebook:** "The dataset", "Wiring the learner", "What happened" and "After
training".

## 7. Giving the agent a tool

### Tools extend the action space

So far an action was a guess. With tools, each turn is one of two kinds of action:

- a **tool call**: a structured request, a name plus arguments, that the environment
  executes; its result is the next observation;
- a **final answer**: plain text that ends the episode and is scored.

Nothing in the MDP changes. A tool is part of the environment's dynamics $P$: an action
goes in, an observation comes out, no gradient is needed. What changes is the interface,
which has to be learnable from text:

```mermaid
flowchart TD
    S["System prompt + tool descriptions<br/>(JSON schema: name, description, parameters)"] --> M["Model turn"]
    Q["User question"] --> M
    M --> P{"Tool call in the reply?"}
    P -->|"yes"| X["Environment runs the tool"]
    X --> O["ToolOutput: output or error<br/>returned as a tool message"]
    O --> M
    P -->|"no"| F["Treated as the final answer<br/>(synthetic finish call)"]
    F --> W["reward_fn(task, action)<br/>called once, at the end"]
```

1. **Description.** Each tool publishes a JSON schema. `ToolAgent` appends the tool list
   and the call format to the system prompt. The description is the only thing the model
   knows about the tool; in the notebook it is the class docstring, so that docstring is
   written for the model.
2. **Call.** The model writes
   `<tool_call>{"name": ..., "arguments": ...}</tool_call>`, the format Qwen was trained
   on. The agent parses it into a structured action.
3. **Result.** The environment runs the tool. A `ToolOutput` has either `output` or
   `error`. An error is **not an exception**: it goes back to the model as text, so
   recovering from a failed call is something the policy can learn.
4. **Finish.** A reply without a tool call ends the episode; `ToolAgent` wraps it in a
   synthetic `finish` call and `ToolEnvironment` scores it with
   `reward_fn(task=..., action=...)`.

This is the act-observe loop of ReAct, with the reasoning optional.

### What the reward can and cannot see

The tool task has a **terminal, sparse** reward: 0 on every tool step and 0 or 1 at the
end. The scripted episode in the notebook has step rewards $(0, 1)$. Consequences:

- *Credit assignment is by episode.* The tool call earns nothing by itself. It is
  reinforced only because episodes that contain it end with the right total more often.
  This is exactly what the episode-level advantage of section 6 provides.
- *Dead groups.* With a 0/1 return, the share of groups without gradient is
  $p^G + (1 - p)^G$, as in lab 14. If the model almost never succeeds, add partial credit
  in the environment (for example for a well-formed call) or raise $G$.
- *Shortcuts.* The product names are invented, so the price cannot be recalled from
  pretraining and the tool is the only route to the answer. With real product names a
  model could answer from memory, and the reward would not notice. `total_reward` reads
  the **last** integer of the final answer, one exact place, for the same reason
  `correctness_reward` in lab 14 read only inside the tags.

The notebook's CPU check of the pretrained model found that it wrote a correct `get_price`
call and then answered with the unit price instead of the total: calling the tool was not
the hard part, using its result was. The reward pays only for the right total, so that is
the behaviour under pressure.

### State and tools

Tool instances are immutable after construction and you pass classes, not instances; Tunix
builds them. A tool therefore cannot keep per-episode state. This follows the MDP split:
the state of an episode belongs to the environment, and a tool is a pure function of its
arguments (plus fixed data such as the price list). When the model issues several calls in
one turn they run in the same environment step, in parallel threads, and each result
becomes its own tool message.

### Two rough edges in Tunix 0.1.8

- An explicit `finish` tool call written by the model crashes `ToolEnvironment` (issue
  #2050): the arguments arrive as a JSON string and are treated as a dictionary. The
  notebook subclasses the environment and decodes the string.
- `ToolAgent` reads the first user message from a `"question"` field, while the learner
  requires `"prompts"`. The dataset carries the question under both keys.

**In the notebook:** "Giving the agent a tool", "The reward", "An explicit `finish` call
crashes (issue #2050)", "Training with the tool classes", and exercise 4.

## How it maps to PyTorch / Keras

There is no direct PyTorch or Keras counterpart of this stack; the closest references are
Gymnasium for the environment and an RL library for the trainer.

| Concept | Gymnasium / PyTorch ecosystem | This notebook (Tunix) |
|---|---|---|
| Start an episode | `env.reset()` | `BaseTaskEnv._initial_observation()` |
| One step | `env.step(action)` returns observation, reward, terminated, truncated, info | `BaseTaskEnv._step_impl(action)` returns `EnvStepResult(observation, reward, done, info)`; the base class counts steps and truncates at `max_steps` |
| Policy | an `nn.Module` mapping an observation tensor to action logits | the LLM; an agent class turns observations into chat messages and text into an action |
| Observation preprocessing | wrappers, feature extractors | the agent and the chat parser |
| Rollout loop | written by hand, or the library's collector | `TrajectoryCollectEngine` |
| Trainer | for example PPO in Stable-Baselines3 | `AgenticGRPOLearner` |
| Baseline | a critic network | the mean return of the group of $G$ episodes |
| Per-step limit | `TimeLimit` wrapper | `max_steps` of the environment, plus the episode token budget |
| Tools | no equivalent; part of the environment | `BaseTool`, `ToolAgent`, `ToolEnvironment` |

## Common misunderstandings

- **"Multi-turn RL needs a different algorithm."** The algorithm is the GRPO of lab 14. An
  episode is reduced to one number, its return, and groups of episodes replace groups of
  answers.
- **"The environment must be differentiable, or at least known."** Its terms drop out of
  the gradient. It can be any program.
- **"`max_response_length` limits each reply."** It is the budget of the whole episode,
  environment replies included.
- **"The model is trained on the whole conversation."** It reads the whole conversation;
  the loss covers only the tokens it sampled.
- **"A step reward teaches the step it was given for."** In this learner all turns of an
  episode share the episode's advantage. Step rewards matter through their sum.
- **"The agent and the environment are two names for one thing."** The agent is the
  model's interface (messages in, parsed action out); the environment is the task (rules,
  hidden state, reward).
- **"Reward functions work as in lab 14."** In the agentic learner they see only the first
  assistant message of an episode.
- **"The tool call is rewarded."** Only the final answer is. Tool calls are reinforced
  indirectly, through the return.
- **"A tool error should raise."** It is returned to the model as an observation, so the
  policy can react to it.
- **"If training does not improve, tune the learning rate."** First read the episode log:
  are the episodes of a group different, and do their returns differ?

## References

From the notebook:

- [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300): Shao et al., the paper that introduces GRPO.
- [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629): Yao et al., the act-observe loop that agents follow.
- [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347): Schulman et al., the clipped objective.
- [Tunix on GitHub](https://github.com/google/tunix) and the [Tunix documentation](https://tunix.readthedocs.io/en/latest/): the `rl/agentic` package.
- [Qwen function calling](https://qwen.readthedocs.io/en/latest/framework/function_call.html): the `<tool_call>` format.
- Tunix issues: [#2398](https://github.com/google/tunix/issues/2398) (every sampler call uses key 0 by default), [#2050](https://github.com/google/tunix/issues/2050) (`finish` tool call), [#686](https://github.com/google/tunix/issues/686) and [#884](https://github.com/google/tunix/issues/884) (asyncio errors when loading Gemma in a notebook).
- [Qwix on GitHub](https://github.com/google/qwix): LoRA for the actor.
- [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct): the model card.

Added for the theory:

- [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/the-book-2nd.html): Sutton and Barto, 2nd edition; chapter 3 defines MDPs and returns, chapter 13 covers policy gradient methods.
- [Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning](https://doi.org/10.1007/BF00992696): Williams, 1992, the REINFORCE estimator.
- [Gymnasium documentation](https://gymnasium.farama.org/): the `reset` / `step` environment interface that the comparison table refers to.
- [Concrete Problems in AI Safety](https://arxiv.org/abs/1606.06565): Amodei et al., section on reward hacking.
