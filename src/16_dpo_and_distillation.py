# %% [markdown]
# # 16 · DPO and distillation (optional)
#
# **Goal.** Two more ways to train a language model when you have neither
# target answers for every prompt nor a reward function:
#
# - **from preferences**: pairs of a better and a worse answer, with DPO and
#   its reference-free variant ORPO;
# - **from another model**: logit distillation of a large teacher into a
#   smaller student.
#
# You will compute both losses by hand, run `DPOTrainer` and
# `DistillationTrainer`, and measure what changed in the generated text.
#
# **Prerequisites.** Notebook 13 (LoRA, `PeftTrainer`). Notebook 14 helps for
# the comparison with GRPO.
#
# **Runtime.** L4 GPU. Neither method generates text while training, so
# steps are fast; the full-size run has not been timed on a GPU yet. The
# smoke configuration uses a two-layer random model and a few steps. It
# checks the wiring, not the learning.

# %% [markdown]
# ## Install
#
# Same cell as notebook 12. **Restart the runtime after the install.**

# %%
import importlib.metadata as metadata
import os
import shutil
import subprocess
import sys

TUNIX_VERSION = "0.1.8"
JAX_RANGE = ">=0.6.0,!=0.7.2,<0.11.1"


def installed_version(package):
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


if installed_version("google-tunix") != TUNIX_VERSION:
    jax_package = "jax[cuda12]" if shutil.which("nvidia-smi") else "jax"
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", f"google-tunix=={TUNIX_VERSION}", jax_package + JAX_RANGE]
    )
    print("Tunix was installed. Restart the runtime (Runtime > Restart session) and run this cell again.")
else:
    print("google-tunix", TUNIX_VERSION, "is already installed")

# %%
import dataclasses
import gc
import re
import time

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import optax
import qwix
from flax import nnx

import tunix
from tunix.distillation import strategies
from tunix.models.automodel import AutoModel
from tunix.models.qwen2 import model as qwen2
from tunix.sft import peft_trainer
from tunix.sft import utils as sft_utils
from tunix.sft.dpo import dpo_trainer as dpo_lib

SMOKE = os.environ.get("SMOKE") == "1"
print("tunix", metadata.version("google-tunix"), "| jax", jax.__version__, "| flax", metadata.version("flax"))
print("devices", jax.devices())

# %% [markdown]
# ## Four ways to fine-tune
#
# | | Supervised (13) | GRPO (14, 15) | DPO / ORPO | Distillation |
# |---|---|---|---|---|
# | Data | prompt + target | prompt + a way to score an answer | prompt + a better and a worse answer | any text; a teacher model |
# | Signal | "write exactly this" | "this scored higher than your other tries" | "prefer this one over that one" | "match the teacher's next-token distribution" |
# | Generates text during training | no | yes | no | no |
# | Extra model in memory | none | frozen reference | frozen reference (DPO), none (ORPO) | the teacher |
# | Tunix class | `PeftTrainer` | `GRPOLearner` | `DPOTrainer` | `DistillationTrainer` |
#
# Preference data is often the cheapest to get. People find it easier to say
# which of two answers is better than to write the ideal answer, and logs of
# "regenerate" clicks or edited drafts are preference pairs already.
#
# Both trainers of this notebook subclass `PeftTrainer`, so training,
# evaluation and metric history work as in notebook 13.

# %% [markdown]
# ## The model, in float32
#
# Notebooks 12 to 15 loaded the checkpoint in its default `bfloat16`. This
# one asks for `float32`. The second half trains **all** the weights of a
# student model, and a `bfloat16` number has 8 bits of mantissa: an update
# much smaller than about 1/256 of the weight is rounded away.

# %%
weight = jnp.asarray(0.02, jnp.bfloat16)
update = jnp.asarray(2e-5, jnp.bfloat16)          # a typical learning-rate-sized step
print("bfloat16:", float(weight + update) == float(weight), "| float32:",
      float(jnp.float32(0.02) + jnp.float32(2e-5)) == float(jnp.float32(0.02)))
assert float(weight + update) == float(weight)     # the step is lost
assert float(jnp.float32(0.02) + jnp.float32(2e-5)) != float(jnp.float32(0.02))

# %% [markdown]
# `True` for `bfloat16`: adding the step returned the same weight. LoRA
# training avoided this because the adapters are small new `float32`
# matrices; the frozen base can stay in `bfloat16`. Full fine-tuning cannot.

# %%
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
mesh = jax.make_mesh((1, 1), ("fsdp", "tp"), axis_types=(jax.sharding.AxisType.Auto,) * 2)


def randomize_for_smoke(model, seed=0):
    """A new Qwen2 is meant to be overwritten by a checkpoint: its embedding has unit variance,
    which makes it repeat its last input token, and its MLP kernels are zero. Give both small
    random values so that the smoke model has a non-trivial output distribution."""
    key = jax.random.key(seed)
    model.embedder.input_embedding[...] = 0.05 * model.embedder.input_embedding[...]
    for index, layer in enumerate(model.layers):
        for offset, name in enumerate(("gate_proj", "up_proj", "down_proj")):
            kernel = getattr(layer.mlp, name).kernel
            noise = jax.random.normal(jax.random.fold_in(key, 3 * index + offset), kernel.shape)
            kernel[...] = (noise / np.sqrt(kernel.shape[0])).astype(kernel.dtype)


def load_model():
    """Smoke mode: a two-layer model with random weights. Otherwise the pretrained model in float32."""
    if SMOKE:
        config = qwen2.ModelConfig(
            num_layers=2, vocab_size=151936, embed_dim=64, hidden_dim=128, num_heads=2, head_dim=32,
            num_kv_heads=1, rope_theta=1_000_000, norm_eps=1e-6, use_tied_embedding=True,
        )
        with jax.set_mesh(mesh):
            model = qwen2.Qwen2(config, rngs=nnx.Rngs(0))
        randomize_for_smoke(model)
        return model
    return AutoModel.from_pretrained(MODEL_ID, mesh, load_dtype="float32")[0]


def count_parameters(model):
    return sum(leaf.size for leaf in jax.tree.leaves(nnx.state(model, nnx.Param)))


base_model = load_model()
tokenizer = tunix.Tokenizer(tokenizer_type="huggingface", tokenizer_path=MODEL_ID, add_bos=False, add_eos=False)
print(f"{count_parameters(base_model):,} parameters,",
      {str(leaf.dtype) for leaf in jax.tree.leaves(nnx.state(base_model, nnx.Param))})


def make_sampler(model, max_prompt_length, max_new_tokens):
    return tunix.Sampler(
        transformer=model,
        tokenizer=tokenizer,
        cache_config=tunix.CacheConfig(
            cache_size=max_prompt_length + max_new_tokens + 16,
            num_layers=model.config.num_layers,
            num_kv_heads=model.config.num_kv_heads,
            head_dim=model.config.head_dim,
        ),
    )


def generate(model, prompts, max_prompt_length, max_new_tokens, batch_size=8):
    """Greedy completions for a list of prompts that already have the chat template applied."""
    sampler = make_sampler(model, max_prompt_length, max_new_tokens)
    texts = []
    for start in range(0, len(prompts), batch_size):
        chunk = list(prompts[start : start + batch_size])
        chunk += [chunk[-1]] * (batch_size - len(chunk))
        with jax.set_mesh(mesh):
            output = sampler(input_strings=chunk, max_generation_steps=max_new_tokens,
                             max_prompt_length=max_prompt_length, seed=0)
        texts.extend(output.text)
    return texts[: len(prompts)]


# %% [markdown]
# # Part 1 · Learning from preferences
#
# ## The task: answer, do not chat
#
# Asked "What is 17 + 25?", the pretrained model answers "17 + 25 equals 42."
# (checked on a CPU). Suppose the product needs the bare answer: `42`.
#
# You could write a reward for brevity and run GRPO. With preferences you
# show the model pairs instead: for the same prompt, a **chosen** answer in
# the style you want and a **rejected** answer in the style you do not want.
# Both answers below are correct. The pair differs only in style, so style is
# the only thing the model can learn from it.

# %%
END_OF_TURN = "<|im_end|>"
VERBOSE_TEMPLATES = (
    "Sure! Let me work that out for you. {expression} equals {answer}. I hope that helps!",
    "Great question! When we calculate {expression}, the result we get is {answer}.",
    "{expression} equals {answer}. Let me know if you have any other questions!",
    "Of course. The answer to {expression} is {answer}. Is there anything else I can help with?",
)


def build_prompt(question):
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": question}], add_generation_prompt=True, tokenize=False
    )


def make_problem(rng):
    kind = rng.choice(["+", "-", "x"])
    if kind == "x":
        a, b = int(rng.integers(2, 13)), int(rng.integers(2, 13))
        return f"{a} x {b}", a * b
    a, b = (int(value) for value in rng.integers(10, 100, 2))
    return f"{a} {kind} {b}", a + b if kind == "+" else a - b


def make_pairs(size, seed):
    rng = np.random.default_rng(seed)
    pairs = []
    for _ in range(size):
        expression, answer = make_problem(rng)
        template = VERBOSE_TEMPLATES[int(rng.integers(len(VERBOSE_TEMPLATES)))]
        pairs.append({
            "question": f"What is {expression}?",
            "answer": answer,
            "prompt": build_prompt(f"What is {expression}?"),
            "chosen": f"{answer}{END_OF_TURN}",
            "rejected": template.format(expression=expression, answer=answer) + END_OF_TURN,
        })
    return pairs


for pair in make_pairs(2, seed=0):
    print("prompt  :", repr(pair["prompt"][-60:]))
    print("chosen  :", repr(pair["chosen"]))
    print("rejected:", repr(pair["rejected"]), "\n")

print("tokens of '42':", tokenizer.encode("42"), "| with the end-of-turn token:", tokenizer.encode("42" + END_OF_TURN))

# %% [markdown]
# Two details of the data that are easy to get wrong:
#
# - **The prompt has the chat template applied, by you.** `DPOTrainer`
#   tokenises the strings as they are. (The agentic learner of notebook 15
#   was the opposite: it applied the template itself.)
# - **Each response ends with the end-of-turn token.** The trainer adds
#   nothing to the response, as the last line shows. Without that token the
#   model would learn to start with `42` but not to stop there.
#
# ## The DPO loss by hand
#
# Write $\log \pi(y \mid x)$ for the log-probability the model gives to the
# whole response $y$ after the prompt $x$: the sum of the log-probabilities of
# its tokens. DPO compares the model being trained, $\pi$, with a frozen
# copy of where it started, $\pi_{\text{ref}}$:
#
# $$\delta = \big[\log \pi(y_c) - \log \pi_{\text{ref}}(y_c)\big] - \big[\log \pi(y_r) - \log \pi_{\text{ref}}(y_r)\big]$$
#
# $$L = -\log \sigma(\beta\,\delta)$$
#
# $\delta$ asks: compared with the reference, how much more did the chosen
# answer gain than the rejected one? The loss is a logistic loss on that
# number. It is a classifier whose two classes are "prefers chosen" and
# "prefers rejected".

# %%
def dpo_loss(chosen, rejected, reference_chosen, reference_rejected, beta):
    """Per-pair DPO loss from the four response log-probabilities."""
    delta = (chosen - reference_chosen) - (rejected - reference_rejected)
    return np.logaddexp(0.0, -beta * delta)           # -log(sigmoid(beta * delta)), computed stably


deltas = np.linspace(-60, 60, 241)
figure, axes = plt.subplots(1, 2, figsize=(11, 3.3))
for beta in (0.05, 0.1, 0.5):
    loss = dpo_loss(deltas, 0.0, 0.0, 0.0, beta)
    axes[0].plot(deltas, loss, label=f"beta = {beta}")
    axes[1].plot(deltas, beta / (1.0 + np.exp(beta * deltas)), label=f"beta = {beta}")
axes[0].axhline(np.log(2), color="gray", linestyle=":", label="ln 2")
axes[0].set(xlabel="delta (nats)", ylabel="loss", title="DPO loss", ylim=(0, 4))
axes[1].set(xlabel="delta (nats)", ylabel="size of the gradient with respect to delta", title="How hard a pair pushes")
for axis in axes:
    axis.legend(fontsize=8)
plt.tight_layout()
plt.show()

assert np.isclose(dpo_loss(0.0, 0.0, 0.0, 0.0, beta=0.1), np.log(2))
# Only differences count: shifting both log-probabilities of the model by the same amount changes nothing.
assert np.isclose(dpo_loss(-5.0, -9.0, -6.0, -7.0, 0.1), dpo_loss(-25.0, -29.0, -6.0, -7.0, 0.1))

# %% [markdown]
# Reading the two panels:
#
# - At the start the model **is** the reference, so $\delta = 0$ and the loss
#   is $\ln 2 \approx 0.693$ for every pair, whatever the data. That is a
#   useful number to remember: a DPO run that does not start there has a
#   wiring problem.
# - A pair stops pushing once $\delta$ is large enough: the gradient goes to
#   zero on the right. Pairs the model already gets right are left alone.
# - $\beta$ sets how soon that happens. A large $\beta$ is satisfied with a
#   small $\delta$, so the model stays close to the reference. A small
#   $\beta$ keeps pushing for a long time. It plays the part of the KL
#   weight in GRPO, in the opposite direction of what its name suggests in
#   other papers: here **larger means more conservative**.
# - The second assert is the reason DPO needs watching: the loss sees only
#   the difference. Lowering both log-probabilities, the rejected one faster,
#   satisfies it as well as raising the chosen one.

# %% [markdown]
# ## Data for the trainer
#
# A batch is a dictionary with three lists of strings: `prompts`,
# `chosen_responses`, `rejected_responses`. The trainer tokenises them, which
# needs two lengths in the config. Prompts are padded on the left, responses
# on the right.
#
# **Measure those lengths.** A sequence longer than its limit is cut without
# a warning, and the cut keeps the first tokens. For a prompt that removes
# the end: the question, and the marker that says the assistant speaks next.

# %%
DPO_BATCH_SIZE = 4 if SMOKE else 8
DPO_STEPS = 4 if SMOKE else 150
DPO_EVAL_EVERY = 2 if SMOKE else 25               # divides DPO_STEPS, so the last evaluation is the final model
DPO_EVAL_BATCHES = 1 if SMOKE else 4


def to_batches(pairs, batch_size):
    return [
        {
            "prompts": [pair["prompt"] for pair in pairs[start : start + batch_size]],
            "chosen_responses": [pair["chosen"] for pair in pairs[start : start + batch_size]],
            "rejected_responses": [pair["rejected"] for pair in pairs[start : start + batch_size]],
        }
        for start in range(0, len(pairs) - batch_size + 1, batch_size)
    ]


train_pairs = make_pairs(DPO_STEPS * DPO_BATCH_SIZE, seed=0)
eval_pairs = make_pairs(DPO_EVAL_BATCHES * DPO_BATCH_SIZE, seed=1)
train_batches = to_batches(train_pairs, DPO_BATCH_SIZE)
eval_batches = to_batches(eval_pairs, DPO_BATCH_SIZE)

all_pairs = train_pairs + eval_pairs
MAX_PROMPT_LENGTH = max(len(tokenizer.encode(pair["prompt"])) for pair in all_pairs) + 2
MAX_RESPONSE_LENGTH = max(len(tokenizer.encode(pair["rejected"])) for pair in all_pairs) + 2
print(f"{len(train_batches)} training batches of {DPO_BATCH_SIZE} pairs | "
      f"max_prompt_length {MAX_PROMPT_LENGTH} | max_response_length {MAX_RESPONSE_LENGTH}")

record = {"prompts": eval_batches[0]["prompts"], "chosen_responses": eval_batches[0]["chosen_responses"],
          "rejected_responses": eval_batches[0]["rejected_responses"]}
tokenized = dpo_lib.process_dpo_record(record, tokenizer, MAX_PROMPT_LENGTH, MAX_RESPONSE_LENGTH)
too_short = dpo_lib.process_dpo_record(record, tokenizer, 16, MAX_RESPONSE_LENGTH)
print("prompt_ids", tokenized.prompt_ids.shape, "| chosen_ids", tokenized.chosen_ids.shape,
      "| rejected_ids", tokenized.rejected_ids.shape)
print("chosen mask of the first pair:", np.asarray(tokenized.chosen_mask[0]).tolist())
print("prompt with max_prompt_length=16:", repr(tokenizer.decode(np.asarray(too_short.prompt_ids[0]).tolist())))

assert int(tokenized.prompt_mask[0, -1]) == 1 and int(tokenized.chosen_mask[0, 0]) == 1    # left and right padding
assert "What is" not in tokenizer.decode(np.asarray(too_short.prompt_ids[0]).tolist())     # the question is gone

# %% [markdown]
# With a limit of 16 the "prompt" is the beginning of the default system
# message and nothing else. The trainer would run and the loss would fall;
# the model would be learning the preference for an empty question.
#
# ## The response log-probability
#
# The quantity DPO is built on, computed with a direct forward pass. The
# model sees prompt and response as one sequence; the logits at position $t$
# predict token $t+1$; the log-probabilities of the response tokens are
# summed, skipping the padding.

# %%
def response_logprobs(model, prompt_ids, prompt_mask, response_ids, response_mask):
    """log pi(response | prompt) for each row: the sum over the response tokens."""
    input_ids = jnp.concatenate([prompt_ids, response_ids], axis=1)
    mask = jnp.concatenate([prompt_mask, response_mask], axis=1)
    positions = sft_utils.build_positions_from_mask(mask)
    attention_mask = sft_utils.make_causal_attn_mask(mask)
    with jax.set_mesh(mesh):
        logits, _ = model(input_ids, positions, None, attention_mask)
    length = response_ids.shape[1]
    logprobs = jax.nn.log_softmax(logits[:, -length - 1 : -1].astype(jnp.float32), axis=-1)
    token_logprobs = jnp.take_along_axis(logprobs, response_ids[..., None], axis=-1)[..., 0]
    return np.asarray((token_logprobs * response_mask).sum(axis=-1), np.float64)


def pair_logprobs(model, batches):
    chosen, rejected = [], []
    for batch in batches:
        item = dpo_lib.process_dpo_record(batch, tokenizer, MAX_PROMPT_LENGTH, MAX_RESPONSE_LENGTH)
        chosen.append(response_logprobs(model, item.prompt_ids, item.prompt_mask, item.chosen_ids, item.chosen_mask))
        rejected.append(response_logprobs(model, item.prompt_ids, item.prompt_mask, item.rejected_ids, item.rejected_mask))
    return np.concatenate(chosen), np.concatenate(rejected)


reference_chosen, reference_rejected = pair_logprobs(base_model, eval_batches)
chosen_tokens = np.array([len(tokenizer.encode(pair["chosen"])) for pair in eval_pairs])
rejected_tokens = np.array([len(tokenizer.encode(pair["rejected"])) for pair in eval_pairs])
print(f"reference model, held-out pairs: log pi(chosen) = {reference_chosen.mean():.1f} "
      f"({chosen_tokens.mean():.1f} tokens) | log pi(rejected) = {reference_rejected.mean():.1f} "
      f"({rejected_tokens.mean():.1f} tokens)")

# %% [markdown]
# A caution about these two numbers: they cannot be compared directly. A
# log-probability is a sum over tokens, so a long response has a lower one
# almost regardless of its content. That is why DPO measures each response
# against the **reference model's** log-probability for the same response:
# the length effect is in both terms and drops out of $\delta$.
#
# ## Before training

# %%
OTHER_QUESTIONS = [
    "What is the capital of France?", "What is the opposite of hot?", "How many days are in a week?",
    "What color do you get when you mix blue and yellow?", "What is the capital of Japan?",
    "How many legs does a spider have?", "What is the largest planet in the solar system?",
    "What is the opposite of early?",
]
GENERATION_TOKENS = 12 if SMOKE else 40
STYLE_PAIRS = make_pairs(4 if SMOKE else 32, seed=2)
OTHER_PROMPTS = [build_prompt(question) for question in (OTHER_QUESTIONS[:2] if SMOKE else OTHER_QUESTIONS)]
GENERATION_PROMPT_LENGTH = max(
    len(tokenizer.encode(prompt)) for prompt in [pair["prompt"] for pair in STYLE_PAIRS] + OTHER_PROMPTS
) + 2
BARE_NUMBER = re.compile(r"\s*-?\d+\s*")


def measure_style(model, show=0):
    arithmetic = generate(model, [pair["prompt"] for pair in STYLE_PAIRS], GENERATION_PROMPT_LENGTH, GENERATION_TOKENS)
    other = generate(model, OTHER_PROMPTS, GENERATION_PROMPT_LENGTH, GENERATION_TOKENS)
    for pair, text in list(zip(STYLE_PAIRS, arithmetic))[:show]:
        print(f"  {pair['question']:20s} -> {text!r}")
    for text in other[:show]:
        print(f"  (other question)     -> {text!r}")
    numbers = [re.findall(r"-?\d+", text) for text in arithmetic]
    return {
        "reply tokens": float(np.mean([len(tokenizer.encode(text)) for text in arithmetic])),
        "bare number": float(np.mean([bool(BARE_NUMBER.fullmatch(text)) for text in arithmetic])),
        "right result": float(np.mean([str(pair["answer"]) in found for pair, found in zip(STYLE_PAIRS, numbers)])),
        "reply tokens, other questions": float(np.mean([len(tokenizer.encode(text)) for text in other])),
    }


style = {"before": measure_style(base_model, show=3)}
print(style["before"])

# %% [markdown]
# Four numbers per model: the length of the reply to an arithmetic question;
# how often the reply is a bare number; how often the right result appears
# in it; and the length of the reply to questions of a kind that is **not**
# in the preference data. The last one shows how far the new style spreads.
#
# ## DPO with Tunix
#
# The trained model is LoRA adapters on the base model, as in notebook 13;
# the base model itself is the frozen reference.

# %%
LORA_RANK = 8 if SMOKE else 16
LEARNING_RATE = 1e-3 if SMOKE else 5e-5


def add_lora(model):
    provider = qwix.LoraProvider(
        module_path=".*q_proj|.*k_proj|.*v_proj|.*o_proj|.*gate_proj|.*up_proj|.*down_proj",
        rank=LORA_RANK, alpha=float(LORA_RANK),
    )
    with jax.set_mesh(mesh):
        return qwix.apply_lora_to_model(model, provider, rngs=nnx.Rngs(0), **model.get_model_input())


def make_optimizer():
    return optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(LEARNING_RATE, weight_decay=0.01))


BETA = 0.1
dpo_model = add_lora(base_model)
dpo_config = tunix.DPOTrainingConfig(
    algorithm="dpo",
    beta=BETA,
    max_prompt_length=MAX_PROMPT_LENGTH,          # both lengths are required when the batches are strings
    max_response_length=MAX_RESPONSE_LENGTH,
    eval_every_n_steps=DPO_EVAL_EVERY,
    max_steps=DPO_STEPS,
)
dpo_trainer = tunix.DPOTrainer(
    model=dpo_model,
    ref_model=base_model,
    optimizer=make_optimizer(),
    training_config=dpo_config,
    tokenizer=tokenizer,
)

start = time.perf_counter()
with jax.set_mesh(mesh):
    dpo_trainer.train(train_batches, eval_batches)
print(f"{DPO_STEPS} DPO steps in {time.perf_counter() - start:.0f} s")

# %% [markdown]
# Besides `loss`, the trainer logs six quantities per step. Their names say
# "rewards" for historical reasons: in the DPO paper, $\beta$ times a log-ratio
# is the reward that the preference data implies.
#
# | Metric | Meaning |
# |---|---|
# | `rewards/chosen` | $\beta\,[\log\pi(y_c) - \log\pi_{\text{ref}}(y_c)]$ |
# | `rewards/rejected` | the same for the rejected response |
# | `rewards/margin` | their difference, $\beta\,\delta$ |
# | `rewards/accuracy` | share of pairs with a margin above zero |
# | `log_probs/chosen`, `log_probs/rejected` | $\log\pi$ of each response under the trained model |

# %%
def history(trainer, name, mode="train"):
    return np.asarray(trainer.metrics_logger.get_metric_history("", name, mode), np.float64)


eval_steps = np.arange(len(history(dpo_trainer, "loss", "eval"))) * DPO_EVAL_EVERY

figure, axes = plt.subplots(1, 3, figsize=(14, 3.5))
axes[0].plot(history(dpo_trainer, "loss"), label="train", alpha=0.7)
axes[0].plot(eval_steps, history(dpo_trainer, "loss", "eval"), marker="o", label="held-out pairs")
axes[0].axhline(np.log(2), color="gray", linestyle=":", label="ln 2")
axes[0].set(xlabel="training step", ylabel="DPO loss", title="Loss")
axes[0].legend(fontsize=8)

axes[1].plot(history(dpo_trainer, "rewards/margin"), label="margin (beta x delta)")
axes[1].plot(history(dpo_trainer, "rewards/accuracy"), label="accuracy")
axes[1].set(xlabel="training step", title="Is the chosen response preferred?")
axes[1].legend(fontsize=8)

axes[2].plot(history(dpo_trainer, "log_probs/chosen") - history(dpo_trainer, "log_probs/chosen")[0], label="chosen")
axes[2].plot(history(dpo_trainer, "log_probs/rejected") - history(dpo_trainer, "log_probs/rejected")[0],
             label="rejected")
axes[2].axhline(0, color="black", linewidth=0.8)
axes[2].set(xlabel="training step", ylabel="change in log pi since step 0 (nats)",
            title="Which side moved (different pairs each step)")
axes[2].legend(fontsize=8)
plt.tight_layout()
plt.show()

first_train_loss = history(dpo_trainer, "loss")[0]
first_eval_loss = history(dpo_trainer, "loss", "eval")[0]
print(f"first training loss {first_train_loss:.5f} | first held-out loss {first_eval_loss:.5f} | ln 2 = {np.log(2):.5f}")
print(f"at step 0: margin {history(dpo_trainer, 'rewards/margin')[0]:.1e} | accuracy {history(dpo_trainer, 'rewards/accuracy')[0]}")
assert np.isclose(first_train_loss, np.log(2), atol=1e-2) and np.isclose(first_eval_loss, np.log(2), atol=1e-2)
assert abs(history(dpo_trainer, "rewards/margin")[0]) < 1e-3

# %% [markdown]
# - The loss starts at $\ln 2$, as computed by hand: LoRA adapters start as
#   an exact zero change, so the trained model equals the reference.
# - The accuracy at step 0 means nothing. Every margin is zero up to
#   rounding error, and the metric counts the margins strictly above zero, so
#   its first value is decided by rounding noise. It can print anything
#   between 0 and 1; read the accuracy from the second step on.
# - The third panel shows which log-probability paid for the margin. Each
#   step has different pairs, so the curves are noisy; the direction is what
#   to read. A chosen curve that drifts far below zero would be the warning
#   sign from the by-hand section: both responses getting less likely.
# - The trainer also logs `perplexity`, inherited from `PeftTrainer`. It is
#   `exp(loss)`, which has no meaning for a DPO loss. Ignore it.
#
# ### Checking the trainer against the by-hand formula
#
# The last evaluation ran on the final model. The same held-out pairs, the
# `response_logprobs` function above and the NumPy loss should give the same
# numbers as the trainer.

# %%
trained_chosen, trained_rejected = pair_logprobs(dpo_model, eval_batches)
by_hand_loss = dpo_loss(trained_chosen, trained_rejected, reference_chosen, reference_rejected, BETA).mean()
by_hand_margin = BETA * ((trained_chosen - reference_chosen) - (trained_rejected - reference_rejected)).mean()
logged_loss = history(dpo_trainer, "loss", "eval")[-1]
logged_margin = history(dpo_trainer, "rewards/margin", "eval")[-1]
print(f"held-out loss  : by hand {by_hand_loss:.4f} | trainer {logged_loss:.4f}")
print(f"held-out margin: by hand {by_hand_margin:.4f} | trainer {logged_margin:.4f}")
print(f"change in log pi(chosen) {np.mean(trained_chosen - reference_chosen):+.2f} nats | "
      f"change in log pi(rejected) {np.mean(trained_rejected - reference_rejected):+.2f} nats")
assert np.isclose(by_hand_loss, logged_loss, rtol=2e-2, atol=2e-3)
assert np.isclose(by_hand_margin, logged_margin, rtol=2e-2, atol=2e-3)

# %% [markdown]
# The last line is the honest version of the third panel: the same pairs
# before and after, so the two changes can be compared.
#
# ## ORPO: no reference model
#
# DPO keeps two models in memory and runs both on every batch. **ORPO**
# drops the reference. Its loss has two parts:
#
# $$L = \underbrace{-\tfrac{1}{|y_c|}\log \pi(y_c)}_{\text{supervised loss on the chosen response}} \;+\; \lambda \cdot \underbrace{-\log \sigma\!\left(\log \frac{\text{odds}(y_c)}{\text{odds}(y_r)}\right)}_{\text{preference term}}$$
#
# with $\text{odds}(y) = p/(1-p)$ and $p$ the per-token average probability
# of the response. The first term is ordinary fine-tuning on the chosen
# answers, and it is what keeps the model anchored instead of a reference.
# The second pushes the rejected answers down.
#
# In Tunix it is the same trainer with `algorithm="orpo"` and
# `ref_model=None`.

# %%
orpo_model = add_lora(base_model)
orpo_trainer = tunix.ORPOTrainer(                      # an alias of DPOTrainer
    model=orpo_model,
    ref_model=None,
    optimizer=make_optimizer(),
    training_config=tunix.DPOTrainingConfig(
        algorithm="orpo",
        lambda_orpo=0.1,                               # weight of the preference term
        max_prompt_length=MAX_PROMPT_LENGTH,
        max_response_length=MAX_RESPONSE_LENGTH,
        eval_every_n_steps=DPO_EVAL_EVERY,
        max_steps=DPO_STEPS,
    ),
    tokenizer=tokenizer,
)
start = time.perf_counter()
with jax.set_mesh(mesh):
    orpo_trainer.train(train_batches, eval_batches)
print(f"{DPO_STEPS} ORPO steps in {time.perf_counter() - start:.0f} s")
print(f"ORPO loss: first {history(orpo_trainer, 'loss')[0]:.3f} | last {history(orpo_trainer, 'loss')[-1]:.3f}")
print(f"ORPO held-out accuracy: first {history(orpo_trainer, 'rewards/accuracy', 'eval')[0]:.2f} "
      f"| last {history(orpo_trainer, 'rewards/accuracy', 'eval')[-1]:.2f}")
assert not np.isclose(history(orpo_trainer, "loss")[0], np.log(2), atol=1e-2)

# %% [markdown]
# The ORPO loss does **not** start at $\ln 2$: most of it is the supervised
# term, an ordinary cross-entropy. Its "accuracy" compares per-token average
# log-probabilities of the two responses, with no reference involved, so it
# is not the same quantity as DPO's accuracy and the two should not be put on
# one axis.
#
# ## What changed in the text

# %%
print("after DPO:")
style["DPO"] = measure_style(dpo_model, show=3)
print("after ORPO:")
style["ORPO"] = measure_style(orpo_model, show=3)

print(f"\n{'':8s} {'reply tokens':>13s} {'bare number':>12s} {'right result':>13s} {'tokens, other questions':>24s}")
for label, row in style.items():
    print(f"{label:8s} {row['reply tokens']:13.1f} {row['bare number']:12.2f} {row['right result']:13.2f} "
          f"{row['reply tokens, other questions']:24.1f}")

figure, axes = plt.subplots(1, 3, figsize=(13, 3.4))
labels = list(style)
palette = ["tab:gray", "tab:blue", "tab:orange"]
for axis, metric, title in (
    (axes[0], "reply tokens", "Reply length, arithmetic"),
    (axes[1], "bare number", "Share of bare-number replies"),
    (axes[2], "reply tokens, other questions", "Reply length, other questions"),
):
    bars = axis.bar(labels, [style[label][metric] for label in labels], color=palette)
    axis.bar_label(bars, fmt="%.2f", fontsize=8)
    axis.set_title(title)
axes[0].set_ylabel("tokens")
axes[2].set_ylabel("tokens")
plt.tight_layout()
plt.show()

# %% [markdown]
# How to read the table in a full run:
#
# - **Reply tokens** and **bare number** are the style that the preferences
#   asked for.
# - **Right result** is what they did not ask for. Both responses of every
#   pair had the right number, so nothing rewarded arithmetic. If this column
#   drops, the model became terse at the cost of the work it used to show.
#   Preference tuning changes what you compare, and can change other things
#   as a side effect; always measure something the pairs did not cover.
# - **Other questions** shows spill-over. The pairs were all arithmetic. A
#   shorter reply to "What is the capital of France?" means the model learned
#   "be brief", not only "answer sums with a number". Whether that is wanted
#   depends on the product.
#
# In smoke mode the model is random and the replies are noise; the table
# only shows that the measurement runs.

# %% [markdown]
# # Part 2 · Learning from a teacher
#
# ## Distillation
#
# A small model trained on text sees, at each position, one right answer:
# the token that came next. A large model that has already learned the task
# knows more than that: for every position it has a full distribution over
# what could come next. **Logit distillation** trains the small model (the
# **student**) to reproduce the distribution of the large one (the
# **teacher**).
#
# The loss mixes two terms:
#
# $$L = \alpha \cdot T^2 \cdot \mathrm{KL}\big(p^{T}_{\text{teacher}} \,\|\, p^{T}_{\text{student}}\big) + (1-\alpha)\cdot \mathrm{CE}(\text{labels},\, p_{\text{student}})$$
#
# - $p^{T}$ is a softmax with **temperature** $T$: the logits are divided by
#   $T$ first. $T > 1$ flattens the distribution, so the teacher's second and
#   third choices become visible to the student.
# - $T^2$ keeps the size of the gradient comparable across temperatures.
# - $\alpha$ balances imitation of the teacher against the hard labels.
#
# What temperature does to a real next-token distribution of the teacher:

# %%
teacher_model = base_model
probe_prompt = build_prompt("What is 17 + 25?")
probe_ids = jnp.asarray([tokenizer.encode(probe_prompt)])
probe_mask = jnp.ones_like(probe_ids, dtype=bool)
with jax.set_mesh(mesh):
    probe_logits, _ = teacher_model(
        probe_ids, sft_utils.build_positions_from_mask(probe_mask), None, sft_utils.make_causal_attn_mask(probe_mask)
    )
next_logits = np.asarray(probe_logits[0, -1], np.float64)
top = np.argsort(next_logits)[::-1][:8]

figure, axes = plt.subplots(1, 3, figsize=(13, 3.2), sharey=True)
for axis, temperature in zip(axes, (1.0, 2.0, 4.0)):
    scaled = next_logits / temperature
    probabilities = np.exp(scaled - scaled.max())
    probabilities /= probabilities.sum()
    axis.bar(range(len(top)), probabilities[top], color="tab:purple")
    axis.set_xticks(range(len(top)), [repr(tokenizer.decode([int(token)])) for token in top], rotation=60, fontsize=7)
    axis.set_title(f"T = {temperature:g}: top token {probabilities[top[0]]:.2f}")
axes[0].set_ylabel("probability of the next token")
plt.tight_layout()
plt.show()

# %% [markdown]
# The eight most likely first tokens of the answer, at three temperatures.
# The ranking never changes; the contrast does. At a higher temperature the
# top token gives up probability to the alternatives, and the student is
# told about them too.
#
# ## The loss by hand
#
# Tunix implements this loss in `LogitStrategy.compute_loss`. The function
# below is the same formula in NumPy, checked against it on random logits.

# %%
def log_softmax(logits):
    shifted = logits - logits.max(axis=-1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))


def distillation_loss(student_logits, teacher_logits, labels, temperature, alpha):
    """labels: one-hot, same shape as the logits. Every term is averaged over all positions."""
    student_soft = log_softmax(student_logits / temperature)
    teacher_soft = log_softmax(teacher_logits / temperature)
    kl = (np.exp(teacher_soft) * (teacher_soft - student_soft)).sum(axis=-1)
    cross_entropy = -(labels * log_softmax(student_logits)).sum(axis=-1)
    return alpha * temperature**2 * kl.mean() + (1 - alpha) * cross_entropy.mean()


rng = np.random.default_rng(0)
toy_student = rng.normal(size=(2, 5, 11))
toy_teacher = rng.normal(size=(2, 5, 11))
toy_labels = np.eye(11)[rng.integers(0, 11, (2, 5))]
toy_strategy = strategies.LogitStrategy(
    student_forward_fn=lambda model: None, teacher_forward_fn=lambda model: None, labels_fn=lambda: None,
    temperature=2.0, alpha=0.5,
)
from_tunix, toy_metrics = toy_strategy.compute_loss(
    jnp.asarray(toy_student), jnp.asarray(toy_teacher), jnp.asarray(toy_labels)
)
by_hand = distillation_loss(toy_student, toy_teacher, toy_labels, temperature=2.0, alpha=0.5)
print(f"by hand {by_hand:.5f} | LogitStrategy {float(from_tunix):.5f}")
print("metrics returned by compute_loss:", sorted(toy_metrics))
np.testing.assert_allclose(by_hand, float(from_tunix), rtol=1e-4)
assert np.isclose(distillation_loss(toy_teacher, toy_teacher, toy_labels, 2.0, alpha=1.0), 0.0)   # a perfect copy

# %% [markdown]
# Two things in this formula matter for the code that follows:
#
# - `labels` are **one-hot vectors**, not token ids. For a real vocabulary
#   that is a `[batch, length, 151936]` array, the same size as the logits.
# - "averaged over all positions" means **all**: `LogitStrategy` has no
#   padding mask. The forward functions below deal with that.
#
# ## A student made from the teacher
#
# The student needs the teacher's vocabulary, because the two distributions
# are compared token by token. The simplest student that qualifies is the
# teacher with fewer layers: same embedding, same layer shape, a quarter of
# the transformer blocks. Its weights are copied from the teacher's
# embedding, final norm and evenly spaced layers, which is a far better start
# than random weights (DistilBERT was initialised the same way).

# %%
STUDENT_LAYERS = 1 if SMOKE else 6
teacher_layers = teacher_model.config.num_layers
LAYER_MAP = [int(index) for index in np.linspace(0, teacher_layers - 1, STUDENT_LAYERS).round()]


def make_student():
    config = dataclasses.replace(teacher_model.config, num_layers=STUDENT_LAYERS)
    with jax.set_mesh(mesh):
        student = qwen2.Qwen2(config, rngs=nnx.Rngs(1))
    nnx.update(student.embedder, nnx.state(teacher_model.embedder))
    nnx.update(student.final_norm, nnx.state(teacher_model.final_norm))
    for student_layer, teacher_index in zip(student.layers, LAYER_MAP):
        nnx.update(student_layer, nnx.state(teacher_model.layers[teacher_index]))
    return student


student_probe = make_student()
teacher_parameters = count_parameters(teacher_model)
student_parameters = count_parameters(student_probe)
embedding_parameters = teacher_model.embedder.input_embedding[...].size
print(f"student layers copied from teacher layers {LAYER_MAP}")
print(f"teacher {teacher_parameters:,} | student {student_parameters:,} "
      f"({100 * student_parameters / teacher_parameters:.0f}%) | embedding {embedding_parameters:,}")
np.testing.assert_array_equal(
    np.asarray(student_probe.layers[-1].mlp.gate_proj.kernel[...]),
    np.asarray(teacher_model.layers[LAYER_MAP[-1]].mlp.gate_proj.kernel[...]),
)

figure, axis = plt.subplots(figsize=(6.5, 2.4))
for row, (label, total) in enumerate((("student", student_parameters), ("teacher", teacher_parameters))):
    axis.barh(row, embedding_parameters, color="tab:gray", label="embedding" if row == 0 else None)
    axis.barh(row, total - embedding_parameters, left=embedding_parameters, color="tab:purple",
              label="transformer layers" if row == 0 else None)
axis.set_yticks([0, 1], ["student", "teacher"])
axis.set(xlabel="parameters", title="Fewer layers, same embedding")
axis.legend(fontsize=8)
plt.tight_layout()
plt.show()

# %% [markdown]
# The embedding table is shared between input and output and does not
# shrink with the number of layers, so a student with a quarter of the layers
# has much more than a quarter of the parameters. The saving in compute is
# closer to the layer ratio, since the embedding is a lookup.
#
# ## The corpus: what the teacher says
#
# Distillation needs text, not labels. Here the teacher writes it: it answers
# a few hundred questions greedily, and each training sequence is a prompt
# followed by the teacher's own answer. The hard labels are then the
# teacher's tokens and the soft targets are the teacher's distributions on
# its own text.

# %%
def make_question(rng):
    kind = int(rng.integers(4))
    if kind == 0:
        return f"What is {make_problem(rng)[0]}?"
    if kind == 1:
        return f"Is {int(rng.integers(1, 200))} an even or an odd number?"
    if kind == 2:
        a, b = (int(value) for value in rng.choice(np.arange(1, 500), 2, replace=False))
        return f"Which number is larger, {a} or {b}?"
    return f"What number comes after {int(rng.integers(1, 999))}?"


DISTILL_BATCH_SIZE = 4 if SMOKE else 8
DISTILL_STEPS = 3 if SMOKE else 300
DISTILL_EVAL_EVERY = 3 if SMOKE else 50
DISTILL_EVAL_BATCHES = 1 if SMOKE else 4
ANSWER_TOKENS = 8 if SMOKE else 24
CORPUS_SIZE = (DISTILL_STEPS if SMOKE else 64) * DISTILL_BATCH_SIZE + DISTILL_EVAL_BATCHES * DISTILL_BATCH_SIZE

question_rng = np.random.default_rng(3)
questions = [make_question(question_rng) for _ in range(CORPUS_SIZE)]
corpus_prompts = [build_prompt(question) for question in questions]
CORPUS_PROMPT_LENGTH = max(len(tokenizer.encode(prompt)) for prompt in corpus_prompts) + 2

start = time.perf_counter()
teacher_answers = generate(teacher_model, corpus_prompts, CORPUS_PROMPT_LENGTH, ANSWER_TOKENS,
                           batch_size=DISTILL_BATCH_SIZE if SMOKE else 16)
print(f"the teacher answered {len(questions)} questions in {time.perf_counter() - start:.0f} s")
for question, answer in list(zip(questions, teacher_answers))[:4]:
    print(f"  {question:38s} -> {answer!r}")


def to_sequence(prompt, answer):
    """Prompt plus answer as token ids. The end-of-turn token is added when the answer was not cut short."""
    finished = len(tokenizer.encode(answer)) < ANSWER_TOKENS
    return tokenizer.encode(prompt + answer + (END_OF_TURN if finished else ""))


sequences = [to_sequence(prompt, answer) for prompt, answer in zip(corpus_prompts, teacher_answers)]
SEQUENCE_LENGTH = max(len(sequence) for sequence in sequences)


def to_distill_batches(sequences, batch_size):
    batches = []
    for start in range(0, len(sequences) - batch_size + 1, batch_size):
        tokens = np.full((batch_size, SEQUENCE_LENGTH), tokenizer.pad_id(), np.int32)
        mask = np.zeros((batch_size, SEQUENCE_LENGTH), bool)
        for row, sequence in enumerate(sequences[start : start + batch_size]):
            tokens[row, : len(sequence)] = sequence
            mask[row, : len(sequence)] = True
        batches.append(peft_trainer.TrainingInput(input_tokens=tokens, input_mask=mask))
    return batches


eval_count = DISTILL_EVAL_BATCHES * DISTILL_BATCH_SIZE
distill_eval_batches = to_distill_batches(sequences[:eval_count], DISTILL_BATCH_SIZE)
corpus_batches = to_distill_batches(sequences[eval_count:], DISTILL_BATCH_SIZE)
distill_train_batches = [corpus_batches[step % len(corpus_batches)] for step in range(DISTILL_STEPS)]
print(f"{len(corpus_batches)} distinct training batches of {DISTILL_BATCH_SIZE} sequences, {SEQUENCE_LENGTH} tokens long; "
      f"{DISTILL_STEPS} steps = {DISTILL_STEPS / len(corpus_batches):.1f} passes | {len(distill_eval_batches)} held-out batches")

# %% [markdown]
# ## Forward functions, and the padding problem
#
# `LogitStrategy` takes three functions:
#
# - `student_forward_fn(model, **inputs)` and
#   `teacher_forward_fn(model, **inputs)` return logits;
# - `labels_fn(**inputs)` returns one-hot labels of the same shape.
#
# `inputs` is, by default, `input_tokens` and `input_mask` of the batch.
#
# The strategy averages its loss over every position it is given, padding
# included. The functions below handle padding themselves: at a padded
# position **both** forward functions return all-zero logits and the label
# vector is all zeros. Equal logits give a KL of exactly zero, and an
# all-zero label gives a cross-entropy of exactly zero, so padded positions
# add nothing to the sum. They still count in the average, which only scales
# the loss by the share of real tokens.
#
# The same functions do the shift: the logits at position $t$ are paired with
# the token at $t+1$.

# %%
VOCABULARY = teacher_model.config.vocab_size


def forward_logits(model, input_tokens, input_mask):
    positions = sft_utils.build_positions_from_mask(input_mask)
    attention_mask = sft_utils.make_causal_attn_mask(input_mask)
    logits, _ = model(input_tokens, positions, None, attention_mask)
    predicts_real_token = input_mask[:, 1:, None]                    # is the token at t+1 real?
    return jnp.where(predicts_real_token, logits[:, :-1].astype(jnp.float32), 0.0)


def next_token_labels(input_tokens, input_mask):
    return jax.nn.one_hot(input_tokens[:, 1:], VOCABULARY) * input_mask[:, 1:, None]


jit_forward = nnx.jit(forward_logits)


def token_statistics(student, batches):
    """Per real token, on held-out teacher text: cross-entropy, KL(teacher || student), top-1 agreement."""
    cross_entropy = kl = agreement = tokens = 0.0
    for batch in batches:
        input_tokens, input_mask = jnp.asarray(batch.input_tokens), jnp.asarray(batch.input_mask)
        with jax.set_mesh(mesh):
            student_log = jax.nn.log_softmax(jit_forward(student, input_tokens, input_mask), axis=-1)
            teacher_log = jax.nn.log_softmax(jit_forward(teacher_model, input_tokens, input_mask), axis=-1)
        real = input_mask[:, 1:]
        target_log = jnp.take_along_axis(student_log, input_tokens[:, 1:, None], axis=-1)[..., 0]
        cross_entropy += float(-(target_log * real).sum())
        kl += float(((jnp.exp(teacher_log) * (teacher_log - student_log)).sum(axis=-1) * real).sum())
        agreement += float(((student_log.argmax(axis=-1) == teacher_log.argmax(axis=-1)) * real).sum())
        tokens += float(real.sum())
    return {"cross-entropy": cross_entropy / tokens, "KL to teacher": kl / tokens, "top-1 agreement": agreement / tokens}


distill_results = {"layer-dropped start": token_statistics(student_probe, distill_eval_batches)}
print(distill_results["layer-dropped start"])
del student_probe                                    # each trained student below is built again from the teacher
teacher_on_itself = token_statistics(teacher_model, distill_eval_batches)
assert np.isclose(teacher_on_itself["KL to teacher"], 0.0, atol=1e-5) and teacher_on_itself["top-1 agreement"] == 1.0

# %% [markdown]
# `token_statistics` is this notebook's own measurement, per real token, on
# teacher text the student does not train on. The assert checks it on a case
# with a known answer: the teacher compared with itself.
#
# ## Training two students
#
# The claim of distillation is that soft targets teach more than hard labels
# alone. So the comparison is two students with the same start, the same
# data and the same number of steps:
#
# - `alpha = 0.0`: only the cross-entropy to the teacher's tokens. This is
#   plain supervised fine-tuning on teacher-written text.
# - `alpha = 0.5`: half of the loss is the KL to the teacher's distribution.
#
# `DistillationTrainer` trains every weight of the student, the embedding
# included, since the student has no LoRA adapters.

# %%
TEMPERATURE = 2.0
DISTILL_LEARNING_RATE = 1e-3 if SMOKE else 3e-5


def train_student(alpha):
    student = make_student()
    strategy = strategies.LogitStrategy(
        student_forward_fn=forward_logits,
        teacher_forward_fn=forward_logits,
        labels_fn=next_token_labels,
        temperature=TEMPERATURE,
        alpha=alpha,
    )
    trainer = tunix.DistillationTrainer(
        student_model=student,
        teacher_model=teacher_model,
        strategy=strategy,
        optimizer=optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(DISTILL_LEARNING_RATE, weight_decay=0.01)),
        training_config=tunix.DistillationTrainingConfig(eval_every_n_steps=DISTILL_EVAL_EVERY, max_steps=DISTILL_STEPS),
    )
    start = time.perf_counter()
    with jax.set_mesh(mesh):
        trainer.train(distill_train_batches, distill_eval_batches)
    print(f"alpha = {alpha}: {DISTILL_STEPS} steps in {time.perf_counter() - start:.0f} s")
    try:
        trainer.metrics_logger.get_metric_history("", "distill/kl_div", "train")
        kl_message = None
    except ValueError as error:
        kl_message = str(error).strip()[:150]
    # Only the student and plain arrays leave this function. The trainer holds an AdamW state
    # with two more arrays for every student weight; returning it would keep that memory in
    # use for the rest of the notebook, once per student.
    losses = {"train": history(trainer, "loss"), "eval": history(trainer, "loss", "eval"), "kl_message": kl_message}
    return student, losses


teacher_kernel_before = np.asarray(teacher_model.layers[0].mlp.gate_proj.kernel[...]).copy()
hard_student, hard_losses = train_student(alpha=0.0)
gc.collect()
soft_student, soft_losses = train_student(alpha=0.5)
gc.collect()
np.testing.assert_array_equal(teacher_kernel_before, np.asarray(teacher_model.layers[0].mlp.gate_proj.kernel[...]))
print("the teacher's weights did not change")

distill_results["hard labels only"] = token_statistics(hard_student, distill_eval_batches)
distill_results["distilled (alpha 0.5)"] = token_statistics(soft_student, distill_eval_batches)

# %% [markdown]
# The students were built from the teacher's arrays and the teacher was not
# modified: JAX arrays are immutable, so copying weights by reference is
# safe. In PyTorch the same construction would need a `clone()`.
#
# ### Curves
#
# The trainer's history has `loss` for training and for evaluation, and they
# are **different quantities**:
#
# - training `loss` is the mixed loss, so its value depends on $\alpha$ and
#   $T$. The two students' training curves cannot be compared;
# - evaluation `loss` is the cross-entropy to the hard labels only, for any
#   $\alpha$. That one is comparable.
#
# The strategy also computes `distill/soft_loss`, `distill/hard_loss`,
# `distill/kl_div` and `distill/teacher_loss` at every step, but in Tunix
# 0.1.8 they do not reach the metric history.

# %%
distill_eval_steps = np.arange(len(soft_losses["eval"])) * DISTILL_EVAL_EVERY
figure, axes = plt.subplots(1, 2, figsize=(12, 3.5))
axes[0].plot(hard_losses["train"], label="alpha = 0 (cross-entropy)")
axes[0].plot(soft_losses["train"], label="alpha = 0.5 (mixed loss)")
axes[0].set(xlabel="training step", ylabel="training loss", title="Training loss: not comparable across alpha")
axes[0].legend(fontsize=8)
axes[1].plot(distill_eval_steps, hard_losses["eval"], marker="o", label="hard labels only")
axes[1].plot(distill_eval_steps, soft_losses["eval"], marker="o", label="distilled")
axes[1].set(xlabel="training step", ylabel="held-out cross-entropy (trainer's scale)", title="Held-out loss: comparable")
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.show()

kl_is_logged = hard_losses["kl_message"] is None
if not kl_is_logged:
    print("distill/kl_div:", hard_losses["kl_message"])
assert len(hard_losses["train"]) == DISTILL_STEPS and not kl_is_logged

real_share = float(np.mean([batch.input_mask[:, 1:].mean() for batch in distill_eval_batches]))
print(f"share of real tokens in the held-out batches: {real_share:.2f}")
print(f"trainer's last held-out loss / that share = {hard_losses['eval'][-1] / real_share:.4f} "
      f"| per-token cross-entropy measured here = {distill_results['hard labels only']['cross-entropy']:.4f}")
np.testing.assert_allclose(hard_losses["eval"][-1] / real_share,
                           distill_results["hard labels only"]["cross-entropy"], rtol=2e-2)

# %% [markdown]
# The last two lines connect the two scales. The trainer's number is an
# average over all positions with zeros at the padding; dividing by the share
# of real tokens gives the per-token cross-entropy that `token_statistics`
# measures directly.
#
# ### Results

# %%
print(f"{'':24s} {'cross-entropy':>14s} {'KL to teacher':>14s} {'top-1 agreement':>16s}")
for label, row in distill_results.items():
    print(f"{label:24s} {row['cross-entropy']:14.3f} {row['KL to teacher']:14.3f} {row['top-1 agreement']:16.2f}")

figure, axes = plt.subplots(1, 3, figsize=(13, 3.4))
labels = list(distill_results)
for axis, metric in zip(axes, ("cross-entropy", "KL to teacher", "top-1 agreement")):
    bars = axis.bar(range(len(labels)), [distill_results[label][metric] for label in labels],
                    color=["tab:gray", "tab:blue", "tab:purple"])
    axis.bar_label(bars, fmt="%.2f", fontsize=8)
    axis.set_xticks(range(len(labels)), labels, fontsize=7)
    axis.set_title(metric + (" (lower is better)" if metric != "top-1 agreement" else " (higher is better)"))
plt.tight_layout()
plt.show()

sample_prompts = corpus_prompts[:2] if SMOKE else corpus_prompts[:4]
for label, model in (("teacher", teacher_model), ("hard labels only", hard_student), ("distilled", soft_student)):
    replies = generate(model, sample_prompts, CORPUS_PROMPT_LENGTH, ANSWER_TOKENS, batch_size=len(sample_prompts))
    print(f"{label}:")
    for question, reply in zip(questions, replies):
        print(f"  {question:38s} -> {reply!r}")

# %% [markdown]
# How to read a full run:
#
# - **KL to teacher** is the number distillation optimises directly, so the
#   distilled student should win it. **Top-1 agreement** and the generated
#   samples tell you whether that matters for the text.
# - **Cross-entropy** is what the hard-label student optimises. If the
#   distilled student matches it there while winning on KL, the soft targets
#   were free information.
# - The sample questions are held-out teacher text only in the sense that
#   they come first in the corpus, which is the evaluation split.
# - The student has a quarter of the teacher's layers and a few hundred
#   steps on a narrow corpus. Expect it to imitate the teacher on these four
#   question types and little else. A general-purpose student needs a broad
#   corpus and far more steps.
#
# In smoke mode the teacher is random, its "answers" are noise, and three
# steps change little. The numbers only show that both runs and the
# measurement work.

# %% [markdown]
# ## Common pitfalls
#
# **DPO and ORPO**
#
# - **Prompts cut from the end.** A prompt longer than `max_prompt_length`
#   keeps its first tokens and loses the question, with no warning. Measure.
# - **No end-of-turn token in the responses.** The trainer tokenises the
#   strings as given.
# - **The padding token inside a response.** The response mask is "token is
#   not the pad token". For Qwen the pad token is `<|endoftext|>`; do not use
#   it as the terminator of a response.
# - **Reading the accuracy at step 0.** All margins are zero; the value is
#   rounding noise.
# - **Comparing raw log-probabilities of responses of different lengths.**
# - **Pairs that differ in more than you intend.** If the chosen answers are
#   also the correct ones and the rejected ones are wrong, you train
#   correctness and style at once and cannot tell them apart.
# - **`beta` in the wrong direction.** Larger is more conservative.
# - **A reference model with ORPO.** Pass `ref_model=None`.
#
# **Distillation**
#
# - **`bfloat16` weights.** Full fine-tuning steps round to nothing. Load the
#   models in `float32`.
# - **Padding.** `LogitStrategy` has no mask. Zero the logits of both models
#   and the labels at padded positions, as above.
# - **Label memory.** One-hot labels and the logits are each
#   `batch × length × vocabulary` floats. With this vocabulary, batch 8 and
#   50 tokens is about 240 MB per array, and several such arrays are alive
#   at once.
# - **`with_loss_fn`.** Not supported by `DistillationTrainer`; the strategy
#   defines the loss.
# - **Comparing training losses** of runs with different `alpha` or
#   temperature.
# - **Different vocabularies.** Teacher and student logits are matched index
#   by index. Two model families cannot be distilled this way.

# %% [markdown]
# ## Exercises
#
# 1. For `beta` in 0.05, 0.1 and 0.5, how large must $\delta$ be for the DPO
#    loss of a pair to fall below 0.1? What does that say about how far the
#    model moves from the reference?
# 2. `DPOTrainingConfig` has `label_smoothing`. With smoothing $s$, the loss
#    is $-(1-s)\log\sigma(\beta\delta) - s\log\sigma(-\beta\delta)$. Plot it
#    for $s = 0.1$ and find the $\delta$ at which it is smallest. When would
#    you want that?
# 3. `LogitStrategy` has `distill_top_k`: the KL term then uses only the
#    teacher's $k$ most likely tokens. On one held-out batch, compare the KL
#    term for $k = 0$ (all tokens), 10 and 100.
# 4. Swap `chosen` and `rejected` in the preference pairs and train again.
#    What happens to the reply length?
# 5. Train the distilled student with temperature 1 and with temperature 4.
#    Which one ends closer to the teacher?

# %% [markdown]
# ## Solutions
#
# Exercises 1 to 3 are solved below; 4 and 5 are reruns of the training
# cells.

# %%
# Exercise 1: -log(sigmoid(beta * delta)) < 0.1  <=>  delta > -log(exp(0.1) - 1) / beta
for beta in (0.05, 0.1, 0.5):
    needed = -np.log(np.expm1(0.1)) / beta
    assert np.isclose(dpo_loss(needed, 0.0, 0.0, 0.0, beta), 0.1)
    print(f"beta = {beta:4}: delta must exceed {needed:5.1f} nats")

# %% [markdown]
# The required $\delta$ scales as $1/\beta$. With a small $\beta$ the loss
# keeps asking for a larger gap between the two responses, and the only way
# to produce it is to move further from the reference.

# %%
# Exercise 2
def smoothed_dpo_loss(delta, beta, smoothing):
    return (1 - smoothing) * np.logaddexp(0.0, -beta * delta) + smoothing * np.logaddexp(0.0, beta * delta)


smoothed = smoothed_dpo_loss(deltas, 0.1, 0.1)
best_delta = deltas[np.argmin(smoothed)]
figure, axis = plt.subplots(figsize=(6, 3))
axis.plot(deltas, dpo_loss(deltas, 0.0, 0.0, 0.0, 0.1), label="no smoothing")
axis.plot(deltas, smoothed, label="label_smoothing = 0.1")
axis.axvline(best_delta, color="gray", linestyle=":")
axis.set(xlabel="delta (nats)", ylabel="loss", ylim=(0, 4), title="Label smoothing puts a minimum in the loss")
axis.legend(fontsize=8)
plt.tight_layout()
plt.show()
print(f"smallest at delta = {best_delta:.1f}; in closed form log((1 - s) / s) / beta = {np.log(0.9 / 0.1) / 0.1:.1f}")
assert abs(best_delta - np.log(0.9 / 0.1) / 0.1) <= 0.5

# %% [markdown]
# Without smoothing the loss falls for ever as $\delta$ grows. With
# smoothing it has a minimum and then rises: the model is told not to become
# too sure. That is useful when some pairs are mislabelled, which is common
# in preference data collected from people.

# %%
# Exercise 3
batch = distill_eval_batches[0]
with jax.set_mesh(mesh):
    student_logits = jit_forward(hard_student, jnp.asarray(batch.input_tokens), jnp.asarray(batch.input_mask))
    teacher_logits = jit_forward(teacher_model, jnp.asarray(batch.input_tokens), jnp.asarray(batch.input_mask))
labels = next_token_labels(jnp.asarray(batch.input_tokens), jnp.asarray(batch.input_mask))
kl_by_k = {}
for top_k in (0, 10, 100):
    strategy = strategies.LogitStrategy(forward_logits, forward_logits, next_token_labels,
                                        temperature=TEMPERATURE, alpha=0.5, distill_top_k=top_k)
    _, metrics = strategy.compute_loss(student_logits, teacher_logits, labels)
    kl_by_k[top_k] = float(metrics["distill/kl_div"])
    print(f"distill_top_k = {top_k:3d}: KL term {kl_by_k[top_k]:.4f}")
assert all(np.isfinite(value) and value >= -1e-6 for value in kl_by_k.values())

# %% [markdown]
# With `distill_top_k`, both distributions are renormalised over the
# teacher's top $k$ tokens before the KL. The term then ignores what the
# student does with the other 150,000 tokens, which removes the noisy tail of
# the teacher's distribution and leaves the cross-entropy term to keep that
# tail down. The three values are KLs between different pairs of
# distributions, so they are not expected to be ordered.

# %% [markdown]
# ## References
#
# - [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290): Rafailov et al., DPO.
# - [ORPO: Monolithic Preference Optimization without Reference Model](https://arxiv.org/abs/2403.07691): Hong et al.
# - [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531): Hinton et al., temperature and soft targets.
# - [DistilBERT, a distilled version of BERT](https://arxiv.org/abs/1910.01108): Sanh et al., a student initialised from the teacher's layers.
# - [Tunix on GitHub](https://github.com/google/tunix) and the [Tunix documentation](https://tunix.readthedocs.io/en/latest/): `DPOTrainer`, `DistillationTrainer`.
# - [Qwix on GitHub](https://github.com/google/qwix): LoRA.
# - [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct): the model card.

# %% [markdown]
# **This is the last notebook of the course.** You started with `jax.grad`
# on a scalar function and finished training language models in four
# different ways. From here, the same pieces scale up: a larger model from
# `AutoModel`, a mesh with more than one device (notebook 06), and your own
# environment or reward in place of the toy ones.
