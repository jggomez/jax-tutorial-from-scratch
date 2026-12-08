# %% [markdown]
# # 13 · LoRA and QLoRA fine-tuning
#
# **Goal.** Teach a small chat model a task it cannot do out of the box:
# turning a coffee order written in plain English into JSON with one exact
# schema. You will add LoRA adapters with Qwix, train them with Tunix's
# `PeftTrainer`, measure the result with an exact-match metric, quantize the
# frozen weights (QLoRA), and save the adapter.
#
# **Prerequisites.** Notebook 11 (LoRA written by hand) and notebook 12 (model
# loading, tokenizer, sampler).
#
# **Runtime.** L4 GPU, around 10 minutes. The smoke configuration uses a
# two-layer model with random weights and a few steps: it checks that the
# code runs and that the loss goes down, not that the task is learned.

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
import json
import tempfile
import time

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import optax
import qwix
from flax import nnx

import tunix
from tunix.models.automodel import AutoModel
from tunix.models.qwen2 import model as qwen2
from tunix.sft import peft_trainer
from tunix.sft import utils as sft_utils

SMOKE = os.environ.get("SMOKE") == "1"
print("tunix", metadata.version("google-tunix"), "| qwix", metadata.version("qwix"),
      "| jax", jax.__version__, "| flax", metadata.version("flax"))
print("devices", jax.devices())

# %% [markdown]
# ## The pieces
#
# **Supervised fine-tuning** of a language model is the training loop of
# notebook 10 started from pretrained weights: show the model a prompt
# followed by the answer you want, and minimise the cross-entropy of the next
# token.
#
# **LoRA** (notebook 11) freezes every pretrained matrix $W$ and trains a
# low-rank correction next to it, $W + \frac{\alpha}{r} A B$. **QLoRA** also
# stores the frozen $W$ in 4 bits per weight, so that a larger model fits in
# memory while the small adapter is trained in full precision.
#
# | Step | PyTorch ecosystem | JAX ecosystem |
# |---|---|---|
# | Describe the adapters | `peft.LoraConfig(r=, lora_alpha=, target_modules=)` | `qwix.LoraProvider(module_path=, rank=, alpha=)` |
# | Add them to the model | `peft.get_peft_model(model, config)` | `qwix.apply_lora_to_model(model, provider, ...)` |
# | 4-bit base weights | `BitsAndBytesConfig(load_in_4bit=True)` | `LoraProvider(..., weight_qtype="nf4")` |
# | Training loop | `transformers.Trainer` / `trl.SFTTrainer` | `tunix.PeftTrainer` |
#
# In notebook 11 you replaced layers by hand. Qwix does it without touching
# the model code: it runs the model once, intercepts the matrix products
# inside the modules whose path matches a regular expression, and attaches
# LoRA variables to them.

# %% [markdown]
# ## Model and tokenizer
#
# The loading code is the one from notebook 12.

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
    """Returns (model, tokenizer path). Smoke mode: a two-layer model with random weights."""
    if SMOKE:
        config = qwen2.ModelConfig(
            num_layers=2, vocab_size=151936, embed_dim=64, hidden_dim=128, num_heads=2, head_dim=32,
            num_kv_heads=1, rope_theta=1_000_000, norm_eps=1e-6, use_tied_embedding=True,
        )
        with jax.set_mesh(mesh):
            model = qwen2.Qwen2(config, rngs=nnx.Rngs(0))
        randomize_for_smoke(model)
        return model, MODEL_ID
    return AutoModel.from_pretrained(MODEL_ID, mesh)


base_model, tokenizer_path = load_model()
tokenizer = tunix.Tokenizer(
    tokenizer_type="huggingface", tokenizer_path=tokenizer_path, add_bos=False, add_eos=False
)


def count(model, variable_type=nnx.Param):
    return sum(leaf.size for leaf in jax.tree.leaves(nnx.state(model, variable_type)))


print(f"{type(base_model).__name__}: {count(base_model):,} parameters")

# %% [markdown]
# ## The task: coffee orders to JSON
#
# The data is generated, so there is nothing to download and the right answer
# is known exactly. Each example is an order in one of several phrasings and
# the JSON object that describes it.
#
# The schema is deliberately arbitrary: the keys are `item`, `size`, `milk`
# and `qty`, in that order, and the prompt does not mention them. A pretrained
# model can produce *some* JSON for an order, but it has no way to guess this
# one. Fine-tuning is how it learns your convention.

# %%
ITEMS = ("latte", "cappuccino", "espresso", "mocha", "flat white", "americano", "macchiato", "cortado")
SIZES = ("small", "medium", "large")
MILKS = ("whole", "oat", "almond", "soy")
NUMBER_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}
PHRASINGS = (
    "{count} {size} {item} with {milk} milk, please.",
    "Can I get {count} {size} {milk} milk {item}?",
    "I'd like {count} {item}, {size}, {milk} milk.",
    "{count} {item} please. Size {size}, {milk} milk.",
    "Hi! {size} {item} x {qty}, made with {milk} milk.",
)
SYSTEM_PROMPT = "You turn coffee orders into JSON."


def make_example(rng):
    item, size, milk = (str(rng.choice(options)) for options in (ITEMS, SIZES, MILKS))
    qty = int(rng.integers(1, 7))
    count_text = NUMBER_WORDS[qty] if rng.random() < 0.5 else str(qty)
    phrasing = str(rng.choice(PHRASINGS))
    order = phrasing.format(count=count_text, size=size, item=item, milk=milk, qty=qty)
    target = {"item": item, "size": size, "milk": milk, "qty": qty}
    return {"order": order, "target": target, "answer": json.dumps(target)}


def make_dataset(size, seed, exclude=()):
    rng = np.random.default_rng(seed)
    excluded = {example["order"] for example in exclude}
    examples, seen = [], set()
    while len(examples) < size:
        example = make_example(rng)
        if example["order"] not in seen and example["order"] not in excluded:
            seen.add(example["order"])
            examples.append(example)
    return examples


TRAIN_SIZE = 64 if SMOKE else 1200
EVAL_SIZE = 8 if SMOKE else 64
eval_examples = make_dataset(EVAL_SIZE, seed=1)
train_examples = make_dataset(TRAIN_SIZE, seed=0, exclude=eval_examples)
assert not {e["order"] for e in train_examples} & {e["order"] for e in eval_examples}

for example in train_examples[:4]:
    print(f"{example['order']:55s} -> {example['answer']}")
print(f"\ntrain: {len(train_examples)} | eval: {len(eval_examples)} (no order appears in both)")

# %% [markdown]
# The prompt is built with the chat template, as in notebook 12. The training
# text is the prompt followed by the answer and the end-of-turn token
# `<|im_end|>`. Including that token in the training text is what teaches the
# model to stop after the JSON.

# %%
def build_prompt(order):
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": order}]
    return tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)


def tokenize_example(example):
    prompt_tokens = tokenizer.encode(build_prompt(example["order"]))
    answer_tokens = tokenizer.encode(example["answer"]) + [tokenizer.eos_id()]
    return prompt_tokens, answer_tokens


print(build_prompt(train_examples[0]["order"]) + train_examples[0]["answer"] + tokenizer.decode([tokenizer.eos_id()]))

tokenized = [tokenize_example(example) for example in train_examples + eval_examples]
prompt_lengths = np.array([len(prompt) for prompt, _ in tokenized])
answer_lengths = np.array([len(answer) for _, answer in tokenized])
MAX_LENGTH = 80
assert (prompt_lengths + answer_lengths).max() <= MAX_LENGTH

figure, axis = plt.subplots(figsize=(6, 3))
bins = np.arange(0, MAX_LENGTH + 2, 2)
axis.hist(prompt_lengths, bins=bins, alpha=0.7, label="prompt")
axis.hist(answer_lengths, bins=bins, alpha=0.7, label="answer")
axis.hist(prompt_lengths + answer_lengths, bins=bins, alpha=0.7, label="prompt + answer")
axis.axvline(MAX_LENGTH, color="black", linestyle="--", label=f"MAX_LENGTH = {MAX_LENGTH}")
axis.set(xlabel="tokens", ylabel="examples", title="Sequence lengths")
axis.legend(fontsize=8)
plt.tight_layout()
plt.show()
print(f"longest prompt {prompt_lengths.max()} tokens | longest answer {answer_lengths.max()} | longest total "
      f"{(prompt_lengths + answer_lengths).max()}")

# %% [markdown]
# Look at the lengths before choosing `MAX_LENGTH`. JAX compiles for one
# fixed shape, so every batch is padded to it: too short and examples are cut
# off, too long and every step pays for padding.

# %% [markdown]
# ## The metric, and the model before training
#
# Loss says how training is going. It does not say whether the output is
# usable. The metric for this task is strict:
#
# - **valid JSON**: the generated text parses as a JSON object;
# - **exact match**: the parsed object equals the target, keys and values.

# %%
def make_sampler(model):
    return tunix.Sampler(
        transformer=model,
        tokenizer=tokenizer,
        cache_config=tunix.CacheConfig(
            cache_size=MAX_LENGTH + 16,
            num_layers=model.config.num_layers,
            num_kv_heads=model.config.num_kv_heads,
            head_dim=model.config.head_dim,
        ),
    )


def parse_json(text):
    try:
        parsed = json.loads(text.strip())
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def evaluate(model, examples, batch_size=8, show=0):
    sampler = make_sampler(model)
    max_new_tokens = int(answer_lengths.max()) + 4
    generated = []
    for start in range(0, len(examples), batch_size):
        prompts = [build_prompt(example["order"]) for example in examples[start : start + batch_size]]
        prompts += [prompts[-1]] * (batch_size - len(prompts))               # keep one batch shape
        output = sampler(input_strings=prompts, max_generation_steps=max_new_tokens,
                         max_prompt_length=int(prompt_lengths.max()))
        generated.extend(output.text)
    generated = generated[: len(examples)]
    parsed = [parse_json(text) for text in generated]
    for example, text in list(zip(examples, generated))[:show]:
        print(f"  order : {example['order']}\n  model : {text!r}\n  target: {example['answer']}\n")
    return {
        "valid JSON": float(np.mean([p is not None for p in parsed])),
        "exact match": float(np.mean([p == example["target"] for p, example in zip(parsed, examples)])),
    }


assert parse_json(' {"item": "latte", "qty": 2} ') == {"item": "latte", "qty": 2}
assert parse_json("Sure! Here is the JSON") is None and parse_json("[1, 2]") is None

results = {"before": evaluate(base_model, eval_examples, show=2)}
print(results["before"])

# %% [markdown]
# Read the two samples. The pretrained model answers in its own way: its own
# key names, sometimes with text around the JSON. (The random smoke model
# prints noise.) Exact match is the number to move.

# %% [markdown]
# ## Adding LoRA with Qwix
#
# `LoraProvider` holds the settings. `module_path` is a regular expression
# matched against the path of each module in the model. Qwen2's layers are
# named:
#
# | Module | Role |
# |---|---|
# | `q_proj`, `k_proj`, `v_proj`, `o_proj` | attention projections |
# | `gate_proj`, `up_proj`, `down_proj` | the MLP |
#
# `apply_lora_to_model` needs example inputs, because it traces one forward
# pass to find the matrix products to adapt. `get_model_input()` returns a
# tiny dummy batch for that purpose.

# %%
LORA_RANK = 8 if SMOKE else 16
LORA_ALPHA = 2.0 * LORA_RANK
ATTENTION_ONLY = ".*q_proj|.*k_proj|.*v_proj|.*o_proj"
ALL_PROJECTIONS = ATTENTION_ONLY + "|.*gate_proj|.*up_proj|.*down_proj"


def add_lora(model, module_path=ALL_PROJECTIONS, rank=LORA_RANK, alpha=LORA_ALPHA, seed=0, **quantization):
    provider = qwix.LoraProvider(module_path=module_path, rank=rank, alpha=alpha, **quantization)
    with jax.set_mesh(mesh):
        return qwix.apply_lora_to_model(model, provider, rngs=nnx.Rngs(seed), **model.get_model_input())


lora_model = add_lora(base_model)

print("LoRA variables in the first layer:")
for path, value in nnx.iter_graph(lora_model):
    if isinstance(value, nnx.LoRAParam) and path[:2] == ("layers", 0):
        print(f"  {'.'.join(map(str, path)):40s} {value.shape}")

print("\nbase model has LoRA:", sft_utils.is_lora_enabled(base_model),
      "| new model has LoRA:", sft_utils.is_lora_enabled(lora_model))

# %% [markdown]
# Three things to notice.
#
# - The function returns a **new model**. `base_model` is unchanged and still
#   has no LoRA variables.
# - The adapters are of type `nnx.LoRAParam`, a subclass of `nnx.Param`.
#   Selecting them by type is how the trainer freezes everything else
#   (the filters of notebook 11).
# - `B` starts at zero, so the new model computes exactly what the base model
#   computes. The next cell checks it.

# %%
def logits_for(model, text):
    tokens = np.array([tokenizer.encode(text)], np.int32)
    mask = np.ones_like(tokens, dtype=bool)
    with jax.set_mesh(mesh):
        logits, _ = model(tokens, sft_utils.build_positions_from_mask(mask), None, sft_utils.make_causal_attn_mask(mask))
    return np.asarray(logits[0], np.float32)


probe = build_prompt(eval_examples[0]["order"])
base_logits = logits_for(base_model, probe)
difference = np.abs(logits_for(lora_model, probe) - base_logits).max()
print(f"max logit difference between base and LoRA model before training: {difference:.2e}")
assert difference < 1e-3

# %% [markdown]
# ### How many parameters are trained
#
# For a matrix of shape `(in, out)`, LoRA adds `rank x (in + out)` values.
# The cost depends on the rank and on which modules you adapt.

# %%
total_base = count(base_model)
variants = {}
for label, module_path in (("attention", ATTENTION_ONLY), ("attention + MLP", ALL_PROJECTIONS)):
    for rank in (4, 16, 64):
        variants[f"{label}\nrank {rank}"] = count(add_lora(base_model, module_path, rank=rank), nnx.LoRAParam)

figure, axis = plt.subplots(figsize=(8, 3.4))
bars = axis.bar(list(variants), [100 * value / total_base for value in variants.values()],
                color=["tab:blue"] * 3 + ["tab:orange"] * 3)
axis.bar_label(bars, labels=[f"{value / 1e6:.2f} M" for value in variants.values()], fontsize=8)
axis.margins(y=0.15)
axis.set(ylabel="trainable parameters\n(% of the base model)", title="Cost of LoRA by rank and by adapted modules")
axis.tick_params(axis="x", labelsize=8)
plt.tight_layout()
plt.show()

trainable = count(lora_model, nnx.LoRAParam)
print(f"this notebook: rank {LORA_RANK}, attention + MLP -> {trainable:,} trainable parameters "
      f"({100 * trainable / total_base:.2f}% of {total_base:,})")

# %% [markdown]
# ## Batches and the loss
#
# `PeftTrainer` accepts any pytree as a batch. Two functions connect your
# data to the model:
#
# - `with_gen_model_input_fn(fn)`: `fn(batch)` returns the keyword arguments
#   of the loss function. This is where positions and the attention mask are
#   built.
# - `with_loss_fn(fn)`: `fn(model, **those_arguments)` returns the loss.
#
# The **default loss** is the next-token cross-entropy over every non-padding
# token, prompt included. For instruction tuning that spends part of the
# gradient on predicting the system prompt and the user's order, which is not
# what you want the model to learn. The loss below counts only the answer
# tokens, through a `completion_mask`.

# %%
BATCH_SIZE = 4 if SMOKE else 8


def encode_batch(examples):
    tokens = np.full((len(examples), MAX_LENGTH), tokenizer.pad_id(), np.int32)
    input_mask = np.zeros((len(examples), MAX_LENGTH), bool)
    completion_mask = np.zeros((len(examples), MAX_LENGTH), bool)
    for row, example in enumerate(examples):
        prompt_tokens, answer_tokens = tokenize_example(example)
        length = len(prompt_tokens) + len(answer_tokens)
        tokens[row, :length] = prompt_tokens + answer_tokens
        input_mask[row, :length] = True
        completion_mask[row, len(prompt_tokens) : length] = True
    return {"input_tokens": tokens, "input_mask": input_mask, "completion_mask": completion_mask}


def batches(examples, steps=None, seed=0):
    """Shuffled batches; repeats the data for as many steps as requested."""
    rng = np.random.default_rng(seed)
    produced = 0
    while steps is None or produced < steps:
        order = rng.permutation(len(examples)) if steps is not None else np.arange(len(examples))
        for start in range(0, len(order) - BATCH_SIZE + 1, BATCH_SIZE):
            yield encode_batch([examples[index] for index in order[start : start + BATCH_SIZE]])
            produced += 1
            if steps is not None and produced == steps:
                return
        if steps is None:
            return


def gen_model_input(batch):
    mask = batch["input_mask"]
    return {
        "input_tokens": batch["input_tokens"],
        "positions": sft_utils.build_positions_from_mask(mask),
        "attention_mask": sft_utils.make_causal_attn_mask(mask),
        "completion_mask": batch["completion_mask"],
    }


def completion_loss(model, input_tokens, positions, attention_mask, completion_mask):
    logits, _ = model(input_tokens, positions, None, attention_mask)
    losses = optax.softmax_cross_entropy_with_integer_labels(logits[:, :-1], input_tokens[:, 1:])
    weights = completion_mask[:, 1:].astype(losses.dtype)       # position t predicts token t + 1
    return (losses * weights).sum() / weights.sum()


example_batch = encode_batch(train_examples[:1])
row = example_batch["input_tokens"][0]
print("counted in the loss:", repr(tokenizer.decode(row[example_batch["completion_mask"][0]].tolist())))
print("padding tokens     :", int((~example_batch["input_mask"][0]).sum()), "of", MAX_LENGTH)

# %% [markdown]
# ## Training with `PeftTrainer`
#
# The trainer takes the model, an Optax optimizer and a `TrainingConfig`.
# When the model has LoRA variables it trains only those; otherwise it trains
# every parameter. It compiles the train and eval steps, runs the evaluation
# set every `eval_every_n_steps`, and records metrics.

# %%
MAX_STEPS = 30 if SMOKE else 300
EVAL_EVERY = 10 if SMOKE else 50
LEARNING_RATE = 1e-2 if SMOKE else 2e-4      # the random smoke model needs large steps to move at all

schedule = optax.warmup_cosine_decay_schedule(0.0, LEARNING_RATE, max(1, MAX_STEPS // 10), MAX_STEPS)
optimizer = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(schedule, weight_decay=0.01))

trainer = tunix.PeftTrainer(
    lora_model, optimizer, tunix.TrainingConfig(eval_every_n_steps=EVAL_EVERY, max_steps=MAX_STEPS)
)
trainer = trainer.with_gen_model_input_fn(gen_model_input).with_loss_fn(completion_loss)

frozen_before = np.asarray(lora_model.layers[0].attn.q_proj.w[...], np.float32).copy()
eval_batches = list(batches(eval_examples))

start = time.perf_counter()
with jax.set_mesh(mesh):
    trainer.train(batches(train_examples, steps=MAX_STEPS), eval_batches)
training_seconds = time.perf_counter() - start
print(f"{trainer.train_steps} steps in {training_seconds:.0f} s")

# %% [markdown]
# The trainer keeps every logged value in `trainer.metrics_logger`. The first
# argument of `get_metric_history` is the metrics prefix, empty by default;
# the last one is the mode, `"train"` or `"eval"`.

# %%
train_loss = np.asarray(trainer.metrics_logger.get_metric_history("", "loss", "train"), np.float32)
eval_loss = np.asarray(trainer.metrics_logger.get_metric_history("", "loss", "eval"), np.float32)
print(f"train loss: first {train_loss[0]:.3f} -> last {train_loss[-1]:.3f} ({len(train_loss)} values)")
print("eval loss :", np.round(eval_loss, 3))

figure, axis = plt.subplots(figsize=(6.5, 3.4))
axis.plot(np.arange(1, len(train_loss) + 1), train_loss, alpha=0.6, label="train (every step)")
eval_steps = np.arange(len(eval_loss)) * EVAL_EVERY          # the first evaluation runs before any training
axis.plot(eval_steps, eval_loss, marker="o", label="eval")
axis.set_yscale("log")
axis.set(xlabel="training step", ylabel="loss on answer tokens (log scale)", title="LoRA fine-tuning")
axis.legend()
plt.tight_layout()
plt.show()

assert eval_loss[-1] < eval_loss[0], "the eval loss should go down"
np.testing.assert_array_equal(frozen_before, np.asarray(lora_model.layers[0].attn.q_proj.w[...], np.float32))
assert float(jnp.abs(lora_model.layers[0].attn.q_proj.w_lora_b[...]).max()) > 0
print("frozen weight unchanged: True | LoRA B moved away from zero: True")

# %% [markdown]
# The first evaluation point is the model before any update. The asserts
# confirm what "parameter-efficient" means here: the pretrained matrix is
# bit-for-bit the same, and only the adapters moved.
#
# ## The model after training

# %%
results["after LoRA"] = evaluate(lora_model, eval_examples, show=2)
print(results["after LoRA"])

if not SMOKE:
    assert results["after LoRA"]["exact match"] > 0.9
    assert results["after LoRA"]["exact match"] > results["before"]["exact match"]

# %%
figure, axis = plt.subplots(figsize=(5.5, 3.4))
metrics = ("valid JSON", "exact match")
positions = np.arange(len(metrics))
for offset, (label, row) in zip((-0.2, 0.2), results.items()):
    bars = axis.bar(positions + offset, [row[metric] for metric in metrics], width=0.4, label=label)
    axis.bar_label(bars, fmt="%.2f", fontsize=8)
axis.set_xticks(positions, metrics)
axis.set(ylim=(0, 1.15), ylabel="fraction of eval orders", title="Before and after fine-tuning")
axis.legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# The evaluation orders were never seen in training, so a high exact match
# means the model learned the mapping and the schema, not a list of strings.
# The data is simple on purpose; expect the full run to get nearly every
# order right. In smoke mode both bars stay at zero: a random two-layer model
# does not learn JSON in 30 steps.

# %% [markdown]
# ## QLoRA: 4-bit frozen weights
#
# Add `weight_qtype="nf4"` to a LoRA rule and Qwix stores each matrix it
# adapts as 4-bit codes plus a small table of scales. **NF4** ("normal float")
# places its 16 levels where normally distributed weights are dense.
# `tile_size` is the number of weights that share one scale.
#
# The adapters stay in full precision and train as before. Quantization
# changes the base model slightly, and the adapters learn on top of that
# changed model.
#
# ### A limitation in Tunix 0.1.8
#
# Quantizing every adapted module of Qwen2 does not work. The model can be
# built, and the first forward pass fails:

# %%
everything_quantized = add_lora(base_model, weight_qtype="nf4", tile_size=32 if SMOKE else 256)
try:
    logits_for(everything_quantized, "hello")
    print("no error: this version of Tunix accepts quantized attention projections")
except TypeError as error:
    print("TypeError:", str(error)[:160])
del everything_quantized

# %% [markdown]
# The attention projections of Qwen2 are a custom `Einsum` module that casts
# its weight with `jnp.astype` before using it. A quantized weight is not a
# plain array, so the cast fails. The MLP projections are standard
# `nnx.Linear` layers, which Qwix handles.
#
# The MLP holds most of the weights outside the embedding (notebook 12), so
# the practical setup is two rules: quantize the MLP matrices, and keep the
# attention matrices in full precision. Both get adapters.

# %%
MLP_ONLY = ".*gate_proj|.*up_proj|.*down_proj"


def add_qlora(model, rank=LORA_RANK, alpha=LORA_ALPHA, tile_size=32 if SMOKE else 256, seed=0):
    provider = qwix.LoraProvider([
        qwix.LoraRule(module_path=MLP_ONLY, rank=rank, alpha=alpha, weight_qtype="nf4", tile_size=tile_size),
        qwix.LoraRule(module_path=ATTENTION_ONLY, rank=rank, alpha=alpha),
    ])
    with jax.set_mesh(mesh):
        return qwix.apply_lora_to_model(model, provider, rngs=nnx.Rngs(seed), **model.get_model_input())


qlora_model = add_qlora(base_model)

print("variables of one quantized MLP projection:")
for path, value in nnx.iter_graph(qlora_model):
    if isinstance(value, nnx.Variable) and path[:4] == ("layers", 0, "mlp", "gate_proj"):
        print(f"  {'.'.join(map(str, path)):46s} {type(value).__name__:10s} {str(value.dtype):8s} {value.shape}")


def mlp_weight_megabytes(model):
    """Memory held by the frozen MLP matrices, as JAX stores them."""
    total = 0
    for path, value in nnx.iter_graph(model):
        if isinstance(value, nnx.Variable) and "mlp" in path and not isinstance(value, nnx.LoRAParam):
            total += value[...].nbytes
    return total / 1e6


storage = {"LoRA": mlp_weight_megabytes(lora_model), "QLoRA (NF4)": mlp_weight_megabytes(qlora_model)}
quantization_error = np.abs(logits_for(qlora_model, probe) - base_logits).max()
print(f"\nfrozen MLP weights: {storage['LoRA']:.2f} MB -> {storage['QLoRA (NF4)']:.2f} MB "
      f"({storage['LoRA'] / storage['QLoRA (NF4)']:.1f}x smaller)")
print(f"max logit change caused by quantization, before any training: {quantization_error:.3f}")
assert storage["QLoRA (NF4)"] < storage["LoRA"]
assert quantization_error > 0

# %% [markdown]
# Two honest notes on these numbers.
#
# - The ratio is measured from the arrays as JAX holds them. Each 4-bit code
#   occupies one byte in memory, so the saving is about 2x against 16-bit
#   weights and about 4x against 32-bit weights, not the 4x or 8x that
#   counting bits suggests. The print above shows the ratio for the dtype your
#   model was loaded with.
# - The logit change is not zero. QLoRA trades a small error in the base
#   model for memory.
#
# Training is the same call. A short run shows the loss going down from the
# quantized starting point.

# %%
QLORA_STEPS = 10 if SMOKE else 100
qlora_trainer = tunix.PeftTrainer(
    qlora_model,
    optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(LEARNING_RATE, weight_decay=0.01)),
    tunix.TrainingConfig(eval_every_n_steps=QLORA_STEPS, max_steps=QLORA_STEPS),
)
qlora_trainer = qlora_trainer.with_gen_model_input_fn(gen_model_input).with_loss_fn(completion_loss)
with jax.set_mesh(mesh):
    qlora_trainer.train(batches(train_examples, steps=QLORA_STEPS, seed=1), eval_batches)

qlora_eval_loss = np.asarray(qlora_trainer.metrics_logger.get_metric_history("", "loss", "eval"), np.float32)
print("QLoRA eval loss before and after:", np.round(qlora_eval_loss, 3))
assert qlora_eval_loss[-1] < qlora_eval_loss[0]

# %% [markdown]
# For a 0.5 B model on a 24 GB GPU, QLoRA is not needed. It starts to matter
# when the base model alone fills most of the memory.

# %% [markdown]
# ## Saving and loading the adapter
#
# The result of the training is the set of `LoRAParam` arrays: megabytes,
# against a gigabyte for the model. Save them as a flat dictionary of named
# arrays in a `safetensors` file. To load: build the base model, add LoRA
# with the **same settings**, and write the arrays back.
#
# (`TrainingConfig(checkpoint_root_directory=...)` makes the trainer write
# Orbax checkpoints during training and resume from them. That is for
# interrupted runs; a single file is easier to share.)

# %%
from safetensors.numpy import load_file, save_file


def lora_arrays(model):
    return {
        ".".join(map(str, path)): np.asarray(value[...], np.float32)
        for path, value in nnx.iter_graph(model)
        if isinstance(value, nnx.LoRAParam)
    }


def load_lora_arrays(model, arrays):
    for path, value in nnx.iter_graph(model):
        if isinstance(value, nnx.LoRAParam):
            array = arrays[".".join(map(str, path))]
            assert value.shape == array.shape
            value[...] = jnp.asarray(array, value.dtype)


adapter_path = os.path.join(tempfile.mkdtemp(), "coffee_orders_lora.safetensors")
save_file(lora_arrays(lora_model), adapter_path)
print(f"adapter file: {os.path.getsize(adapter_path) / 1e6:.2f} MB, {len(lora_arrays(lora_model))} arrays")

restored_model = add_lora(base_model, seed=123)               # different seed: A starts different, B at zero
load_lora_arrays(restored_model, load_file(adapter_path))
restored_difference = np.abs(logits_for(restored_model, probe) - logits_for(lora_model, probe)).max()
print(f"max logit difference between trained and restored model: {restored_difference:.2e}")
assert restored_difference < 1e-3

# %% [markdown]
# ## Common pitfalls
#
# - **A `module_path` that matches nothing.** No error is raised, and you get
#   a model without adapters; the trainer then trains *all* parameters. Check
#   `sft_utils.is_lora_enabled(model)` and the trainable count.
# - **Training on the prompt.** The default loss includes prompt tokens. Use
#   a completion mask for instruction data.
# - **Leaving out the end-of-turn token** in the training text. The model
#   never learns to stop and generates until the token limit.
# - **`MAX_LENGTH` too small.** Truncated answers train the model to produce
#   truncated answers. Plot the lengths first.
# - **Evaluating by loss only.** A low loss and a wrong JSON key can coexist.
#   Measure the thing you need.
# - **Loading an adapter into a model built with other LoRA settings.** Rank
#   and `module_path` must match; the shape assert in `load_lora_arrays`
#   catches the rank, a missing key catches the modules.
# - **`weight_qtype="nf4"` on Qwen2's attention projections.** It fails at
#   the first forward pass in Tunix 0.1.8. Quantize the MLP modules only.
# - **A mesh with `Explicit` axes.** See notebook 12: Tunix needs `Auto`.
# - **Calling `trainer.train` twice on one trainer.** It stops at
#   `max_steps`, so the second call does nothing. Build a new trainer.

# %% [markdown]
# ## Exercises
#
# 1. Check the claim about the default loss: compute the share of non-padding
#    tokens in a batch that belong to the answer.
# 2. Train with rank 2 and with attention modules only. How far does exact
#    match drop?
# 3. Add a new phrasing to the evaluation set only (for example "Two oat
#    lattes, large, to go.") and measure how the fine-tuned model handles a
#    format it never saw.
# 4. Merge the adapters into a copy of the base model, as in notebook 11,
#    and compare its logits with the adapter model.
# 5. Train the adapters with the default loss (`TrainingInput` and no
#    `with_loss_fn`) and compare exact match after the same number of steps.

# %% [markdown]
# ## Solutions
#
# Exercises 1 and 4 are solved below. The others are reruns of cells above
# with one setting changed.

# %%
# Exercise 1
batch = encode_batch(train_examples[:BATCH_SIZE])
answer_share = batch["completion_mask"].sum() / batch["input_mask"].sum()
print(f"answer tokens: {100 * answer_share:.0f}% of the non-padding tokens")
print("the default loss would spend the rest of its signal on the prompt")

# %%
# Exercise 4: merge every adapter into a copy of the base model.
# For any adapted weight W, LoRA adds (alpha / rank) * A @ B, where the last axis of A and the
# first axis of B are the rank. np.tensordot(A, B, axes=1) contracts exactly those two axes.
merged_model = nnx.clone(base_model)
merged = 0
for path, value in nnx.iter_graph(lora_model):
    if isinstance(value, nnx.LoRAParam) and str(path[-1]).endswith("_lora_a"):
        module = merged_model
        for name in path[:-1]:
            module = module[name] if isinstance(name, int) else getattr(module, name)
        weight_name = str(path[-1]).removesuffix("_lora_a")
        lora_module = lora_model
        for name in path[:-1]:
            lora_module = lora_module[name] if isinstance(name, int) else getattr(lora_module, name)
        lora_b = getattr(lora_module, weight_name + "_lora_b")
        delta = (LORA_ALPHA / LORA_RANK) * np.tensordot(
            np.asarray(value[...], np.float32), np.asarray(lora_b[...], np.float32), axes=1
        )
        weight = getattr(module, weight_name)
        weight[...] = (np.asarray(weight[...], np.float32) + delta).astype(weight.dtype)
        merged += 1

merge_difference = np.abs(logits_for(merged_model, probe) - logits_for(lora_model, probe)).max()
print(f"merged {merged} matrices | LoRA variables left: {count(merged_model, nnx.LoRAParam)} "
      f"| max logit difference to the adapter model: {merge_difference:.2e}")
assert merged > 0 and count(merged_model, nnx.LoRAParam) == 0

# %% [markdown]
# The merged model has the original architecture and no extra variables. The
# logit difference is rounding: tiny in float32, larger when the base
# weights are stored in bfloat16, where adding a small update to a 16-bit
# weight loses precision. That loss is the reason adapters are usually kept
# separate during training and merged only for deployment.

# %% [markdown]
# ## References
#
# - [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685): Hu et al.
# - [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314): Dettmers et al., NF4 quantization and training adapters on a 4-bit model.
# - [Qwix on GitHub](https://github.com/google/qwix) and the [Qwix documentation](https://qwix.readthedocs.io/en/latest/): the quantization and LoRA library used here.
# - [Tunix on GitHub](https://github.com/google/tunix) and the [Tunix documentation](https://tunix.readthedocs.io/en/latest/): `PeftTrainer`.
# - [Flax API: LoRA](https://flax.readthedocs.io/en/latest/api_reference/flax.nnx/nn/lora.html): `nnx.LoRAParam`, the variable type the trainer selects.
# - [Optax optimizers](https://optax.readthedocs.io/en/latest/api/optimizers.html): `adamw` and the schedules.
# - [Safetensors](https://huggingface.co/docs/safetensors/index): the adapter file format.
# - [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct): the model card.

# %% [markdown]
# **Next:** [14 · GRPO and reward functions](../14_grpo_reward_functions/14_grpo_reward_functions.ipynb)
