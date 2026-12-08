# 12 · Tunix tour and inference

You load a pretrained chat model (Qwen2.5-0.5B-Instruct) with Tunix, look at what it is made of, and generate text with it. Along the way you build the mesh that every Tunix model needs, count where the parameters are, format prompts with the chat template, run one forward pass by hand, and then use `tunix.Sampler` with its KV cache: greedy decoding against sampling, batching, compile time against steady-state time, and a trap with random seeds that matters for the reinforcement learning labs.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jggomez/jax-tutorial-from-scratch/blob/main/12_tunix_tour_and_inference/12_tunix_tour_and_inference.ipynb)

| | |
|---|---|
| **Part** | 3 · Tunix |
| **Runtime** | L4 |
| **Prerequisites** | Notebooks 05 (pytrees and state), 06 (sharding), 07 (Flax NNX) and 10 (transformers and the KV cache) |
| **Verification status** | run (CPU) |

## Files
- [`12_tunix_tour_and_inference.ipynb`](12_tunix_tour_and_inference.ipynb): the lab notebook.
- [`THEORY.md`](THEORY.md): the theory behind the lab, with derivations, diagrams and references.
- [`figures/`](figures/): the figures used in `THEORY.md` and the script that draws them.

## What the notebook covers
- **Install**: pins `google-tunix==0.1.8` with a JAX version in its supported range.
- **What Tunix is**: how it builds on Flax NNX, Optax, Qwix, Orbax and the JAX mesh, and which class does which post-training task.
- **The mesh**: the `("fsdp", "tp")` axes and why their type must be `Auto`.
- **Loading the model**: `AutoModel.from_pretrained`, the config (grouped-query attention, tied embeddings) and a plot of where the parameters are.
- **The tokenizer and the chat template**: `tunix.Tokenizer`, special tokens, `apply_chat_template` with `add_generation_prompt=True`.
- **One forward pass by hand**: the four model inputs, next-token logits, and the effect of temperature on the distribution.
- **The sampler**: `tunix.Sampler`, `CacheConfig`, its main arguments, greedy decoding checked against the hand-made forward pass, and the cache size as a hard limit.
- **Sampling, and the seed trap**: `top_p` switches sampling on; without `seed` every call uses key 0; a `SeededSampler` wrapper.
- **Speed: compilation and batching**: one compilation per shape, and throughput against batch size.
- **Common pitfalls, exercises and solutions**: top-k filtering by hand and log-probabilities of greedy and sampled answers.

## How to run
**Colab.** Open the notebook with the badge, choose an L4 GPU runtime and run from the top. The lab pins `google-tunix` 0.1.8. The first cell installs it together with a compatible JAX and then asks you to **restart the runtime** (Runtime > Restart session); after the restart, run the notebook again from the top.

**Local.** The Tunix labs do not use the main `uv` environment. From the repository root run `sh tools/setup_tunix_env.sh`, which creates `.venv-tunix`, and start Jupyter from that environment. The model is a download of about 1 GB and needs no access request. The notebook also runs on a CPU, slowly.

## What has and has not been verified
This notebook was executed end to end at full size, with the pretrained model, on an Apple Silicon CPU, and its checks passed. It has not been run on Colab or on any GPU, so the L4 runtime estimate and the GPU behaviour described for the timing plots (a first call much slower than the second) are not verified. With `SMOKE=1` the model is replaced by a two-layer copy with random weights: the code paths are the same and the generated text is noise.

---
Previous: [11 · Transfer learning with a Vision Transformer](../11_vit_transfer_learning/README.md) | Next: [13 · LoRA and QLoRA fine-tuning](../13_lora_qlora_finetuning/README.md)
