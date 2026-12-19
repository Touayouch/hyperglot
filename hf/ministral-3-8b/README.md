---
license: apache-2.0
language:
- fr
- en
base_model:
- mistralai/Ministral-3-8B-Instruct-2512-BF16
- flaitenberger/economize-eagle3-Ministral-3-8B-Instruct-2512
pipeline_tag: text-generation
tags:
- eagle3
- speculative-decoding
- vllm
- french
- mistral
---

# Hyperglot — Ministral-3-8B drafter, French + English (branch `ministral-3-8b`)

**An EAGLE-3 draft model for [Ministral-3-8B-Instruct-2512](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16), adapted to French.** It speeds up Ministral generation in vLLM. The drafter only proposes tokens and the target verifies them, so the output does not change (up to fp16 rounding).

## Usage (vLLM)

```bash
vllm serve mistralai/Ministral-3-8B-Instruct-2512-BF16 --speculative-config \
  '{"method": "eagle3", "model": "Hassan-touayouch/hyperglot", "revision": "ministral-3-8b", "num_speculative_tokens": 3}'
```

On 2 × T4 (fp16, `--tensor-parallel-size 2`), we used `--gpu-memory-utilization 0.93 --max-model-len 3072` to leave room for the KV cache.

## Results

### Real speed (vLLM 0.35.0, 2 × T4, fp16, k = 3)

40 MT-Bench first-turn prompts per language, 256 new tokens, greedy.

| | French, batch 1 | French, batch 8 | English, batch 1 | English, batch 8 |
|---|---|---|---|---|
| Ministral alone | 25.9 tok/s | 170.1 tok/s | 26.0 tok/s | 165.4 tok/s |
| economize drafter | 28.7 (×1.11) | 140.2 (×0.82) | 40.1 (×1.54) | 191.5 (×1.16) |
| **This drafter** | **41.3 (×1.60)** | **196.2 (×1.15)** | **41.9 (×1.61)** | **201.1 (×1.22)** |

At batch 8 in French, the public drafter makes Ministral slower than no drafter. This one keeps it faster. At batch 1, all 40 texts per language were identical to plain generation.

### Acceptance length τ (MT-Bench, 80 prompts × 2 turns, 256 tokens)

| τ | economize (start point) | **This drafter** |
|---|---|---|
| French, k = 3 | 1.359 | **1.945** (+43%) |
| French, k = 5 | 1.374 | **2.029** (+48%) |
| English, k = 3 | 1.903 | **1.970** (+4%) |
| English, k = 5 | 1.968 | **2.066** (+5%) |

## How it was made

- **Start point:** [flaitenberger/economize-eagle3-Ministral-3-8B-Instruct-2512](https://huggingface.co/flaitenberger/economize-eagle3-Ministral-3-8B-Instruct-2512) (Apache 2.0), converted to the standard EAGLE-3 layout.
- **Draft vocabulary (32k tokens)** rebuilt from Ministral's own answers, half French and half English.
- **Data.** 15,000 French and 5,000 English prompts, all answered by Ministral itself (greedy). Same prompt sources as the `qwen3-4b` branch: [angeluriot/french_instruct](https://huggingface.co/datasets/angeluriot/french_instruct) (commercial-use sources only) and [UltraChat 200k](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k). MT-Bench prompts were removed.
- **Training.** Online EAGLE-3 training with training-time test over 3 steps, 1 epoch (1,250 steps), learning rate 6e-5, about 15 hours on 2 × T4 over two sessions. The drafter's MLP was kept frozen so that the optimizer fits in a T4's memory.

## Limitations

- Made for Ministral-3-8B-Instruct-2512 only.
- Gains are smaller than on Qwen3-4B. The frozen MLP likely limits them; a run without that constraint on a larger GPU would probably do better.
- Speeds were measured on T4 GPUs only. Evaluations use greedy decoding.

## License and credits

Apache 2.0. Built on Ministral 3 (Mistral AI, Apache 2.0), the economize drafter (Apache 2.0), EAGLE-3 (Li et al., 2025) and vLLM. Code: [github.com/Touayouch/hyperglot](https://github.com/Touayouch/hyperglot).
