---
license: apache-2.0
language:
- de
- en
base_model:
- Qwen/Qwen3-4B
- AngelSlim/Qwen3-4B_eagle3
pipeline_tag: text-generation
tags:
- eagle3
- speculative-decoding
- vllm
- german
- qwen3
---

# Hyperglot — Qwen3-4B drafter, German + English (branch `qwen3-4b-de`)

**An EAGLE-3 draft model for [Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B), adapted to German.** It speeds up Qwen3-4B generation in vLLM. The drafter only proposes tokens and the target verifies them, so the output does not change (up to fp16 rounding).

## Usage (vLLM)

```bash
vllm serve Qwen/Qwen3-4B --speculative-config \
  '{"method": "eagle3", "model": "Hassan-touayouch/hyperglot", "revision": "qwen3-4b-de", "num_speculative_tokens": 3}'
```

## Results

### Real speed (vLLM 0.34.0, 1 × T4, fp16, k = 3)

40 MT-Bench first-turn prompts in German, 256 new tokens, greedy.

| | German, batch 1 | German, batch 8 |
|---|---|---|
| Qwen3-4B alone | 15.7 tok/s | 140.9 tok/s |
| AngelSlim drafter | 28.1 tok/s (×1.79) | 126.1 tok/s (×0.89) |
| Hyperglot French drafter (`qwen3-4b`) | 33.4 tok/s (×2.13) | 150.1 tok/s (×1.07) |
| **This drafter** | **49.1 tok/s (×3.12)** | **224.6 tok/s (×1.59)** |

In English, this drafter runs at 52.7 tok/s (batch 1) and 234.2 tok/s (batch 8).

### Acceptance length τ (MT-Bench, 80 prompts × 2 turns, 256 tokens, k = 5)

| τ | AngelSlim (start point) | **This drafter** | Difference [95% CI] |
|---|---|---|---|
| German | 1.496 | **2.578** | +1.083 [+1.034; +1.132] (+72%) |
| English | 2.247 | **2.826** | +0.580 [+0.529; +0.634] |

The German MT-Bench prompts were reviewed and corrected before use (see the project report).

## How it was made

Same recipe as the French drafter, with German in place of French.

- **Start point:** [AngelSlim/Qwen3-4B_eagle3](https://huggingface.co/AngelSlim/Qwen3-4B_eagle3) (Apache 2.0).
- **Draft vocabulary (32k tokens)** rebuilt from Qwen3-4B's own answers, half German and half English, and grafted onto the trained layer.
- **Data.** 13,500 German and 5,000 English prompts, all answered by Qwen3-4B itself (greedy, non-thinking mode). MT-Bench prompts were removed.
  - German prompts: [Dolly 15k German](https://huggingface.co/datasets/argilla/databricks-dolly-15k-curated-multilingual) (CC BY-SA 3.0), [OASST2](https://huggingface.co/datasets/OpenAssistant/oasst2) (Apache 2.0), [Aya Dataset](https://huggingface.co/datasets/CohereForAI/aya_dataset) (Apache 2.0), [UltraChat DE](https://huggingface.co/datasets/bjoernp/ultrachat_de) (MIT), and UltraChat prompts translated into German by Qwen3-4B.
  - English prompts: [UltraChat 200k](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k) (MIT).
- **Training.** Online EAGLE-3 training with training-time test over 3 steps, 1 epoch, learning rate 6e-5, on 2 × T4. The time budget stopped it at step 1,142 of 1,157.

## Limitations

- Made for Qwen/Qwen3-4B in non-thinking mode only.
- Speeds were measured on a T4 with vLLM 0.34. Newer vLLM versions make the base model faster, so the speed-up ratio will be lower (see the `qwen3-4b` branch).
- Evaluations use greedy decoding.

## License and credits

Apache 2.0. Built on Qwen3-4B, AngelSlim/Qwen3-4B_eagle3, EAGLE-3 (Li et al., 2025) and vLLM. Code: [github.com/Touayouch/hyperglot](https://github.com/Touayouch/hyperglot).
