---
license: apache-2.0
language:
- fr
- en
- de
base_model:
- Qwen/Qwen3-4B
- mistralai/Ministral-3-8B-Instruct-2512-BF16
pipeline_tag: text-generation
tags:
- eagle3
- speculative-decoding
- vllm
- multilingual
---

# Hyperglot

Language-adapted EAGLE-3 draft models for faster inference beyond English.

Public EAGLE-3 drafters are trained almost only on English, so in other languages they accept far fewer tokens. Hyperglot drafters are retrained on answers from the target model itself, with a draft vocabulary built for the language. They run in vLLM unchanged.

**One repository, one drafter per branch.** Pick the branch that matches your model and language:

| Branch (`revision`) | Target model | Languages |
|---|---|---|
| [`qwen3-4b`](https://huggingface.co/Hassan-touayouch/hyperglot/tree/qwen3-4b) | Qwen/Qwen3-4B | French, English |
| [`qwen3-4b-de`](https://huggingface.co/Hassan-touayouch/hyperglot/tree/qwen3-4b-de) | Qwen/Qwen3-4B | German, English |
| [`ministral-3-8b`](https://huggingface.co/Hassan-touayouch/hyperglot/tree/ministral-3-8b) | mistralai/Ministral-3-8B-Instruct-2512 | French, English |

Only the chosen branch is downloaded.

## Usage (vLLM)

```bash
vllm serve Qwen/Qwen3-4B --speculative-config \
  '{"method": "eagle3", "model": "Hassan-touayouch/hyperglot", "revision": "qwen3-4b", "num_speculative_tokens": 3}'
```

To use another drafter, change the target model and the `revision`.

## Results

Speed-up over the target alone, vLLM 0.35, Tesla T4, fp16, batch 1 (40 MT-Bench prompts per language).

| | French | English | Best public drafter tested, French |
|---|---|---|---|
| Qwen3-4B + `qwen3-4b` | **×1.91** | ×2.02 | ×1.47 (DeepSeek DSpark) |
| Ministral-3-8B + `ministral-3-8b` | **×1.60** | ×1.61 | ×1.11 (economize) |

Each branch has its own card with full results, training details and limitations.

## Links

- Code, training tool and report: [github.com/Touayouch/hyperglot](https://github.com/Touayouch/hyperglot)
- License: Apache 2.0. Built on EAGLE-3 (Li et al., 2025), vLLM, Qwen3, Ministral 3, and the public drafters [AngelSlim/Qwen3-4B_eagle3](https://huggingface.co/AngelSlim/Qwen3-4B_eagle3) and [flaitenberger/economize-eagle3-Ministral-3-8B-Instruct-2512](https://huggingface.co/flaitenberger/economize-eagle3-Ministral-3-8B-Instruct-2512).
