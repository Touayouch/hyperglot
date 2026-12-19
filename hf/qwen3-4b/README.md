---
license: apache-2.0
language:
- fr
- en
base_model:
- Qwen/Qwen3-4B
- AngelSlim/Qwen3-4B_eagle3
pipeline_tag: text-generation
library_name: transformers
tags:
- eagle3
- speculative-decoding
- vllm
- french
- qwen3
---

# Hyperglot — Qwen3-4B drafter, French + English (branch `qwen3-4b`)


**This is an EAGLE-3 draft model for [Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B), adapted to French.** It speeds up Qwen3-4B generation in vLLM. The output is unchanged: the drafter only proposes tokens, and the target model verifies them.

Public EAGLE-3 drafters are trained almost only on English. On French text they lose about a third of their acceptance length. This drafter fixes that while keeping English speed.

**Résumé en français.** Ce drafter EAGLE-3 accélère Qwen3-4B en français, avec vLLM. Il est **1,9 fois plus rapide** que la génération normale en français (vLLM 0.35, T4), contre 1,2 à 1,5 fois pour les drafters publics testés (AngelSlim, WhiFlash, DeepSeek). Sur MT-Bench, il accepte **+74 % de tokens par cycle en français** et +27 % en anglais. La sortie du modèle ne change pas.

## Usage (vLLM)

```bash
vllm serve Qwen/Qwen3-4B \
  --speculative-config '{"method": "eagle3", "model": "Hassan-touayouch/hyperglot", "revision": "qwen3-4b", "num_speculative_tokens": 3}'
```

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="Qwen/Qwen3-4B",
    speculative_config={"method": "eagle3", "model": "Hassan-touayouch/hyperglot", "revision": "qwen3-4b", "num_speculative_tokens": 3},
)
out = llm.chat([{"role": "user", "content": "Explique la photosynthèse en trois phrases."}],
               SamplingParams(temperature=0, max_tokens=256),
               chat_template_kwargs={"enable_thinking": False})
print(out[0].outputs[0].text)
```

Tested with vLLM 0.34.0 and 0.35.0 on a Tesla T4 (fp16). Use `num_speculative_tokens` 3 for small GPUs and 3 to 5 elsewhere.

## Results

### Real speed against public Qwen3-4B drafters (vLLM 0.35.0, 1 × T4, fp16)

40 MT-Bench first-turn prompts per language, 256 new tokens, greedy. Speed-up over Qwen3-4B alone, which runs at 26.5 tok/s (French) and 26.4 tok/s (English) at batch 1, and 157.6 / 145.2 tok/s at batch 8.

| Drafter | French, batch 1 | French, batch 8 | English, batch 1 | English, batch 8 |
|---|---|---|---|---|
| [AngelSlim](https://huggingface.co/AngelSlim/Qwen3-4B_eagle3) (EAGLE-3, k = 3) | ×1.19 | ×0.93 | ×1.70 | ×1.37 |
| [WhiFlash](https://huggingface.co/WhiFlash/Qwen3-4B-EAGLE3) (EAGLE-3, k = 3, non-commercial) | ×1.26 | ×1.00 | ×2.11 | **×1.76** |
| [DeepSeek EAGLE-3 ttt7](https://huggingface.co/deepseek-ai/eagle3_qwen3_4b_ttt7) (k = 3)¹ | ×1.22 | ×0.98 | ×1.55 | ×1.24 |
| [DeepSeek DSpark block 7](https://huggingface.co/deepseek-ai/dflash_qwen3_4b_block7) (k = 7) | ×1.47 | ×0.94 | **×2.42** | ×1.50 |
| **This drafter** (EAGLE-3, k = 3) | **×1.91** (50.6 tok/s) | **×1.48** | ×2.02 | ×1.64 |

- **In French, this drafter is the fastest at both batch sizes.** At batch 8 the other drafters bring no gain or slow the model down.
- **In English, DeepSeek DSpark (batch 1) and WhiFlash (batch 8) are faster.**
- ¹ DeepSeek EAGLE-3 with k = 7 was slower than with k = 3. Its config names an architecture that vLLM 0.35 does not know; we renamed it to vLLM's `Eagle3Qwen3ForCausalLM` (weights unchanged).
- [z-lab DFlash](https://huggingface.co/z-lab/Qwen3-4B-DFlash-b16) did not fit in memory next to Qwen3-4B on a 16 GB T4.
- With vLLM 0.34.0, Qwen3-4B alone was slower (19.3 tok/s in French), so the same drafter gave ×2.57 in French at batch 1.

### Acceptance length τ (MT-Bench, 80 prompts × 2 turns, 256 tokens)

τ is the average number of tokens produced per target forward pass; higher is better. The 95% confidence intervals use a bootstrap over prompts.

| τ | AngelSlim (start point) | WhiFlash (non-commercial) | **This drafter** |
|---|---|---|---|
| French, k = 3 | 1.530 | 1.598 | **2.422** [2.345; 2.501] |
| French, k = 5 | 1.541 | 1.651 | **2.678** [2.567; 2.798] |
| English, k = 3 | 2.168 | **2.625** | 2.521 [2.452; 2.597] |
| English, k = 5 | 2.247 | **3.028** | 2.845 [2.742; 2.961] |

Against AngelSlim (paired bootstrap, k = 5), τ is +73.8% in French and +26.6% in English. All differences are significant.

### French tasks not seen in training (k = 5)

| τ | AngelSlim | WhiFlash | **This drafter** |
|---|---|---|---|
| Translation EN → FR (WMT14, 200 excerpts) | 1.211 | 1.309 | **1.896** (+57%) |
| French summarization (OrangeSum, 200 articles) | 1.419 | 1.550 | **2.366** (+67%) |

## How it was made

- **Start point:** [AngelSlim/Qwen3-4B_eagle3](https://huggingface.co/AngelSlim/Qwen3-4B_eagle3) (Apache 2.0): 1 decoder layer, auxiliary hidden states from target layers 2, 18 and 33.
- **New draft vocabulary (32k tokens).**
  - The original draft vocabulary covers only 82% of the tokens in Qwen3-4B's French answers. The drafter can never propose the other 18%.
  - We rebuilt it from the most frequent tokens in the target's own answers, half French and half English. French coverage rises to 99%.
  - We grafted the new vocabulary onto the trained layer and kept the output rows of the tokens both vocabularies share.
- **Data.** 15,000 French and 5,000 English prompts. All answers were regenerated by Qwen3-4B itself (greedy, non-thinking mode), so the drafter learns the target's real distribution.
  - French prompts come from [angeluriot/french_instruct](https://huggingface.co/datasets/angeluriot/french_instruct). We kept only sources whose license allows commercial use: HC3, Evol-Instruct, Dolly, Logic Inference OA, GSM8K, Aya, OASST. We excluded Alpaca, LIMA, WikiHow and ShareGPT.
  - English prompts come from [HuggingFaceH4/ultrachat_200k](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k) (MIT).
  - MT-Bench prompts were removed from the training data.
- **Training.** Online training with the target in fp16 (LM head in fp32), EAGLE-3 training-time test over 3 steps with a 0.9 decay, 1 epoch.
  - 1,250 optimizer steps at learning rate 6e-5.
  - About 7 hours on 2 × T4 (target on one GPU, drafter on the other).

The ablations behind each choice are in the project report, and the code is in the GitHub repository.

## Limitations

- **Made for Qwen/Qwen3-4B only**, in non-thinking mode. With thinking mode on, or with another model, the speed-up is not measured.
- **Speeds were measured on a T4 only.** Absolute numbers will differ on other GPUs.
- **The output can differ in fp16.** Speculative decoding is lossless in exact arithmetic. In fp16, about 30 of 40 texts were identical to plain generation. The divergences fall at the same prompts and positions for every drafter, so they come from fp16 rounding on near-ties, not from this drafter. vLLM and SGLang have the same limit.
- **About 2% below the French-only variant in French.** That variant is better in French but loses 10% in English. We chose this mixed drafter for its balance.
- Evaluations use greedy decoding.

## License and credits

- **License:** Apache 2.0.
- **Built on:**
  - [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) (Apache 2.0);
  - [AngelSlim/Qwen3-4B_eagle3](https://huggingface.co/AngelSlim/Qwen3-4B_eagle3) (Apache 2.0, Tencent);
  - EAGLE-3 (Li et al., 2025);
  - vLLM.
- **Training data:** prompts with licenses compatible with commercial use (listed above); answers generated by Qwen3-4B.
