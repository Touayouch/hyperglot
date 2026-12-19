"""Application du chat template du target — la même partout (régénération, entraînement, évaluation)."""

from __future__ import annotations


def build_prompt_ids(tokenizer, messages: list[dict], enable_thinking: bool = False) -> list[int]:
    """Tokens du prompt prêts pour la génération (mode non-thinking par défaut, cf. journal 2026-11-18)."""
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def eos_token_ids(tokenizer, model_config=None) -> set[int]:
    ids: set[int] = set()
    if tokenizer.eos_token_id is not None:
        ids.add(tokenizer.eos_token_id)
    gen_eos = getattr(getattr(model_config, "generation_config", None), "eos_token_id", None) if model_config else None
    for cand in [getattr(model_config, "eos_token_id", None), gen_eos]:
        if isinstance(cand, int):
            ids.add(cand)
        elif isinstance(cand, (list, tuple)):
            ids.update(cand)
    for tok in ("<|im_end|>", "<|endoftext|>"):
        tid = tokenizer.convert_tokens_to_ids(tok)
        if isinstance(tid, int) and tid != tokenizer.unk_token_id and tid >= 0:
            ids.add(tid)
    return ids
