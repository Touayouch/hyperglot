"""Convertit un drafter EAGLE-3 au format « economize » vers le format standard (SpecForge / vLLM).

    python scripts/convert_economize.py --repo flaitenberger/economize-eagle3-Ministral-3-8B-Instruct-2512 \
        --out drafters/economize_ministral3_8b

Le format economize garde l'architecture EAGLE-3 standard ; seuls les noms des poids changent (`eagle3.layer.*` ->
`midlayer.*`). Sans `rope_theta` dans sa config, le drafter utilise la table rotary du modèle cible : pour
Ministral 3, RoPE **yarn** (facteur 16). On recopie donc les paramètres rotary du target dans `config.json`.
Les couches auxiliaires suivent la même convention que vLLM : (2, L // 2, L - 3), 0 = embeddings.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def convert_state(state: dict) -> dict:
    out = {}
    for k, v in state.items():
        if not k.startswith("eagle3."):
            raise KeyError(f"clé inattendue : {k}")
        k = k[len("eagle3."):]
        if k.startswith("layer."):
            k = "midlayer." + k[len("layer."):]
        out[k] = v
    missing = {"fc.weight", "norm.weight", "lm_head.weight", "d2t"} - set(out)
    if missing:
        raise KeyError(f"poids manquants : {sorted(missing)}")
    return out


def make_config(eco: dict, target_cfg: dict, draft_vocab: int, aux: list[int] | None = None) -> dict:
    tc = target_cfg.get("text_config", target_cfg)
    tech = next(t["config"] for t in eco["techniques"] if t["technique"] == "eagle3")
    n_layers = tc["num_hidden_layers"]
    rope = dict(tc.get("rope_parameters") or tc.get("rope_scaling") or {})
    theta = tech.get("rope_theta") or rope.get("rope_theta") or tc.get("rope_theta", 10000.0)
    cfg = {
        "architectures": ["LlamaForCausalLMEagle3"],
        "model_type": "llama",
        "hidden_size": tc["hidden_size"],
        "intermediate_size": tech.get("intermediate_size") or tc["intermediate_size"],
        "num_attention_heads": tech.get("num_heads") or tc["num_attention_heads"],
        "num_key_value_heads": tech.get("num_kv_heads") or tc["num_key_value_heads"],
        "num_hidden_layers": 1,
        "head_dim": tech.get("head_dim") or tc.get("head_dim") or tc["hidden_size"] // tc["num_attention_heads"],
        "vocab_size": tc["vocab_size"],
        "draft_vocab_size": draft_vocab,
        "rms_norm_eps": tech.get("rms_norm_eps") or tc["rms_norm_eps"],
        "rope_theta": float(theta),
        "max_position_embeddings": tc.get("max_position_embeddings", 40960),
        "hidden_act": "silu",
        "tie_word_embeddings": False,
        "eagle_aux_hidden_state_layer_ids": aux or [2, n_layers // 2, n_layers - 3],
        "torch_dtype": "bfloat16",
    }
    if tech.get("rope_theta") is None and rope.get("rope_type", rope.get("type", "default")) != "default":
        scaling = {k: v for k, v in rope.items() if k not in ("llama_4_scaling_beta",)}
        scaling["rope_theta"] = float(theta)
        cfg["rope_scaling"] = scaling      # transformers < 5 / vLLM
        cfg["rope_parameters"] = scaling   # transformers >= 5
    return cfg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--revision")
    args = ap.parse_args()

    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file, save_file

    eco = json.loads(Path(hf_hub_download(args.repo, "economize_config.json", revision=args.revision)).read_text())
    target_cfg = json.loads(Path(hf_hub_download(eco["base_model"], "config.json",
                                                 revision=eco.get("base_model_revision"))).read_text())
    state = convert_state(load_file(hf_hub_download(args.repo, "economize_model.safetensors", revision=args.revision)))
    cfg = make_config(eco, target_cfg, int(state["lm_head.weight"].shape[0]))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    save_file({k: v.contiguous() for k, v in state.items()}, str(out / "model.safetensors"))
    print(f"=> converti : {out} ({sum(v.numel() for k, v in state.items() if v.is_floating_point()) / 1e6:.0f}M "
          f"paramètres, draft vocab {cfg['draft_vocab_size']}, rope {cfg.get('rope_scaling', {}).get('rope_type', 'default')})")


if __name__ == "__main__":
    main()
