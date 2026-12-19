"""Test de faisabilité d'un gros target sur Kaggle (2 × T4) avec transformers.

    python scripts/feasibility_target.py --model mistralai/Ministral-3-8B-Instruct-2512-BF16

Vérifie :
1. chargement en fp16 réparti sur les GPU (device_map="auto") : temps, mémoire par GPU ;
2. pas d'overflow fp16 : valeur absolue max des sorties de chaque couche (fp16 max = 65 504), logits finis ;
3. génération greedy FR/EN cohérente, comparée au bf16 (émulé sur T4) : position de 1re divergence ;
4. l'évaluateur maison tourne (Target + hidden states aux + drafter n-gram) ;
5. vitesse : tokens/s en génération greedy.
Résultats en JSON dans $HYPERGLOT_RESULTS/feasibility/.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
import traceback
from pathlib import Path

import torch

from hyperglot.data.chat_template import build_prompt_ids, eos_token_ids
from hyperglot.eval.acceptance import greedy_generate, speculative_generate
from hyperglot.eval.drafters import NgramDrafter
from hyperglot.eval.target import Target, load_target_model, text_config

PROMPTS = {
    "fr": ["Explique simplement comment fonctionne la photosynthèse.",
           "Rédige un court e-mail pour décaler une réunion à vendredi.",
           "Quels sont les avantages et les inconvénients du télétravail ?"],
    "en": ["Explain simply how photosynthesis works.",
           "Write a short email to move a meeting to Friday.",
           "What are the pros and cons of remote work?"],
}
FP16_MAX = 65504.0


def find_layers(model) -> list:
    for mod in model.modules():
        layers = getattr(mod, "layers", None)
        if isinstance(layers, torch.nn.ModuleList) and len(layers) == text_config(model.config).num_hidden_layers:
            return list(layers)
    return []


def gpu_mem() -> list[float]:
    return [round(torch.cuda.memory_allocated(i) / 1e9, 2) for i in range(torch.cuda.device_count())]


def run_dtype(model_id: str, dtype: torch.dtype, tok, max_new: int) -> dict:
    res: dict = {"dtype": str(dtype)}
    t0 = time.time()
    model = load_target_model(model_id, dtype, device_map="auto")
    res["load_seconds"] = round(time.time() - t0, 1)
    res["gpu_mem_gb"] = gpu_mem()
    res["device_map"] = sorted({str(p.device) for p in model.parameters()})

    layers = find_layers(model)
    res["n_layers_found"] = len(layers)
    max_abs = [0.0] * len(layers)

    def hook(i):
        def f(_m, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            max_abs[i] = max(max_abs[i], float(h.detach().abs().max()))
        return f

    handles = [layer.register_forward_hook(hook(i)) for i, layer in enumerate(layers)]
    target = Target(model, fp32_lm_head=True)
    res["aux_layer_ids"] = target.aux_layer_ids
    eos = eos_token_ids(tok, model.config)
    res["outputs"] = {}
    n_tok, t_gen = 0, 0.0
    for lang, prompts in PROMPTS.items():
        for j, p in enumerate(prompts):
            ids = build_prompt_ids(tok, [{"role": "user", "content": p}])
            t = time.time()
            out = greedy_generate(target, ids, max_new, eos)
            t_gen += time.time() - t
            n_tok += len(out)
            res["outputs"][f"{lang}{j}"] = {"tokens": out, "text": tok.decode(out, skip_special_tokens=True)[:400]}
    res["greedy_tok_per_s"] = round(n_tok / t_gen, 2)
    for h in handles:
        h.remove()
    res["layer_max_abs"] = [round(x, 1) for x in max_abs]
    res["overall_max_abs"] = max(max_abs) if max_abs else None
    res["fp16_headroom"] = round(FP16_MAX / max(max(max_abs), 1e-9), 1) if max_abs else None

    # Évaluateur maison : Target + aux + drafter n-gram, et non-régression.
    ids = build_prompt_ids(tok, [{"role": "user", "content": PROMPTS["fr"][0]}])
    spec = speculative_generate(target, NgramDrafter(), ids, k=3, max_new_tokens=max_new, eos_ids=eos)
    res["ngram_fr0"] = {**spec.stats.to_dict(), "identical_to_greedy": spec.tokens == res["outputs"]["fr0"]["tokens"]}
    _, aux, _ = target.forward(ids)
    res["aux_shape"] = list(aux.shape)
    res["aux_finite"] = bool(torch.isfinite(aux).all())

    del target, model
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mistralai/Ministral-3-8B-Instruct-2512-BF16")
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--skip-bf16", action="store_true")
    args = ap.parse_args()
    from transformers import AutoTokenizer

    out_dir = Path(os.environ.get("HYPERGLOT_RESULTS", "results")) / "feasibility"
    out_dir.mkdir(parents=True, exist_ok=True)
    name = args.model.split("/")[-1]
    tok = AutoTokenizer.from_pretrained(args.model)
    report: dict = {"model": args.model, "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}
    for dtype in ([torch.float16] if args.skip_bf16 else [torch.float16, torch.bfloat16]):
        key = str(dtype).replace("torch.", "")
        try:
            report[key] = run_dtype(args.model, dtype, tok, args.max_new_tokens)
            r = report[key]
            print(f"=> {name} {key}: chargé en {r['load_seconds']} s, mémoire {r['gpu_mem_gb']} Go, "
                  f"max|h| = {r['overall_max_abs']} (marge fp16 x{r['fp16_headroom']}), {r['greedy_tok_per_s']} tok/s, "
                  f"n-gram tau={r['ngram_fr0']['tau']:.2f} identique={r['ngram_fr0']['identical_to_greedy']}", flush=True)
            print("   FR :", r["outputs"]["fr0"]["text"][:200].replace("\n", " "), flush=True)
        except Exception:
            report[key] = {"error": traceback.format_exc()[-3000:]}
            print(f"=> {name} {key}: ERREUR\n{report[key]['error']}", flush=True)
        (out_dir / f"{name}.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))

    # Comparaison fp16 vs bf16 : position de la 1re divergence par prompt.
    if "tokens" in json.dumps(report.get("bfloat16", {})) and "outputs" in report.get("float16", {}):
        cmp = {}
        for k, o in report["float16"]["outputs"].items():
            a, b = o["tokens"], report["bfloat16"]["outputs"][k]["tokens"]
            cmp[k] = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        report["fp16_vs_bf16_first_divergence"] = cmp
        print("=> fp16 vs bf16, 1re divergence (tokens) :", cmp, flush=True)
    (out_dir / f"{name}.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
