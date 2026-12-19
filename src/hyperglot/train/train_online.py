"""Entraînement online d'une tête EAGLE-3 avec Training-Time Test (plan B du README, section 6.3).

    python -m hyperglot.train.train_online --config configs/experiments/e2_ft_fr5k_qwen3_4b.yaml

- Le target (gelé, fp16) calcule à la volée les features aux et ses logits restreints au draft vocab : pas de
  stockage sur disque (mode online, imposé par les 20 Go de Kaggle).
- Le target et le drafter peuvent être sur deux GPU différents (target cuda:0, drafter cuda:1 sur 2 × T4).
- Perte : entropie croisée entre la distribution du target (renormalisée sur le draft vocab) et celle du drafter,
  à chaque pas TTT s, pondérée par `step_decay ** s`. Les positions dont le vrai token est hors du draft vocab
  sont ignorées dans la perte, mais comptées comme des échecs dans l'accuracy (comme à l'inférence).
- Initialisation : drafter public (fine-tuning, son vocab est conservé) ou `scratch` (vocab construit sur les
  données, avec un mélange FR/EN, et lm_head initialisée avec les lignes correspondantes du target).
- Checkpoint toutes les `ckpt_minutes` (atomique), reprise automatique ; export au format des drafters publics.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from hyperglot.eval.target import load_target_model, text_config
from hyperglot.model.eagle3_head import Eagle3Config, Eagle3Head, default_aux_layer_ids
from hyperglot.model.io import load_eagle3, save_eagle3
from hyperglot.train.checkpoint import load_checkpoint, rng_state, save_checkpoint, set_rng_state
from hyperglot.train.data import Example, keep_row, load_regen, make_splits
from hyperglot.vocab.build_vocab import count_tokens, mix_weights, top_k_vocab



def n_per_lang(data_cfg: dict) -> dict[str, int]:
    """Exemples d'entraînement par langue, d'après les clés n_<langue> de la config (n_fr, n_en, n_de…)."""
    return {k[2:]: int(v) for k, v in data_cfg.items() if k.startswith("n_") and k != "n_val"}

# --------------------------------------------------------------------------- target


def find_final_norm(model) -> torch.nn.Module:
    cands = []
    if hasattr(model, "get_decoder"):
        cands.append(model.get_decoder())
    inner = getattr(model, "model", None)
    cands += [inner, getattr(inner, "language_model", None)]
    for c in cands:
        if c is not None and isinstance(getattr(c, "norm", None), torch.nn.Module):
            return c.norm
    raise RuntimeError("norme finale du target introuvable")


class TargetFeatures:
    """Target gelé : features aux [T, 3H] et logits restreints au draft vocab [T, V_draft] (fp32)."""

    def __init__(self, model, aux_ids: list[int], draft_ids: torch.Tensor) -> None:
        self.model = model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        self.aux_ids = aux_ids
        self.dev = model.get_input_embeddings().weight.device
        w = model.get_output_embeddings().weight
        self.w_sub = w.detach()[draft_ids.to(w.device)].float()  # [V_draft, H]
        self._h: torch.Tensor | None = None
        find_final_norm(model).register_forward_hook(self._hook)

    def _hook(self, _m, _inp, out) -> None:
        self._h = out[0] if isinstance(out, tuple) else out

    @torch.no_grad()
    def __call__(self, ids: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.tensor([ids], device=self.dev)
        out = self.model(input_ids=x, output_hidden_states=True, use_cache=False, logits_to_keep=1)
        aux = torch.cat([out.hidden_states[i][0].to(self.dev) for i in self.aux_ids], dim=-1)
        h = self._h[0].to(self.w_sub.device).float()
        return aux, h @ self.w_sub.T


# --------------------------------------------------------------------------- perte


def _soft_ce_chunk(logits: torch.Tensor, target_logits: torch.Tensor) -> torch.Tensor:
    return -(F.softmax(target_logits.float(), dim=-1) * F.log_softmax(logits.float(), dim=-1)).sum(-1)


def soft_ce(logits: torch.Tensor, target_logits: torch.Tensor, chunk: int = 256) -> torch.Tensor:
    """Entropie croisée douce par position, [T, V] -> [T].

    Calculée par blocs de positions avec recalcul au backward : les tenseurs fp32 [T, V] intermédiaires
    (softmax, log_softmax) ne sont jamais gardés en entier. Indispensable avec un draft vocab de 32k et des
    séquences de 2 048 tokens sur un T4 (Q0b Ministral : manque de mémoire sans cela).
    """
    if not logits.requires_grad:
        return _soft_ce_chunk(logits, target_logits)
    from torch.utils.checkpoint import checkpoint

    return torch.cat([checkpoint(_soft_ce_chunk, logits[a:a + chunk], target_logits[a:a + chunk], use_reentrant=False)
                      for a in range(0, logits.shape[0], chunk)])


def ttt_loss(head: Eagle3Head, emb: torch.nn.Module, ex: Example, aux: torch.Tensor, tgt: torch.Tensor,
             steps: int, decay: float, in_vocab: torch.Tensor) -> tuple[torch.Tensor, list[tuple[float, float, int]]]:
    dev = head.fc.weight.device
    ids = torch.tensor(ex.ids, device=dev)
    t = len(ex.ids)
    tok_emb = emb(ids)[None].float()
    logits = head.ttt_forward(tok_emb, aux.to(dev)[None].float(), steps)
    tgt = tgt.to(dev)
    idx = torch.arange(t, device=dev)
    total = torch.zeros((), device=dev)
    stats = []
    for s, lg in enumerate(logits):
        lab_pos = idx + 2 + s  # la chaîne i prédit x_{i+2+s} ; la distribution du target est en i+1+s
        valid = (lab_pos < t) & (lab_pos >= ex.loss_start)
        if not bool(valid.any()):
            stats.append((0.0, 0.0, 0))
            continue
        i = idx[valid]
        lab = ids[lab_pos[valid]]
        keep = in_vocab[lab].float()
        ce = soft_ce(lg[0, i], tgt[i + 1 + s])
        loss_s = (ce * keep).sum() / keep.sum().clamp(min=1.0)
        acc = (head.draft_to_target(lg[0, i].argmax(-1)) == lab).float().mean()
        total = total + (decay ** s) * loss_s
        stats.append((float(loss_s.detach()), float(acc), int(valid.sum())))
    return total, stats


def merge_stats(acc: list[list[float]], stats: list[tuple[float, float, int]]) -> None:
    """acc[s] = [somme loss*n, somme acc*n, somme n]."""
    for s, (l, a, n) in enumerate(stats):
        acc[s][0] += l * n
        acc[s][1] += a * n
        acc[s][2] += n


def summarize(acc: list[list[float]]) -> dict:
    return {"loss": [round(l / max(n, 1), 4) for l, _, n in acc], "acc": [round(a / max(n, 1), 4) for _, a, n in acc],
            "positions": [int(n) for _, _, n in acc]}


# --------------------------------------------------------------------------- drafter


def build_vocab_ids(dcfg: dict, data_cfg: dict, train: list[Example], val: dict[str, list[Example]],
                    vocab_size: int, k: int, eos_ids: list[int]) -> tuple[np.ndarray, dict]:
    """Draft vocab V-MIX : top-k des fréquences FR et EN mélangées (poids `vocab_mix_fr`), tokens de fin inclus.

    `drafter.vocab_lang` (défaut "fr") choisit la langue mélangée à l'anglais, ex. "de" : le poids
    `vocab_mix_fr` s'applique alors à cette langue.

    Par défaut, compté sur les réponses d'entraînement. Avec `drafter.vocab_sources` (dossiers de shards), compté
    sur toutes ces réponses régénérées (filtrées, validation exclue) : utile quand on entraîne en FR seul mais
    qu'on veut un vocab qui couvre aussi l'anglais.
    """
    main = dcfg.get("vocab_lang", "fr")
    src = dcfg.get("vocab_sources")
    if src:
        val_ids = {e.id for v in val.values() for e in v}
        filters = data_cfg.get("filters") or {}
        rows = [r for r in load_regen(src) if r["id"] not in val_ids and (not filters or keep_row(r, filters))]
        seqs = {lang: [r["response_token_ids"] for r in rows if r["lang"] == lang] for lang in (main, "en")}
        origin = f"réponses régénérées {list(src)} (validation exclue)"
    else:
        seqs = {lang: [e.ids[e.loss_start:] for e in train if e.lang == lang] for lang in (main, "en")}
        origin = "réponses d'entraînement"
    counts = {lang: count_tokens(s, vocab_size) for lang, s in seqs.items()}
    w_fr = float(dcfg.get("vocab_mix_fr", 0.5))
    ids = top_k_vocab(mix_weights(counts["en"], counts[main], w_fr), k, always_include=eos_ids)
    extra = {} if main == "fr" else {"vocab_lang": main}
    return ids, {"vocab": f"V-MIX construit sur les {origin}", "vocab_mix_fr": w_fr, **extra, "draft_vocab_size": k,
                 "vocab_docs": {lang: len(s) for lang, s in seqs.items()}}


def build_head(cfg: dict, target_model, train: list[Example], aux_ids: list[int], eos_ids: list[int],
               val: dict[str, list[Example]] | None = None) -> tuple[Eagle3Head, dict]:
    dcfg, data_cfg = cfg["drafter"], cfg.get("data", {})
    val = val or {}
    info: dict = {"init": dcfg["init"]}
    tc = text_config(target_model.config)
    target_w = target_model.get_output_embeddings().weight
    if dcfg["init"] != "scratch":
        head = load_eagle3(dcfg["init"], revision=dcfg.get("revision"))
        if dcfg.get("vocab", "keep") != "rebuild":
            info["vocab"] = "celui du drafter de départ"
            return head, info
        # Drafter public + NOUVEAU vocab (E4) : on garde la couche et fc entraînées, on remplace le draft vocab.
        # lm_head : lignes de l'ancien lm_head pour les tokens communs ; pour les nouveaux tokens, lignes du lm_head
        # du target, remises à l'échelle (norme moyenne de l'ancien lm_head).
        k = head.cfg.draft_vocab_size
        ids, vinfo = build_vocab_ids(dcfg, data_cfg, train, val, tc.vocab_size, k, eos_ids)
        with torch.no_grad():
            old_ids = head.draft_to_target(torch.arange(k, device=head.d2t.device)).cpu()
            old_w = head.lm_head.weight.detach().float().cpu()
            row_of = {int(t): i for i, t in enumerate(old_ids.tolist())}
            new_w = target_w.detach()[torch.from_numpy(ids).to(target_w.device)].float().cpu()
            new_w *= old_w.norm(dim=1).mean() / new_w.norm(dim=1).mean().clamp_min(1e-8)
            common = [(j, row_of[int(t)]) for j, t in enumerate(ids.tolist()) if int(t) in row_of]
            if common:
                jn, jo = map(torch.tensor, zip(*common))
                new_w[jn] = old_w[jo]
            head.set_vocab_mapping(torch.from_numpy(ids))
            head.lm_head.weight.copy_(new_w.to(head.lm_head.weight.dtype))
        vinfo["tokens_communs_avec_ancien_vocab"] = len(common)
        info.update(vinfo)
        return head, info
    rope = getattr(tc, "rope_theta", None) or (getattr(tc, "rope_parameters", None) or {}).get("rope_theta", 1e6)
    vsize = int(dcfg.get("draft_vocab_size", 32000))
    ec = Eagle3Config(
        hidden_size=tc.hidden_size, intermediate_size=int(dcfg.get("intermediate_size", tc.intermediate_size)),
        num_attention_heads=tc.num_attention_heads, num_key_value_heads=tc.num_key_value_heads,
        head_dim=getattr(tc, "head_dim", None), vocab_size=tc.vocab_size, draft_vocab_size=vsize,
        rms_norm_eps=tc.rms_norm_eps, rope_theta=float(rope), aux_hidden_state_layer_ids=aux_ids,
    )
    head = Eagle3Head(ec)
    ids, vinfo = build_vocab_ids(dcfg, data_cfg, train, val, tc.vocab_size, vsize, eos_ids)
    head.set_vocab_mapping(torch.from_numpy(ids))
    with torch.no_grad():  # lm_head du drafter = lignes du lm_head du target pour les tokens du vocab
        head.lm_head.weight.copy_(target_w.detach()[torch.from_numpy(ids).to(target_w.device)].float().cpu())
    info.update(vinfo)
    return head, info


def lr_lambda(warmup: int, total: int, min_ratio: float = 0.1):
    def f(step: int) -> float:
        if step < warmup:
            return (step + 1) / max(warmup, 1)
        prog = min(1.0, (step - warmup) / max(total - warmup, 1))
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * prog))
    return f


# --------------------------------------------------------------------------- boucle


@torch.no_grad()
def evaluate(head, emb, feats, val: dict[str, list[Example]], steps, decay, in_vocab, amp) -> dict:
    head.eval()
    out = {}
    for lang, exs in val.items():
        if not exs:
            continue
        acc = [[0.0, 0.0, 0] for _ in range(steps)]
        for ex in exs:
            aux, tgt = feats(ex.ids)
            with amp():
                _, st = ttt_loss(head, emb, ex, aux, tgt, steps, decay, in_vocab)
            merge_stats(acc, st)
        out[lang] = summarize(acc)
    head.train()
    return out


def train(cfg: dict) -> dict:
    t_start = time.time()
    tcfg, dcfg, data_cfg, trc = cfg["target"], cfg["drafter"], cfg["data"], cfg["train"]
    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = int(cfg.get("seed", 0))
    torch.manual_seed(seed)
    np.random.seed(seed)
    cuda = torch.cuda.is_available()

    # Target (gelé).
    t_dtype = getattr(torch, tcfg.get("dtype", "float16" if cuda else "float32"))
    target = load_target_model(tcfg["model_id"], t_dtype, tcfg.get("device", "cuda:0" if cuda else "cpu"),
                               tcfg.get("revision"), device_map=tcfg.get("device_map"),
                               max_memory=tcfg.get("max_memory"))
    n_layers = text_config(target.config).num_hidden_layers
    aux_ids = list(tcfg.get("aux_layer_ids") or default_aux_layer_ids(n_layers))

    # Données.
    rows = load_regen(data_cfg["regen"])
    train_set, val = make_splits(rows, n_per_lang(data_cfg),
                                 int(data_cfg.get("val_per_lang", 200)), int(data_cfg.get("max_len", 2048)), seed,
                                 filters=data_cfg.get("filters"), max_source_share=data_cfg.get("max_source_share"))
    del rows
    # Tokens de fin toujours dans le vocab (le drafter doit pouvoir proposer la fin de réponse ;
    # cf. journal : <|im_end|> absent du vocab d'AngelSlim 1.7B).
    eos_ids: set[int] = set(int(i) for i in data_cfg.get("always_include_ids", []))
    for c in (target.config, text_config(target.config), getattr(target, "generation_config", None)):
        e = getattr(c, "eos_token_id", None) if c is not None else None
        eos_ids |= {e} if isinstance(e, int) else set(e or [])
    eos_ids = sorted(eos_ids)

    # Drafter.
    head, init_info = build_head(cfg, target, train_set, aux_ids, eos_ids, val)
    d_dev = torch.device(dcfg.get("device") or ("cuda:1" if cuda and torch.cuda.device_count() > 1 else
                                                ("cuda:0" if cuda else "cpu")))
    head = head.float().to(d_dev).train()
    # Parties gelées (`drafter.freeze`, préfixes de noms, ex. ["midlayer.mlp"]) : ni gradient ni état Adam.
    # Ministral 8B sur 2 x T4 : le drafter economize complet (428M) ne laisse pas de place à Adam (Q0, 2026-12-07).
    frozen = list(dcfg.get("freeze") or [])
    if frozen:
        n_frozen = 0
        for name, p in head.named_parameters():
            if any(name.startswith(f) for f in frozen):
                p.requires_grad_(False)
                n_frozen += p.numel()
        init_info["geles"] = {"prefixes": frozen, "parametres": n_frozen}
    emb_w = head.embed_tokens.weight if head.embed_tokens is not None else target.get_input_embeddings().weight
    emb = torch.nn.Embedding.from_pretrained(emb_w.detach().to(d_dev), freeze=True)
    in_vocab = head.t2d.to(d_dev)
    draft_ids = head.draft_to_target(torch.arange(head.cfg.draft_vocab_size, device=d_dev))
    feats = TargetFeatures(target, aux_ids, draft_ids)

    steps, decay = int(trc.get("ttt_steps", 3)), float(trc.get("step_decay", 0.8))
    accum, epochs = int(trc.get("grad_accum", 16)), int(trc.get("epochs", 2))
    total_steps = epochs * math.ceil(len(train_set) / accum)
    opt = torch.optim.AdamW([p for p in head.parameters() if p.requires_grad], lr=float(trc["lr"]),
                            betas=(0.9, 0.95), weight_decay=float(trc.get("weight_decay", 0.0)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(int(trc.get("warmup_steps", 50)), total_steps))
    use_amp = cuda and d_dev.type == "cuda" and trc.get("fp16", True)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    def amp():
        return torch.autocast("cuda", dtype=torch.float16, enabled=use_amp)

    # Reprise.
    ckpt_dir = out_dir / "ckpt"
    epoch, pos, opt_step = 0, 0, 0
    ck = load_checkpoint(ckpt_dir, *trc.get("resume_from", []))
    if ck is not None:
        head.load_state_dict(ck["head"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        set_rng_state(ck["rng"])
        epoch, pos, opt_step = ck["epoch"], ck["pos"], ck["opt_step"]
        print(f"Reprise : époque {epoch}, exemple {pos}, pas {opt_step}", flush=True)

    def checkpoint() -> None:
        save_checkpoint(ckpt_dir, {"head": head.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                                   "scaler": scaler.state_dict(), "rng": rng_state(), "epoch": epoch, "pos": pos,
                                   "opt_step": opt_step, "config": cfg})

    metrics_f = (out_dir / "metrics.jsonl").open("a", encoding="utf-8")
    log_every, eval_every = int(trc.get("log_every", 20)), int(trc.get("eval_every", 500))
    ckpt_s, max_steps = 60 * float(trc.get("ckpt_minutes", 30)), trc.get("max_steps")
    last_ckpt, t_log, n_log = time.time(), time.time(), 0
    run_acc = [[0.0, 0.0, 0] for _ in range(steps)]
    print(f"Entraînement : {len(train_set)} exemples, {epochs} époques, {total_steps} pas, accum {accum}, "
          f"TTT {steps}, drafter sur {d_dev}, AMP fp16 {use_amp}", flush=True)

    # Point de départ : validation AVANT tout entraînement (sauf en reprise), pour mesurer le gain exact.
    if opt_step == 0 and eval_every and trc.get("eval_at_start", True):
        ev0 = evaluate(head, emb, feats, val, steps, decay, in_vocab, amp)
        metrics_f.write(json.dumps({"step": 0, "val": ev0}) + "\n")
        metrics_f.flush()
        print(f"=> val pas 0 (avant entraînement) : {ev0}", flush=True)

    stop = False
    while epoch < epochs and not stop:
        perm = np.random.default_rng(seed + epoch).permutation(len(train_set))
        if trc.get("longest_first"):  # test de mémoire : le pire cas d'abord
            perm = np.argsort([-len(e.ids) for e in train_set], kind="stable")
        micro = 0
        while pos < len(perm):
            ex = train_set[perm[pos]]
            pos += 1
            aux, tgt = feats(ex.ids)
            with amp():
                loss, st = ttt_loss(head, emb, ex, aux, tgt, steps, decay, in_vocab)
            scaler.scale(loss / accum).backward()
            merge_stats(run_acc, st)
            micro += 1
            n_log += 1
            if micro % accum and pos < len(perm):
                continue
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(head.parameters(), float(trc.get("grad_clip", 0.5)))
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            sched.step()
            opt_step += 1
            micro = 0
            if opt_step % log_every == 0:
                rec = {"step": opt_step, "epoch": epoch, "lr": sched.get_last_lr()[0],
                       "ex_per_s": round(n_log / (time.time() - t_log), 3), **summarize(run_acc),
                       "elapsed_min": round((time.time() - t_start) / 60, 1)}
                metrics_f.write(json.dumps(rec) + "\n")
                metrics_f.flush()
                print(f"pas {opt_step}/{total_steps} loss {rec['loss']} acc {rec['acc']} ({rec['ex_per_s']} ex/s)", flush=True)
                run_acc, t_log, n_log = [[0.0, 0.0, 0] for _ in range(steps)], time.time(), 0
            if eval_every and opt_step % eval_every == 0:
                ev = evaluate(head, emb, feats, val, steps, decay, in_vocab, amp)
                metrics_f.write(json.dumps({"step": opt_step, "val": ev}) + "\n")
                metrics_f.flush()
                print(f"=> val pas {opt_step} : {ev}", flush=True)
            if time.time() - last_ckpt > ckpt_s:
                checkpoint()
                last_ckpt = time.time()
            if max_steps and opt_step >= int(max_steps):
                stop = True
                break
            # Kaggle jette TOUTE la sortie d'un run coupé à 12 h : on s'arrête proprement avant (checkpoint +
            # résumé), et un run suivant reprend (train.resume_from = sortie du run précédent).
            if (time.time() - t_start) / 3600 > float(trc.get("time_budget_h", 10.5)):
                print(f"=> budget de temps atteint au pas {opt_step} : arrêt propre, reprise possible", flush=True)
                stop = True
                break
        if not stop:
            epoch, pos = epoch + 1, 0
    checkpoint()

    final = evaluate(head, emb, feats, val, steps, decay, in_vocab, amp)
    done = epoch >= epochs
    summary = {
        "name": cfg.get("name"), "finished": done, "opt_steps": opt_step, "total_steps": total_steps,
        "n_train": {lang: sum(e.lang == lang for e in train_set) for lang in ["fr", "en"] +
                    sorted(set(n_per_lang(data_cfg)) - {"fr", "en"})},
        "n_val": {k: len(v) for k, v in val.items()}, "init": init_info, "aux_layer_ids": aux_ids,
        "val_final": final, "minutes": round((time.time() - t_start) / 60, 1),
        "versions": {"python": platform.python_version(), "torch": torch.__version__},
    }
    # Export aussi en cas d'arrêt par le budget de temps (sinon l'évaluation qui suit dans le même notebook échoue :
    # incident E3 du 2026-11-22). `finished` dans le résumé dit si l'entraînement est allé au bout.
    if done or trc.get("export_partial", True):
        head_export = head.cpu()
        save_eagle3(head_export, out_dir / "drafter", dtype=getattr(torch, trc.get("export_dtype", "bfloat16")))
        summary["export"] = str(out_dir / "drafter")
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"=> fin : {json.dumps(summary['val_final'])} ({summary['minutes']} min, terminé={done})", flush=True)
    metrics_f.close()
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[], help="surcharges clé.sous_clé=valeur (YAML)")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    for kv in args.set:
        k, v = kv.split("=", 1)
        d = cfg
        *path, last = k.split(".")
        for p in path:
            d = d.setdefault(p, {})
        d[last] = yaml.safe_load(v)
    train(cfg)


if __name__ == "__main__":
    main()
