"""Outil `hyperglot` (« apportez vos données ») : préparation des requêtes, configs, entraînement sur CPU."""

import json

import torch
import yaml

from hyperglot.cli import main, make_configs, prepare
from hyperglot.data.prompts import load_eval_set
from hyperglot.eval.acceptance import greedy_generate
from hyperglot.eval.target import Target
from hyperglot.train.train_online import train


def test_prepare_formats_dedupe_and_split(tmp_path):
    (tmp_path / "a.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in [
            {"prompt": "Comment résilier mon contrat de téléphone ?"},
            {"messages": [{"role": "system", "content": "x"}, {"role": "user", "content": "Où est ma commande 1234 ?"}]},
            {"question": "comment résilier  mon contrat de téléphone ?"},  # doublon (casse, espaces)
            {"autre": 1},  # pas de texte
        ]), encoding="utf-8")
    (tmp_path / "b.csv").write_text("id,prompt\n1,Je veux changer mon adresse de livraison.\n", encoding="utf-8")
    (tmp_path / "c.txt").write_text("\n".join(f"Question numéro {i} sur la facture du mois" for i in range(20)),
                                    encoding="utf-8")
    out = tmp_path / "projet"
    info = prepare([str(tmp_path / f) for f in ("a.jsonl", "b.csv", "c.txt")], out, n_test=5)
    assert info["lang"] == "fr"
    assert info["rejets"] == {"doublons": 1, "longueur": 1}
    assert info["train"] + info["test"] == 23 and info["test"] == 4  # au plus 20 %
    train_rows = [json.loads(l) for l in (out / "train.jsonl").open(encoding="utf-8")]
    test_rows = load_eval_set(str(out / "test.jsonl"))
    assert {r["lang"] for r in train_rows} == {"fr"} and len(test_rows) == 4
    assert not {r["prompt"] for r in train_rows} & {r["turns"][0] for r in test_rows}  # test tenu à l'écart


def test_config_and_train_end_to_end(tmp_path, tiny_model):
    """prepare -> (réponses du target) -> config -> train, langue hors FR/EN/DE et « tous les exemples »."""
    d = tmp_path / "projet"
    (tmp_path / "p.txt").write_text("\n".join(f"Pregunta número {i} sobre mi pedido" for i in range(40)),
                                    encoding="utf-8")
    main(["prepare", "--prompts", str(tmp_path / "p.txt"), "--out", str(d), "--lang", "es", "--n-test", "5"])
    # Étape regen simulée : le mini-target n'a pas de tokenizer, on génère sur des ids aléatoires.
    tiny_model.save_pretrained(tmp_path / "target")
    target, g = Target(tiny_model), torch.Generator().manual_seed(0)
    (d / "regen").mkdir()
    with (d / "regen" / "shard_00000.jsonl").open("w") as f:
        for r in (json.loads(l) for l in (d / "train.jsonl").open(encoding="utf-8")):
            prompt = torch.randint(0, 128, (6,), generator=g).tolist()
            f.write(json.dumps({**r, "prompt_token_ids": prompt, "response_token_ids": greedy_generate(target, prompt, 16)}) + "\n")
    tp, ep = make_configs(d, str(tmp_path / "target"), "scratch", devices=("cpu", "cpu"))
    cfg = yaml.safe_load(tp.read_text(encoding="utf-8"))
    assert cfg["data"]["n_es"] == -1 and cfg["drafter"]["vocab_lang"] == "es"
    cfg["target"]["dtype"] = "float32"
    cfg["drafter"].update(draft_vocab_size=64, intermediate_size=64)
    cfg["train"].update(fp16=False, grad_accum=2, ckpt_minutes=0, eval_every=0)
    s = train(cfg)
    assert s["finished"] and s["n_train"]["es"] == 35 - 10  # 35 requêtes d'entraînement, 10 en validation
    assert (d / "train" / "drafter" / "config.json").exists()
    ev = yaml.safe_load(ep.read_text(encoding="utf-8"))
    assert ev["datasets"] == [str(d / "test.jsonl")] and [x["name"] for x in ev["drafters"]] == ["nouveau"]


def test_prepare_with_given_test_set(tmp_path):
    (tmp_path / "train.txt").write_text("\n".join(f"Question {i} sur le document A" for i in range(10)), encoding="utf-8")
    (tmp_path / "test.txt").write_text("Question 3 sur le document A\nQuestion sur le document B\n", encoding="utf-8")
    info = prepare([str(tmp_path / "train.txt")], tmp_path / "p", n_test=0, test_files=[str(tmp_path / "test.txt")])
    assert info["test"] == 2 and info["train"] == 9 and info["rejets"] == {"doublons": 1}
