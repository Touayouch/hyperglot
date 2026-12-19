"""Prompts allemands : correctifs MT-Bench DE (script ed), prompts Dolly, filtres de traduction."""

import importlib.util
from pathlib import Path

from hyperglot.data.prompts import apply_ed_script
from hyperglot.data.select_prompts import dolly_prompt

_spec = importlib.util.spec_from_file_location(
    "translate_prompts", Path(__file__).resolve().parents[1] / "scripts" / "translate_prompts.py")
tp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tp)


def test_apply_ed_change_append_delete():
    lines = ["l1", "l2", "l3", "l4", "l5"]
    # diff -e écrit les commandes de la fin vers le début
    script = "5d\n3,4c\nX\nY\nZ\n.\n1a\nA\n.\n"
    assert apply_ed_script(lines, script) == ["l1", "A", "l2", "X", "Y", "Z"]


def test_apply_ed_matches_diff_e():
    a = ["a", "b", "c", "d", "e", "f"]
    b = ["a", "B", "c", "e", "f", "g"]
    script = "6a\ng\n.\n4d\n2c\nB\n.\n"  # sortie de `diff -e a b`
    assert apply_ed_script(a, script) == b


def test_dolly_prompt_joins_context():
    assert dolly_prompt("Fasse zusammen.", "  Ein langer Text. ") == "Fasse zusammen.\n\nEin langer Text."
    assert dolly_prompt(" Wer bist du? ", "") == "Wer bist du?"
    assert dolly_prompt("Frage", None) == "Frage"


def test_clean_translation_and_language_check():
    assert tp.clean_translation("Hier ist die Übersetzung:\n\n„Wie geht es dir?“") == "Wie geht es dir?"
    assert tp.looks_german("Wie kann ich die Leistung meines Modells verbessern, ohne mehr Daten zu sammeln?")
    assert not tp.looks_german("How can I improve the performance of my model without collecting more data?")
    assert tp.looks_german("Was ist das?")


def test_guess_lang_de_and_fr_en_unchanged():
    from hyperglot.data.quality import guess_lang

    de = "Die Katze ist nicht auf dem Tisch, und sie wird auch nicht mit den Kindern spielen."
    fr = "Le chat est sur la table et il ne veut pas jouer avec les enfants dans le jardin."
    en = "The cat is on the table and it does not want to play with the children in the garden."
    assert guess_lang(de, ("fr", "en", "de")) == "de"
    assert guess_lang(fr, ("fr", "en", "de")) == "fr"
    assert guess_lang(en, ("fr", "en", "de")) == "en"
    assert guess_lang(fr) == "fr" and guess_lang(en) == "en"   # défaut FR/EN inchangé
    assert guess_lang("Ja.", ("fr", "en", "de")) == "?"


def test_keep_row_de():
    from hyperglot.train.data import keep_row

    ids = list(range(50))
    row = {"lang": "de", "response": "Die Antwort ist nicht einfach, aber sie wird mit der Zeit klar.",
           "response_token_ids": ids}
    assert keep_row(row, {"wrong_lang": True, "loops": True})
    row_en = dict(row, response="The answer is not simple, but it will become clear with time and patience.")
    assert not keep_row(row_en, {"wrong_lang": True, "loops": True})


def test_vocab_lang_de():
    from hyperglot.train.data import Example
    from hyperglot.train.train_online import build_vocab_ids

    train = [Example(id="d", lang="de", ids=[0, 1, 1, 1, 2], loss_start=1),
             Example(id="e", lang="en", ids=[0, 3, 3, 4], loss_start=1)]
    ids, info = build_vocab_ids({"vocab_lang": "de", "vocab_mix_fr": 1.0}, {}, train, {}, 6, 2, eos_ids=[])
    assert ids.tolist() == [1, 2] and info["vocab_lang"] == "de" and info["vocab_docs"] == {"de": 1, "en": 1}
