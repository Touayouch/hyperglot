"""Prompts allemands : correctifs MT-Bench DE (script ed), prompts Dolly, filtres de traduction."""

import importlib.util
from pathlib import Path

from eagle_fr.data.prompts import apply_ed_script
from eagle_fr.data.select_prompts import dolly_prompt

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
