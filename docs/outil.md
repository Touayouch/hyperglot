# Outil `hyperglot` : un drafter adapté à vos requêtes

Un drafter EAGLE-3 accélère d'autant plus un modèle qu'il a vu des textes semblables à ceux que le modèle produit en production. L'outil `hyperglot` entraîne un drafter sur **vos propres requêtes**, par exemple un support client, du RAG sur vos documents ou des e-mails, puis mesure le gain sur des requêtes tenues à l'écart.

## Installation

```bash
pip install -e .            # installe la commande `hyperglot`
pip install vllm            # pour l'étape regen (de préférence dans un environnement séparé)
```

Il faut un ou deux GPU. Les commandes ci-dessous ont été testées sur Kaggle (2 × T4) avec Qwen3-4B.

## Étapes

```bash
# 1. Nettoyage, dédoublonnage, jeu de test tenu à l'écart (100 requêtes par défaut)
hyperglot prepare --prompts mes_requetes.jsonl --out projet/

# 2. Réponses du modèle cible, telles qu'il les produira en production (vLLM, greedy)
hyperglot regen --dir projet/ --target Qwen/Qwen3-4B --python /chemin/vers/python-avec-vllm

# 3. Configuration (recette Hyperglot) à partir d'un drafter existant pour ce modèle
hyperglot config --dir projet/ --target Qwen/Qwen3-4B --init Hassan-touayouch/hyperglot@qwen3-4b --keep-vocab

# 4. Entraînement
hyperglot train --dir projet/

# 5. Mesure : τ (tokens acceptés par cycle) du nouveau drafter et du drafter de départ, sur le jeu de test
hyperglot eval --dir projet/
```

Toutes les étapes écrivent dans `projet/`. On peut donc s'arrêter et reprendre : la régénération et l'entraînement reprennent là où ils s'étaient arrêtés.

## Formats d'entrée

| Format | Contenu |
|---|---|
| JSONL | un objet par ligne, avec un champ `prompt`, `question`, `instruction`, `text`, `query` ou `input`, ou bien `messages` au format chat (le 1er message utilisateur est pris) |
| CSV | colonne `prompt`, sinon la 1re colonne |
| Texte | une requête par ligne |

Avec `--test-prompts`, vous fournissez vous-même le jeu de test. C'est utile pour découper par document ou par client, et éviter qu'une même source soit à la fois dans l'entraînement et dans le test.

## Options utiles de `config`

| Option | Effet |
|---|---|
| `--init scratch` | drafter entraîné de zéro (s'il n'existe pas de drafter EAGLE-3 pour votre modèle ; il faut alors plus de données) |
| `--keep-vocab` | garde le draft vocab du drafter de départ. Sans cette option, le vocab est reconstruit sur vos réponses, ce qui est utile pour une langue ou un domaine très différent. |
| `--extra-regen DOSSIER --n-extra 5000` | mélange des réponses générales en anglais, pour ne pas perdre en anglais |
| `--devices cuda:0 cuda:1` | modèle cible sur un GPU, drafter sur l'autre |
| `--time-budget-h 3` | arrêt propre et export du drafter au bout de ce temps |

## Exemple : RAG en français

`scripts/make_rag_demo.py` fabrique un cas RAG à partir de PIAF (licence MIT) : un passage de document et une question. Le test est découpé par article, donc aucun document du test n'est vu à l'entraînement. `scripts/kaggle_byod_demo.sh` enchaîne toutes les étapes sur Kaggle. Les résultats sont dans `docs/journal.md`.

**Résultat sur Qwen3-4B :** τ 1,65 → **2,42 (+46 %)** sur des documents jamais vus. Il a fallu 3 256 requêtes d'entraînement et 37 min sur 2 × T4, toutes étapes comprises.
