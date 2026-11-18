# Journal de bord — EAGLE-FR

Décisions, problèmes et vérifications, avec la date. Ce qui n'est pas sûr est marqué **à vérifier**.

---

## 2026-11-18 — Démarrage

- Dépôt git initialisé (branche `main`), `.gitignore` ajouté (secrets, checkpoints, poids, données exclus).
- Début de la **phase 0** (vérifications).

---

## Phase 0 — État de l'art (recherche du 2026-11-18)

### Un drafter EAGLE-3 français existe-t-il déjà ?

- **Pas pour Qwen3, ni au format vLLM / SGLang** : aucun trouvé (recherche web + Hugging Face).
- **Le plus proche :** `gagni/lfm3-1.7b-eagle-loco`. C'est un drafter pour `LiquidAI/LFM3-1.7B`, entraîné sur environ 270k réponses EN + FR générées par le modèle lui-même, avec un draft vocab construit sur EN + FR.
  - **Format :** propre au moteur CPU « LOCO » (tenseurs `mtp.*`, binaire non public). Ce n'est pas un checkpoint EAGLE-3 standard.
  - **Licence :** LFM Open License v1.0.
  - **Mesures :** acceptation « ~60 % EN, ~48-60 % FR ». Aucun chiffre par position, aucune étude d'ablation.
  - **Impact :** il valide l'idée du vocabulaire FR+EN, mais il n'y a pas de comparaison contrôlée. **À citer.** Notre positionnement tient toujours : Qwen3, format standard, ablations (taille, mélange, vocabulaire, from scratch), recette à 0 €.

### Quickscale AI (2026-04-24) — vérifié

- L'article existe : https://quickscale.ai/2026/04/24/pourquoi-le-speculative-decoding-sous-performe-sur-le-francais-et-comment-le-resoudre/
- **Acceptation de base par position** (k = 3, MT-Bench, Llama-3.1-8B) : EN [0,768 ; 0,557 ; 0,376], FR [0,586 ; 0,349 ; 0,188]. Les chiffres du README sont confirmés.
- **Gains en FR :** +0,073 / +0,083 / +0,08. L'anglais est « stable, légère baisse », sans chiffre (les chiffres détaillés ne sont que dans une image).
- **Recette :** `angeluriot/french_instruct`, environ 5k exemples, réponses régénérées par Llama-3.1-8B-Instruct. 2 époques, lr 6e-5, seq_len 8192, TTT 3 pas, decay 0,95, A100 40 Go, environ 40 min.
- **Poids publiés : non.** Seul un Colab est public : https://colab.research.google.com/drive/1poyDmxdvt6lYLkkbcPcZJOoD4NIbpKdE
- **À vérifier :** le checkpoint EAGLE-3 de départ n'est pas nommé clairement. RedHatAI est seulement cité en exemple.

### Autres références vérifiées

- *Speculative Decoding Across Languages*, arXiv:2605.30580 (Paudel et al., mai 2026) : Qwen3.5, traduction vers 11 langues. Ils comparent le fine-tuning du draft et le draft n-gram ; le n-gram est souvent rapide malgré une acceptation plus faible. → Cela renforce l'intérêt de la baseline B2.

---

## Phase 0 — Tableau des ressources

| Ressource | ID | Licence | Statut | Notes |
|---|---|---|---|---|
| Target principal | `Qwen/Qwen3-4B` | Apache-2.0 | OK | Modèle hybride thinking / non-thinking (`enable_thinking=False`). Il existe aussi `Qwen/Qwen3-4B-Instruct-2507` (non-thinking pur), mais les drafters publics visent `Qwen3-4B`. |
| Target dev | `Qwen/Qwen3-1.7B` | Apache-2.0 | OK (à confirmer sur la fiche) | |
| Baseline B1 (4B) | `AngelSlim/Qwen3-4B_eagle3` | **à vérifier** | OK (usage baseline) | La fiche renvoie à la « License for AngelSlim ». Un fichier de licence AngelSlim mentionne Apache-2.0, mais les sources se contredisent. Draft vocab 32000, 1 couche, `Eagle3LlamaForCausalLM`, bf16. τ = 2,08 sur MT-Bench (vLLM 0.11.2, H20, `num_speculative_tokens=2`). Données d'entraînement non indiquées. |
| Baseline B1 (1.7B) | `AngelSlim/Qwen3-1.7B_eagle3` | **à vérifier** | OK | Draft vocab 32000, `LlamaForCausalLMEagle3`, τ = 2,17 sur MT-Bench (mêmes réglages). |
| Baseline B1 bis (4B) | `WhiFlash/Qwen3-4B-EAGLE3` | CC BY-NC-SA 4.0 | OK, comparaison seulement | Cible `Qwen/Qwen3-4B`. Environ 464k exemples UltraChat régénérés par Qwen3-4B. Draft vocab 32000. τ = 4,73 sur Spec-Bench (arbre, réglages différents). Ne pas redistribuer. |
| Prompts FR | `angeluriot/french_instruct` | MIT | OK | Construit à partir d'Alpaca, Dolly, OASST1, LIMA, Evol-Instruct… Les licences d'origine sont **à vérifier**. Comme on ne garde que les prompts et qu'on régénère les réponses, le risque est faible. |
| Prompts EN | `HuggingFaceH4/ultrachat_200k` | **à vérifier** | à vérifier | Utilisé par WhiFlash. |
| Éval dialogue FR | `bofenghuang/mt-bench-french` | Apache-2.0 | OK | 80 questions, 8 catégories, traduites puis relues par des humains. |
| Éval dialogue EN | MT-Bench original (FastChat / `lmsys`) | **à vérifier** | à vérifier | Il faut l'ID HF exact. |
| Éval traduction | `openlanguagedata/flores_plus` | CC BY-SA 4.0 | OK, **accès gated** | Accord de licence requis. Ne pas ré-héberger le contenu et ne pas l'utiliser pour l'entraînement. `eng_Latn` / `fra_Latn` **à vérifier**. |
| Éval résumé FR | `EdinburghNLP/orange_sum` | **incertaine** | à vérifier | Split de test de 1 500 exemples. La licence est « unknown » selon la fiche et « open » selon GEM. À vérifier sur le GitHub d'origine, ou chercher une alternative (MLSUM fr). |

---

## Phase 0 — Environnement Kaggle (à faire par l'humain)

Le script `scripts/kaggle_env_check.py` est à lancer dans un notebook Kaggle (GPU T4 ×2). Il note les versions de torch / CUDA et teste l'installation de vLLM et SGLang.

Ce qu'on sait déjà (web, **non testé**) :
- vLLM n'a plus que le moteur V1 (depuis la 0.11). EAGLE-3 y est supporté. Je n'ai trouvé aucune confirmation officielle pour le T4 (SM 7.5). Des problèmes de noyaux Triton sont signalés sur Turing, mais pour head_dim = 512 (Qwen3 a head_dim = 128).
- SpecForge : les résultats publiés utilisent des H200. Je n'ai trouvé aucune information sur le T4 ou le fp16.
- Les drafters publics sont stockés en **bf16** : il faudra les convertir en fp16 sur T4 et vérifier qu'il n'y a pas d'overflow.

## Phase 0 — Décisions

- **2026-11-18 — Target principal : `Qwen/Qwen3-4B` en mode non-thinking** (`enable_thinking=False`), et pas `Qwen3-4B-Instruct-2507`. Raison : les drafters de référence B1 (AngelSlim, WhiFlash) visent ce modèle. Validé par le porteur du projet.
- Moteur de génération : _en attente du test Kaggle_
- Framework d'entraînement : _en attente du test Kaggle_
