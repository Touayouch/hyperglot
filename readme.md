# Hyperglot — Des LLM open source plus rapides en français

> Projet open source, budget **0 €**.
> But : entraîner et publier des **drafters EAGLE-3 adaptés au français**, et mesurer de façon rigoureuse le gain de vitesse en français.

Ce README est la **spécification complète** du projet. Le travail avance **étape par étape**, phase par phase : on ne passe pas à la phase suivante tant que les critères de validation de la phase en cours ne sont pas remplis.

---

## Table des matières

1. [Le problème](#1-le-problème)
2. [Rappel : le décodage spéculatif et EAGLE-3](#2-rappel--le-décodage-spéculatif-et-eagle-3)
3. [Travaux existants et ce que ce projet apporte](#3-travaux-existants-et-ce-que-ce-projet-apporte)
4. [Questions de recherche](#4-questions-de-recherche)
5. [Contraintes (0 €)](#5-contraintes-0-)
6. [Choix techniques](#6-choix-techniques)
7. [Données](#7-données)
8. [Métriques](#8-métriques)
9. [Expériences](#9-expériences)
10. [Structure du dépôt](#10-structure-du-dépôt)
11. [Plan de travail par phases](#11-plan-de-travail-par-phases)
12. [Livrables publics](#12-livrables-publics)
13. [Risques et plans B](#13-risques-et-plans-b)
14. [Règles de travail](#14-règles-de-travail)
15. [Références](#15-références)

---

## 1. Le problème

Un LLM génère **un token à la fois**. Chaque token demande un passage complet dans le modèle. C'est lent.

Le **décodage spéculatif** accélère la génération : un petit réseau (le *drafter*) devine plusieurs tokens, puis le gros modèle (le *target*) les vérifie en une seule passe. La sortie est **identique** à la génération normale. Seule la vitesse change.

**Le problème :** les drafters publics sont presque tous entraînés sur des données **en anglais** (ShareGPT, UltraChat…). En français, ils devinent moins bien, donc l'accélération est plus faible.

Observations publiées :
- Les petits drafters ont de faibles capacités multilingues, donc le décodage spéculatif est beaucoup moins efficace hors de l'anglais (« Speculative Decoding Across Languages », 2026).
- On observe des écarts de vitesse jusqu'à 65 % entre langues (« The Disparate Impacts of Speculative Decoding »).
- Sur Llama-3.1-8B avec un drafter EAGLE-3 entraîné en anglais, le taux d'acceptation en position 1 passe de **0,768 (EN)** à **0,586 (FR)** sur MT-Bench (Quickscale AI, avril 2026).

**Conséquence :** à coût égal, un utilisateur français obtient un modèle plus lent qu'un utilisateur anglophone.

---

## 2. Rappel : le décodage spéculatif et EAGLE-3

### 2.1 Principe général

1. Le drafter propose `k` tokens (par exemple `k = 3`).
2. Le target calcule ses prédictions pour ces `k` positions **en une seule passe**.
3. On garde le plus long préfixe accepté, et le target ajoute 1 token correct.
4. On recommence.

En décodage glouton (*greedy*), un token proposé est accepté si et seulement s'il est égal à l'argmax du target à cette position.

### 2.2 EAGLE-3 en bref

- Le drafter n'est **pas** un LLM séparé. C'est une **petite tête** : une seule couche decoder plus une projection, soit environ 1 à 5 % de la taille du target.
- Il lit les **hidden states** du target à trois profondeurs (basse, milieu, haute), les concatène, puis prédit les tokens suivants.
- Il utilise un **vocabulaire de draft réduit** (souvent 32 000 tokens), avec deux tables de correspondance `d2t` / `t2d` vers le vocabulaire complet du target.
- Il est entraîné avec le **Training-Time Test (TTT)** : pendant l'entraînement, il s'auto-alimente sur plusieurs pas, comme à l'inférence.
- Il est supporté nativement par **vLLM** et **SGLang**.

### 2.3 Vocabulaire du projet

| Terme | Sens |
|---|---|
| Target / vérifieur | Le gros modèle qu'on veut accélérer (gelé, jamais modifié). |
| Drafter / tête EAGLE | Le petit réseau qu'on entraîne. |
| Acceptance rate par position | Probabilité que le token proposé en position *i* soit accepté. |
| Acceptance length τ | Nombre moyen de tokens produits par cycle draft + vérification (≥ 1). |
| Draft vocab | Sous-ensemble du vocabulaire du target que le drafter peut proposer. |

---

## 3. Travaux existants et ce que ce projet apporte

### 3.1 L'expérience de Quickscale AI (avril 2026)

C'est le travail le plus proche, et **il faut le citer partout**. Ce qu'ils ont fait :
- Target : `meta-llama/Llama-3.1-8B-Instruct`.
- Drafter : `RedHatAI/Llama-3.1-8B-Instruct-speculator.eagle3` (entraîné en anglais, draft vocab 32k).
- Fine-tuning « léger » sur environ 5 000 exemples de `angeluriot/french_instruct`, avec des réponses régénérées par le target.
- 2 époques, une A100 40 Go, environ 40 minutes.
- Résultat : un gain d'acceptation d'environ +0,07 à +0,08 par position en français, soit environ +30 % de vitesse estimée en français. L'anglais baisse très légèrement.
- Un Colab public est disponible. **Les poids entraînés ne semblent pas publiés.**

Pistes qu'ils laissent ouvertes (citées dans leur article) :
- plus de données ;
- mélange français + anglais ;
- réglage des hyperparamètres ;
- vocabulaire de draft adapté à la langue, ou ré-entraînement from scratch ;
- drafters spécialisés par langue ou par domaine.

### 3.2 Ce que Hyperglot apporte en plus

| Point | Quickscale (2026) | Drafter indien SwitchXDDD (2026) | Hyperglot (ce projet) |
|---|---|---|---|
| Langue | Français | Hindi, gujarati | **Français** |
| Modèles cibles | 1 (Llama-3.1-8B) | 1 (Qwen3-8B) | 2 ou plus, qui tiennent sur GPU gratuit (Qwen3-4B, Qwen3-1.7B) |
| Poids publiés | Pas officiellement (un drafter FR Llama-3.1-8B sans fiche existe sur HF, lien non confirmé) | Oui | **Oui**, compatibles vLLM / SGLang |
| Dataset publié | Dataset existant | Non (≈ 2 100 exemples FLORES) | **Dataset régénéré par le target, publié** |
| Taille des données | 2k et 5k | ≈ 2k | **Courbe complète** : 1k → 5k → 20k (→ 50k si possible) |
| Mélange FR/EN | Non testé | Non (régression EN : τ 2,37 → 1,40) | **Testé** : 100/0, 75/25, 50/50, objectif : **pas de régression EN** |
| Vocabulaire de draft | 32k anglais, non modifié | Reconstruit sur données multilingues | **V-EN / V-FR / V-MIX comparés**, avec mesure de couverture |
| Fine-tuning vs from scratch | Fine-tuning seulement | Entraînement d'une tête | **Les deux comparés** |
| Alternatives sans entraînement | — | — | **Comparées** (n-gram ; à étudier : OOV sampling, NanoSpec) |
| Tâches d'évaluation | MT-Bench FR | FLORES + Aya | MT-Bench FR/EN + traduction EN→FR + résumé FR |
| Validation de l'évaluateur | — | — | **Évaluateur maison validé contre vLLM** (écart de τ ≤ 0,006) |
| Matériel | A100 (payant) | H100 | **GPU gratuits (Kaggle T4)**, recette reproductible à 0 € |

### 3.3 Autres travaux à connaître

- **SpecForge / SpecBundle** (SGLang) : framework d'entraînement EAGLE-3 et drafters publics pour de gros modèles.
- **Speculators** (vLLM) : entraînement EAGLE-3 avec génération de données par vLLM.
- **AngelSlim** (Tencent) : drafters EAGLE-3 pour la série Qwen3, dont `AngelSlim/Qwen3-4B_eagle3` et `AngelSlim/Qwen3-1.7B_eagle3`.
- `WhiFlash/Qwen3-4B-EAGLE3` : drafter pour Qwen3-4B, entraîné sur environ 464k exemples UltraChat, draft vocab fixe de 32k. Licence **non commerciale** : à utiliser seulement comme baseline.
- « Towards Fast Multilingual LLM Inference: Speculative Decoding and Specialized Drafters » (2024) : drafters spécialisés par langue, mais pour des drafters indépendants, pas EAGLE-3.
- **`SwitchXDDD/multilingual-eagle3-qwen3-8b`** (juin 2026) : le travail le plus proche sur le fond. Drafter EAGLE-3 hindi/gujarati/anglais pour Qwen3-8B. Il montre le **même mécanisme** que notre hypothèse Q4 : le vocab de draft anglais ne couvre qu'environ 50 % des tokens indiens, et τ suit la couverture (r = 0,95 sur 8 langues). Il reconstruit le vocab, mais **régresse fortement en anglais** et repose sur un petit jeu de données. **À citer partout, comme Quickscale.**
- **`VincentG1234/llama3.1-8B-eagle3-finetuned-fr`** (mars 2026) : drafter EAGLE-3 fine-tuné en français pour Llama-3.1-8B, sans fiche ni mesures.
- `gagni/lfm3-1.7b-eagle-loco` : drafter EN+FR (vocab EN+FR) pour LiquidAI LFM3-1.7B, au format du moteur CPU LOCO (non standard).
- Drafters bilingues chinois-anglais pour Qwen3-32B (`CMBTech/CMB-Qwen3-32B-Eagle3`, `Zhihu-ai/Zhi-Create-Qwen3-32B-Eagle3`).
- **Vocabulaire de draft** : *SPEED-Bench* (NVIDIA, ICML 2026) montre que le vocab réduit pénalise surtout le multilingue. *VocabTrim* (ICML 2025) et *FR-Spec* (ACL 2025) réduisent le vocab de draft. *Out-of-Vocabulary Sampling* (RDK) et *NanoSpec* corrigent la couverture **sans réentraînement** : ce sont des baselines possibles.
- *Speculative Decoding Across Languages* (2026) : l'acceptation baisse avec le niveau de ressources de la langue, et la distillation généralise mal.

### 3.4 Positionnement (mis à jour après la veille du 2026-11-19)

Le lien entre **couverture du vocabulaire de draft** et acceptation n'est plus nouveau en soi (SwitchXDDD, SPEED-Bench). Les contributions d'Hyperglot sont :

1. **Le français** sur des modèles récents et petits (Qwen3-4B / 1.7B), avec mesure rigoureuse de l'écart FR/EN, IC et validation contre vLLM.
2. **Une étude systématique** que personne n'a publiée : courbe de taille des données, ratio FR/EN, V-EN / V-FR / V-MIX, fine-tuning vs from scratch.
3. **Gagner en français sans perdre en anglais** : c'est la limite principale des travaux précédents. Notre E1 montre que V-MIX couvre plus de 99 % des tokens FR tout en gardant environ 98 % des tokens EN.
4. **Une recette reproductible à 0 €** (Kaggle T4), avec poids, dataset et notebooks publics.

**Phase 0 (faite le 2026-11-18/19, voir `docs/journal.md`) :** aucun drafter EAGLE-3 français pour Qwen3 au format standard n'a été trouvé. Refaire une veille rapide avant la publication (phase 6).

---

## 4. Questions de recherche

- **Q1 — Mesure.** Quel est l'écart d'acceptance length entre l'anglais et le français pour des drafters EAGLE-3 publics, sur des modèles récents (Qwen3) ?
- **Q2 — Données.** Comment le gain en français évolue-t-il avec la quantité de données françaises (1k, 5k, 20k) ?
- **Q3 — Oubli.** Le fine-tuning en français fait-il baisser l'anglais ? Quel ratio FR/EN donne le meilleur compromis ?
- **Q4 — Vocabulaire (hypothèse principale).** Un vocabulaire de draft de 32k calculé sur de l'anglais exclut-il des tokens fréquents en français ? Un vocabulaire construit sur un corpus FR+EN améliore-t-il l'acceptation en français ?
- **Q5 — Méthode.** Vaut-il mieux fine-tuner un drafter anglais existant, ou entraîner un drafter bilingue from scratch ?
- **Q6 — Tâches.** Le gain se généralise-t-il à plusieurs tâches françaises (dialogue, traduction, résumé) ?

---

## 5. Contraintes (0 €)

| Contrainte | Détail |
|---|---|
| Budget | **0 €**. Aucune API payante, aucun GPU payant. |
| GPU principal | **Kaggle Notebooks** : environ 30 h de GPU par semaine (2× T4 16 Go ou 1× P100), sessions de 12 h maximum. Le quota compte le temps de session, même si le GPU ne fait rien. |
| GPU secondaire | Google Colab gratuit (T4, disponibilité variable). |
| Précision | Les T4 ne supportent **pas le bf16** : il faut travailler en **fp16** (attention aux overflows) ou en fp32 pour les parties sensibles. |
| Disque | Kaggle : environ 20 Go d'espace de travail. **L'entraînement offline (hidden states stockés sur disque) est impossible** : il demande des dizaines de Mo par exemple. Utiliser le **mode online** (le target calcule les hidden states pendant l'entraînement). |
| Stockage | Hugging Face Hub (gratuit) pour les checkpoints, datasets et modèles. Kaggle Datasets en complément. |
| Développement | PC local pour le code, les tests unitaires et les petits tests sur CPU. |

### Conséquences sur la conception

- Le target doit tenir en fp16 sur **un T4** (16 Go) avec de la marge : **≤ 4B paramètres**.
- Longueur de séquence d'entraînement : **2048 tokens** maximum (pas 8192).
- **Sauvegarde de checkpoint au moins toutes les 30 minutes**, et reprise automatique, car une session Kaggle peut être coupée.
- Chaque run doit tenir dans une session (< 11 h) ou savoir reprendre.

---

## 6. Choix techniques

### 6.1 Modèles cibles

| Rôle | Modèle | Pourquoi |
|---|---|---|
| **Cible principale** | `Qwen/Qwen3-4B` (mode non-thinking) | Populaire, licence Apache 2.0, environ 8 Go en fp16, tient sur un T4, et des drafters anglais publics existent pour comparer. |
| Cible de développement | `Qwen/Qwen3-1.7B` | Pour itérer vite et déboguer. Un drafter public existe aussi (`AngelSlim/Qwen3-1.7B_eagle3`). |
| **Cible « entreprise »** (décidée le 2026-11-19) | `mistralai/Ministral-3-8B-Instruct-2512-BF16` | Apache 2.0, modèle **français** (Mistral AI), très bon en français, environ 8,9B (environ 18 Go en fp16 : tient sur **2 × T4**). **Aucun drafter EAGLE-3 français n'existe** (un seul drafter générique, format « economize »). C'est le drafter le plus utile pour les startups. Risques à vérifier : la version par défaut est en FP8 (non supporté sur T4, d'où la version BF16), le passage en fp16, et le comportement du drafter avec la version FP8 utilisée en production. |
| Cible « entreprise » n° 2 | `Qwen/Qwen3-8B` | Apache 2.0, même architecture que Qwen3-4B. **Comparaison directe** avec AngelSlim, RedHat et le drafter multilingue SwitchXDDD (qui régresse en anglais). |
| Écartés pour l'instant | Qwen3.5-9B (attention hybride linéaire : support T4 incertain, vocab de 248k) ; Ministral 3 14B, Mistral Small 24B (trop gros pour entraîner sur 2 × T4) | À revoir si un GPU plus gros devient disponible gratuitement. |

**Stratégie :** toutes les ablations (E2 à E4) se font sur **Qwen3-4B** (rapide, peu coûteux). La meilleure recette est ensuite appliquée aux **cibles « entreprise »** (environ 1 semaine de quota Kaggle par drafter de 8B).

À vérifier en phase 0 : licences, compatibilité des drafters existants avec la version exacte du target (même tokenizer, même chat template).

### 6.2 Baselines

| Baseline | Description |
|---|---|
| B0 | Pas de décodage spéculatif (τ = 1). |
| B1 | Drafter EAGLE-3 public anglais pour le target (AngelSlim et/ou WhiFlash). |
| B2 | Décodage spéculatif n-gram (sans entraînement), comme référence bon marché. |

### 6.3 Framework d'entraînement

Ordre de préférence (à valider en phase 1) :
1. **SpecForge** (SGLang), en mode **online**, si ça fonctionne sur T4 et en fp16.
2. **Speculators** (vLLM) ou le pipeline **AngelSlim** (`train_eagle3_online`).
3. **Plan B : implémentation minimale maison en PyTorch + Hugging Face Transformers.**
   - Target gelé, chargé en fp16, avec `output_hidden_states=True`.
   - Tête EAGLE-3 : fusion de 3 couches → projection → 1 couche decoder (style Llama) → LM head sur le draft vocab.
   - TTT avec 3 pas, décroissance de perte 0,8–0,95 par pas.
   - Export au **format de checkpoint compatible vLLM / SGLang** (même `config.json`, mêmes noms de poids, mêmes tables `d2t` / `t2d` que les drafters publics).

Le plan B est acceptable et même formateur. Le format d'export doit alors être **validé** en rechargeant le drafter dans au moins un moteur, sur Colab ou Kaggle si le moteur tourne sur T4. Sinon, on valide en comparant notre évaluateur maison avec les chiffres publiés de la baseline B1.

### 6.4 Évaluateur maison (obligatoire)

Les moteurs d'inférence (vLLM, SGLang) peuvent mal fonctionner sur T4. On écrit donc **notre propre évaluateur d'acceptation**, en PyTorch pur :
- décodage glouton, draft en **chaîne** (pas d'arbre) avec `k ∈ {3, 5}` ;
- il enregistre l'acceptation **par position** et l'acceptance length τ ;
- il vérifie que la sortie est **identique** à la génération normale du target (test de non-régression).

Cet évaluateur est la source de vérité pour toutes les comparaisons. Il doit être testé contre au moins une baseline publiée (B1), avec un écart raisonnable par rapport aux chiffres annoncés.

### 6.5 Vocabulaire de draft bilingue (contribution principale)

Méthode standard : le draft vocab = les 32k tokens les plus fréquents dans les **réponses générées** du dataset d'entraînement.

Expériences à mener :
- **V-EN** : 32k tokens choisis sur un corpus anglais (comme les drafters publics).
- **V-FR** : 32k tokens choisis sur un corpus français.
- **V-MIX** : 32k tokens choisis sur un corpus FR+EN, avec une pondération.

À mesurer d'abord sans entraînement : la **couverture**, c'est-à-dire le pourcentage des tokens générés par le target en français qui sont **dans** le draft vocab. Un token hors du vocabulaire ne peut jamais être proposé. Cette analyse est rapide et peut déjà donner un premier résultat.

---

## 7. Données

### 7.1 Prompts d'entraînement

| Source | Langue | Usage |
|---|---|---|
| `angeluriot/french_instruct` | FR | Prompts d'instruction (utilisé par Quickscale, donc comparaison directe). |
| Autres datasets d'instructions françaises sous licence ouverte | FR | Pour diversifier. Vérifier les licences en phase 0. |
| UltraChat ou ShareGPT (sous-ensemble) | EN | Pour les mélanges FR/EN et pour éviter l'oubli. |

### 7.2 Réponses régénérées par le target (point essentiel)

Le drafter doit imiter **le target**, pas des réponses humaines. Donc :
- On garde **seulement les prompts**.
- Les réponses sont **régénérées par le target** (Qwen3-4B), en décodage glouton ou à basse température, avec **exactement le même chat template** qu'au moment de servir le modèle.
- Génération : vLLM sur Kaggle si ça marche sur T4, sinon `transformers` avec des batchs.
- Le dataset régénéré est **publié** sur Hugging Face.

### 7.3 Tailles visées

| Nom | Taille | Usage |
|---|---|---|
| FR-1k | 1 000 | Tests rapides |
| FR-5k | 5 000 | Comparable à Quickscale |
| FR-20k | 20 000 | Expérience principale |
| FR-50k | 50 000 | Optionnel, si le quota le permet |
| EN-20k | 20 000 | Mélanges |

### 7.4 Jeux d'évaluation (jamais utilisés pour l'entraînement)

| Jeu | Langue | Tâche |
|---|---|---|
| MT-Bench (EN) et MT-Bench French | EN / FR | Dialogue. Prompts parallèles, donc comparaison directe EN vs FR. |
| Traduction EN → FR (environ 200 phrases, par exemple un sous-ensemble de FLORES) | FR en sortie | Traduction |
| Résumé en français (environ 200 articles d'un dataset de résumé FR ouvert) | FR | Résumé |

Les identifiants exacts des datasets doivent être vérifiés en phase 0 (existence, licence, split de test).

---

## 8. Métriques

| Métrique | Définition | Priorité |
|---|---|---|
| **τ (acceptance length)** | Nombre moyen de tokens produits par cycle (k = 3 et k = 5) | **Principale** |
| Acceptance rate par position | α₁, α₂, α₃… | Principale |
| Écart FR – EN | τ_FR – τ_EN, pour chaque drafter | Principale |
| Régression EN | τ_EN(nouveau) – τ_EN(baseline B1) | Principale |
| Couverture du draft vocab | % des tokens générés en FR présents dans le draft vocab | Analyse |
| Speedup théorique | Estimé à partir de τ et du coût relatif drafter / target | Secondaire |
| Speedup réel (tokens/s) | Mesuré avec vLLM ou SGLang si un GPU compatible est disponible | Optionnel |
| Coût d'entraînement | Heures GPU Kaggle | Rapport |

Règles :
- Toujours rapporter **la moyenne et l'intervalle de confiance** (bootstrap sur les prompts).
- Même seed, mêmes prompts et mêmes paramètres pour toutes les comparaisons.
- Les métriques dépendent du décodage : on fixe **greedy** pour toutes les comparaisons.

---

## 9. Expériences

| ID | Expérience | Question |
|---|---|---|
| **E0** | Baselines B0, B1, B2 sur EN, FR, traduction et résumé | Q1 |
| **E1** | Couverture des vocabulaires V-EN / V-FR / V-MIX (sans entraînement) | Q4 |
| **E2** | Fine-tuning de B1 sur FR-1k, FR-5k, FR-20k | Q2 |
| **E3** | Fine-tuning de B1 avec mélanges FR/EN 100/0, 75/25, 50/50 (taille fixe) | Q3 |
| **E4** | Drafter from scratch avec V-MIX sur données FR+EN | Q4, Q5 |
| **E5** | Meilleure configuration évaluée sur les 3 tâches françaises | Q6 |
| **E6** (optionnel) | Reproduction sur Qwen3-1.7B, et/ou un modèle Mistral | Généralisation |

Pour chaque expérience :
- un fichier de configuration YAML dans `configs/` ;
- les résultats en JSON dans `results/` ;
- une ligne dans `results/summary.csv`.

---

## 10. Structure du dépôt

```
hyperglot/
├── README.md                  # ce fichier
├── LICENSE                    # Apache-2.0
├── pyproject.toml
├── configs/
│   ├── targets/               # qwen3_4b.yaml, qwen3_1p7b.yaml
│   ├── data/                  # fr_5k.yaml, mix_75_25.yaml, ...
│   └── experiments/           # e0_baselines.yaml, e2_ft_fr20k.yaml, ...
├── src/hyperglot/
│   ├── data/
│   │   ├── prompts.py         # chargement et nettoyage des prompts
│   │   ├── regenerate.py      # régénération des réponses par le target
│   │   └── chat_template.py   # application exacte du chat template
│   ├── vocab/
│   │   ├── build_vocab.py     # V-EN, V-FR, V-MIX + tables d2t / t2d
│   │   └── coverage.py        # analyse de couverture (E1)
│   ├── model/
│   │   ├── eagle3_head.py     # tête EAGLE-3 (plan B)
│   │   └── io.py              # chargement / export compatible vLLM-SGLang
│   ├── train/
│   │   ├── train_online.py    # boucle d'entraînement online avec TTT
│   │   └── checkpoint.py      # sauvegarde et reprise (coupures Kaggle)
│   ├── eval/
│   │   ├── acceptance.py      # évaluateur maison (greedy, chaîne)
│   │   ├── run_eval.py        # évalue un drafter sur tous les jeux
│   │   └── stats.py           # bootstrap, intervalles de confiance
│   └── utils/
├── notebooks/
│   ├── kaggle_regenerate.ipynb
│   ├── kaggle_train.ipynb
│   └── kaggle_eval.ipynb
├── scripts/                   # lanceurs en ligne de commande
├── tests/                     # tests unitaires (CPU, petits modèles)
├── results/                   # JSON par run + summary.csv
└── docs/
    ├── journal.md             # journal de bord (décisions, problèmes)
    └── report.md              # rapport final / brouillon d'article
```

---

## 11. Plan de travail par phases

Chaque phase a un objectif, des tâches et des **critères de validation**. On ne passe à la phase suivante qu'après validation.

### Phase 0 — Vérifications (≈ 2 jours)

Tâches :
- Rechercher les travaux récents : drafter EAGLE-3 français déjà publié ? Poids de Quickscale publiés ?
- Vérifier les identifiants et les licences : Qwen3-4B, drafters baselines, datasets FR, MT-Bench French, jeux de traduction et de résumé.
- Vérifier sur Kaggle : versions de PyTorch, CUDA, et si **vLLM** et **SGLang** s'installent et tournent sur T4.

Critères de validation :
- `docs/journal.md` contient un tableau avec chaque ressource (ID, licence, statut OK / KO).
- Une décision claire : moteur de génération (vLLM ou transformers) et framework d'entraînement (SpecForge, autre, ou plan B).

### Phase 1 — Squelette et évaluateur (≈ 1 semaine)

Tâches :
- Créer la structure du dépôt, `pyproject.toml`, les tests.
- Écrire `eval/acceptance.py` : évaluateur greedy en chaîne, avec acceptation par position et τ.
- Test de non-régression : la sortie en mode spéculatif est **identique** à la sortie normale.
- Charger un drafter public (B1) et l'évaluer sur un petit échantillon.

Critères de validation :
- Les tests passent sur CPU avec un tout petit modèle.
- Sur Kaggle, le τ de B1 en anglais est **cohérent** avec les chiffres publiés (environ 2,0 pour Qwen3-4B selon AngelSlim, avec leurs réglages). Documenter tout écart.

### Phase 2 — Mesure de base E0 + couverture E1 (≈ 1 semaine)

Tâches :
- Lancer E0 (B0, B1, B2) sur MT-Bench EN, MT-Bench FR, traduction, résumé.
- Lancer E1 : construire V-EN, V-FR, V-MIX et mesurer leur couverture.

Critères de validation :
- Un tableau EN vs FR avec intervalles de confiance.
- **Premier résultat publiable** : l'écart FR/EN existe-t-il sur Qwen3-4B, et quelle est la couverture du vocabulaire anglais en français ?

### Phase 3 — Données régénérées (≈ 1 semaine)

Tâches :
- Sélectionner et nettoyer les prompts FR et EN.
- Régénérer les réponses avec le target (même chat template, greedy).
- Publier `eagle-fr-regen-qwen3-4b` sur Hugging Face, avec une fiche de dataset.

Critères de validation :
- FR-5k et FR-20k prêts (FR-50k optionnel). EN-20k prêt.
- Un contrôle qualité sur 50 exemples (langue correcte, réponses non tronquées).

### Phase 4 — Entraînement (≈ 2 semaines)

Tâches :
- Pipeline d'entraînement online avec checkpoints et reprise.
- E2 (taille des données), puis E3 (mélanges), puis E4 (from scratch + V-MIX).
- Commencer chaque expérience sur Qwen3-1.7B pour valider, puis passer sur Qwen3-4B.

Critères de validation :
- Pour chaque run : config, courbes de perte, JSON de résultats, ligne dans `summary.csv`.
- Le meilleur drafter **améliore τ_FR** par rapport à B1, avec une régression EN documentée.

### Phase 5 — Évaluation finale et export (≈ 1 semaine)

Tâches :
- E5 : la meilleure configuration sur les 3 tâches françaises.
- Export au format vLLM / SGLang et test de chargement dans au moins un moteur, si possible.
- (Optionnel) Mesure du speedup réel en tokens/s.

Critères de validation :
- Le modèle se charge avec la commande documentée dans sa fiche Hugging Face, **ou** la limite est clairement documentée.

### Phase 6 — Publication (≈ 1 semaine)

Tâches :
- Publier les drafters sur Hugging Face (Apache-2.0 si les licences le permettent), avec des fiches complètes.
- Écrire `docs/report.md` : méthode, résultats, limites, crédits (Quickscale, EAGLE-3, SpecForge, AngelSlim).
- Publier les notebooks Kaggle publics pour reproduire à 0 €.
- Préparer un post (LinkedIn, r/LocalLLaMA) et, si les résultats sont bons, un court article (workshop).

### Phase 7 — Industrialisation : rendre le projet utilisable par les entreprises (ajoutée le 2026-11-19)

Objectif : passer d'un projet de recherche à un **outil** qu'une startup peut adopter sans risque.

Tâches, par priorité :
1. **Drafters « entreprise »** : appliquer la meilleure recette à `Ministral-3-8B-Instruct-2512` puis à `Qwen3-8B` (target sur 2 × T4).
2. **Outil « apportez vos données »** : `hyperglot train --target <modèle> --prompts mes_requetes.jsonl`, puis `hyperglot eval`. Il régénère les réponses avec le modèle de la startup, entraîne un drafter adapté à **son domaine** et mesure le gain.
3. **Benchmark en tokens/s et en euros** avec vLLM : latence et débit à batch 1, 8, 32 et 64 (le gain baisse quand le serveur est chargé, il faut le dire), coût par million de tokens, cible quantifiée (FP8 / AWQ) vs fp16.
4. **Sécurité juridique** : poids et données sous licence commerciale (Apache-2.0 / MIT), aucune dépendance non commerciale. **À traiter dès la phase 3** (voir journal : `french_instruct` reprend des prompts d'Alpaca, sous licence non commerciale).
5. **Qualité de production** : versions numérotées, fiches HF complètes avec une commande vLLM prête à copier, CI GitHub (tests + chargement vLLM), compatibilité vLLM / SGLang vérifiée, benchmarks sur des tâches métier en français (RAG, support client, résumé, e-mails).

Critères de validation :
- Un drafter Ministral-3-8B publié, qui se charge dans vLLM avec la commande de sa fiche, avec un gain mesuré en tokens/s en français.
- L'outil « apportez vos données » testé de bout en bout sur un petit jeu de requêtes.

---

## 12. Livrables publics

| Livrable | Où |
|---|---|
| Code (Apache-2.0) | GitHub `hyperglot` |
| Drafters EAGLE-3 FR / bilingues pour Qwen3-4B (et 1.7B) | Hugging Face |
| Dataset de réponses régénérées | Hugging Face |
| Notebooks reproductibles à 0 € | Kaggle (publics) |
| Tableau de résultats + rapport | `results/`, `docs/report.md` |

---

## 13. Risques et plans B

| Risque | Impact | Plan B |
|---|---|---|
| vLLM / SGLang ne tournent pas sur T4 | Pas de mesure en tokens/s, génération plus lente | Évaluateur maison (τ) + génération avec `transformers`. Mesure en tokens/s seulement si un GPU compatible est disponible gratuitement. |
| Overflow en fp16 (pas de bf16 sur T4) | Pertes NaN, sorties fausses | Calculer la perte en fp32, gradient scaling, vérifier les sorties du target en fp16 contre une référence. |
| SpecForge incompatible | Pas de framework prêt | Plan B : implémentation PyTorch minimale (section 6.3). |
| Quota Kaggle insuffisant | Moins d'expériences | Prioriser E0, E1, E2 (FR-5k et FR-20k). Les expériences E3, E4 et E6 sont optionnelles. |
| Gain faible en français | Résultat moins impressionnant | Un résultat négatif bien mesuré reste publiable : écart FR/EN, couverture du vocabulaire, analyse des limites. |
| Un drafter FR est publié entre-temps | Moins de nouveauté | Se positionner sur les questions Q3 à Q5 (mélange, vocabulaire, from scratch) et sur la reproductibilité à 0 €. |
| Licence d'une baseline non commerciale | Pas de redistribution | Utiliser la baseline seulement pour comparer, ne pas redistribuer ses poids. |

---

## 14. Règles de travail

1. **Une phase à la fois.** À la fin de chaque phase : résumé, résultats, problèmes, et validation par l'humain avant de continuer.
2. **Ne rien inventer.** Les identifiants de modèles et de datasets, les noms d'API et les chiffres doivent être vérifiés (doc officielle, page Hugging Face). Si une info n'est pas sûre, l'écrire dans `docs/journal.md` comme « à vérifier ».
3. **Petit d'abord.** Chaque script est testé sur CPU avec un tout petit modèle, puis sur Qwen3-1.7B, puis sur Qwen3-4B.
4. **Reproductibilité.** Seeds fixées, configs YAML, versions des librairies notées dans chaque fichier de résultats.
5. **Robustesse Kaggle.** Checkpoints fréquents, reprise automatique, pas de chemin codé en dur (utiliser des variables d'environnement pour `/kaggle/working`, le token HF, etc.).
6. **Secrets.** Ne jamais committer de token. Utiliser les « Secrets » Kaggle et `huggingface-cli login`.
7. **Journal.** Chaque décision importante et chaque problème rencontré va dans `docs/journal.md`, avec la date.
8. **Explications simples.** Le porteur du projet préfère des explications courtes et claires, en français simple.

---

## 15. Références

- Li et al., *EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test*, arXiv:2503.01840.
- Quickscale AI, *Pourquoi le speculative decoding sous-performe sur le français (et comment le résoudre)*, avril 2026 — https://quickscale.ai/2026/04/24/pourquoi-le-speculative-decoding-sous-performe-sur-le-francais-et-comment-le-resoudre/
- *Speculative Decoding Across Languages*, arXiv:2605.30580.
- *The Disparate Impacts of Speculative Decoding*, arXiv:2510.02128.
- *Towards Fast Multilingual LLM Inference: Speculative Decoding and Specialized Drafters*, arXiv:2406.16758.
- SwitchXDDD, *Multilingual EAGLE-3 Draft Head for Qwen3-8B (Hindi / Gujarati / English)*, 2026 — https://huggingface.co/SwitchXDDD/multilingual-eagle3-qwen3-8b
- *SPEED-Bench: A Unified and Diverse Benchmark for Speculative Decoding*, arXiv:2604.09557 (ICML 2026).
- *VocabTrim: Vocabulary Pruning for Efficient Speculative Decoding in LLMs*, arXiv:2506.22694 (ICML 2025).
- *FR-Spec: Accelerating Large-Vocabulary Language Models via Frequency-Ranked Speculative Sampling*, arXiv:2502.14856 (ACL 2025).
- *Out-of-Vocabulary Sampling Boosts Speculative Decoding*, arXiv:2506.03206.
- *NanoSpec: Accelerating Speculative Decoding using Minimalist In-Context Vocabularies*, arXiv:2605.26444.
- *FastDraft: How to Train Your Draft*, arXiv:2411.11055.
- *SpecForge: A Flexible and Efficient Open-Source Training Framework for Speculative Decoding*, arXiv:2603.18567 — https://github.com/sgl-project/SpecForge
- vLLM Speculators — https://blog.vllm.ai/2025/12/13/speculators-v030.html
- AngelSlim (Tencent), benchmarks EAGLE-3 Qwen3 — https://angelslim.readthedocs.io
- Red Hat, *Fly Eagle(3) fly: Faster inference with vLLM & speculative decoding*, 2025.