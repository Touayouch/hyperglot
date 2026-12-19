# Journal de bord — Hyperglot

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
  - **Impact :** il valide l'idée du vocabulaire FR+EN, mais il n'y a pas de comparaison contrôlée. **À citer.** Notre positionnement tient toujours : Qwen3, format standard, ablations (taille, mélange, vocabulaire, from scratch), entraînement sur GPU gratuits.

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

### Veille approfondie (2026-11-19) — projets proches

Recherche web, API Hugging Face (environ 2 000 modèles « eagle3 / speculator / drafter » passés en revue) et GitHub.

**Conclusion : aucun projet ne fait la même chose** (drafters EAGLE-3 français pour Qwen3, étude systématique, sur GPU gratuits). Mais deux travaux recouvrent une partie de notre hypothèse principale, et il **faut les citer** :

1. **`SwitchXDDD/multilingual-eagle3-qwen3-8b`** (juin 2026, Apache-2.0) : drafter EAGLE-3 pour Qwen3-8B en **hindi / gujarati / anglais**. **Même mécanisme que notre E1** : le draft vocab anglais de 32k ne couvre qu'environ 50 % des tokens indiens. Ils reconstruisent le vocab sur des données multilingues, et observent que τ suit la couverture (**r = +0,95 sur 8 langues**). Données : environ 2 100 exemples FLORES régénérés par la cible.
   - **Limites qu'ils signalent** : forte **régression en anglais** (τ 2,37 → 1,40), un seul domaine, petit jeu de données, un seul seed.
   - Une étude « Cross-Lingual EAGLE-3 for Indic Languages » est annoncée (« link TBD ») : introuvable pour l'instant.
   - **Conséquence pour nous :** le mécanisme « couverture du vocab » n'est plus une découverte en soi. **Notre apport** : le français, une étude systématique (taille des données, ratio FR/EN, vocab V-MIX, fine-tuning vs from scratch), et surtout **sans régression en anglais** grâce au mélange, là où ils échouent.
2. **`VincentG1234/llama3.1-8B-eagle3-finetuned-fr`** (mars 2026, MIT, format `speculators`, cible Llama-3.1-8B, draft vocab 32k, sans fiche descriptive, 35 téléchargements). C'est un drafter EAGLE-3 **fine-tuné en français**. Lien avec Quickscale **non confirmé** (même cible, même format, publié un mois avant leur article). Ce n'est pas pour Qwen3, et il n'y a ni mesure ni description.
3. Déjà connus : Quickscale (Llama-3.1-8B, fine-tuning 5k, sans poids officiels publiés) et `gagni/lfm3-1.7b-eagle-loco` (LFM3, EN+FR, format propriétaire).

**Autres travaux à citer :**
- *Speculative Decoding Across Languages* / *…and the Curse of Multilinguality* (arXiv 2605.30580) : acceptation liée au niveau de ressources de la langue ; la distillation généralise mal.
- **SPEED-Bench** (NVIDIA, ICML 2026, arXiv 2604.09557) : le vocab réduit des drafters EAGLE-3 pénalise surtout la catégorie multilingue (environ 72 % de couverture à 16k tokens, contre environ 90 % en moyenne).
- **VocabTrim** (ICML 2025, arXiv 2506.22694) : réduction du vocab de draft ; signale le risque pour les tâches multilingues.
- **FR-Spec** (ACL 2025, arXiv 2502.14856) : draft sur un sous-vocabulaire classé par fréquence.
- **Alternatives sans réentraînement** au problème de couverture, à considérer comme **baselines** : *Out-of-Vocabulary Sampling* (RDK, arXiv 2506.03206) et **NanoSpec** (vocab dynamique par contexte, arXiv 2605.26444).
- *Towards Fast Multilingual LLM Inference* (arXiv 2406.16758) : drafters spécialisés par langue, mais pas EAGLE.
- Drafters bilingues **chinois-anglais** pour Qwen3-32B (`CMBTech/CMB-Qwen3-32B-Eagle3`, `Zhihu-ai/Zhi-Create-Qwen3-32B-Eagle3`) : même idée de mélange, autre langue.
- GitHub `kasheww-nutt/speculative-decoding-multilingual` (nov. 2026) : acceptation en hindi et ourdou.

**À faire :**
- mettre à jour la section 3 du README (positionnement) ;
- évaluer `VincentG1234/...-fr` si on ajoute une cible Llama ;
- envisager RDK / NanoSpec comme baselines « sans entraînement ».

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
- **2026-11-18 — Passage à la phase 1 validé par le porteur du projet**, sans attendre le test Kaggle. Ce test n'est pas bloquant : l'évaluateur maison est obligatoire de toute façon et se développe sur CPU. Les choix de moteur et de framework restent à faire après le test (fin de phase 1 au plus tard).

---

## Phase 1 — Squelette et évaluateur

- 2026-11-18 — Environnement local : WSL Ubuntu, Python 3.12.3, CPU seulement (12 cœurs, 15 Go de RAM, pas de GPU). Dans le venv `.venv` : torch 2.15.0+cpu, transformers 5.23.0.
- 2026-11-18 — Code écrit :
  - `model/eagle3_head.py` : tête EAGLE-3 en PyTorch pur ;
  - `model/io.py` : chargement et sauvegarde au format public ;
  - `eval/target.py` : target + hidden states aux + KV cache ;
  - `eval/drafters.py` : EAGLE-3, n-gram (B2), aucun (B0), oracle et constant pour les tests ;
  - `eval/acceptance.py` : boucle spéculative greedy en chaîne, τ, α_i ;
  - `eval/stats.py` : bootstrap sur les prompts.
- 2026-11-18 — **Problème :** dans transformers 5, `DynamicCache.crop(n)` refuse un n positif. **Correction :** on appelle `crop(-nb_tokens_à_retirer)`, qui fonctionne avec la v4 et la v5.
- 2026-11-18 — **Tests CPU : 31 réussis.** La sortie spéculative est identique à la génération normale pour B0, n-gram, oracle, constant et EAGLE-3 aléatoire, avec k = 3 et 5, avec et sans cache. Notre génération greedy est identique à `model.generate`.
- 2026-11-18 — Format du checkpoint `AngelSlim/Qwen3-1.7B_eagle3` : `pytorch_model.bin` en fp16, avec les clés `fc`, `midlayer.*`, `norm`, `lm_head` (32000 × 2048), `d2t` (int64) et `t2d` (bool, 151936). Il n'y a pas d'`embed_tokens` : la tête utilise les embeddings du target. Le dépôt contient `License_AngelSlim_model_and_dataset.txt` (Apache 2.0 d'après une copie vue sur le web, **texte complet à relire**).
- Convention des couches aux : indices `hidden_states` HF = [2, L//2, L-3], comme vLLM et SpecForge. Pour Qwen3-1.7B (28 couches), cela donne [2, 14, 25] ; pour Qwen3-4B (36 couches), [2, 18, 33]. **Validé** si le τ de B1 est cohérent avec la valeur publiée (voir ci-dessous).
- 2026-11-19 — **Premier test réel** (Qwen3-1.7B + `AngelSlim/Qwen3-1.7B_eagle3`, CPU fp32, 1 prompt) : le drafter propose « ynthesis is is » et le target prédit « ynthesis is a a ». Les 2 premiers tokens sont acceptés, ce qui suggère que le chargement et les couches aux sont corrects. **Pas encore de mesure de τ.**
- 2026-11-19 — **Problème :** sur CPU (6 threads), une vérification du target prend environ 1,3 s, et le drafter recalculait la LM head (32k) sur toute la séquence. **Correction :** calcul des logits du drafter sur la dernière position seulement (`last_only=True`). Le premier run complet a été arrêté après environ 35 min sans résultat, faute d'affichage de progression.
- 2026-11-19 — **Premier τ réel** (`results/check_b1_cpu_qwen3_1p7b_small.json`) : Qwen3-1.7B + AngelSlim B1, CPU fp32, k = 2, 48 tokens max, 4 prompts écrits à la main par langue (parallèles EN/FR), mode non-thinking.

  | Langue | τ | IC 95 % (bootstrap) | α₁ | α₂ |
  |---|---|---|---|---|
  | EN | 1,86 | [1,72 ; 2,00] | 0,549 | 0,314 |
  | FR | 1,31 | [1,23 ; 1,43] | 0,248 | 0,062 |

  - **Écart FR/EN net** : les intervalles ne se chevauchent pas. C'est un premier signal pour Q1, mais l'échantillon est tout petit : à confirmer sur MT-Bench complet.
  - **τ EN = 1,86, contre 2,17 publié par AngelSlim** (k = 2, MT-Bench, vLLM). Écart à expliquer. Hypothèses **à vérifier** :
    1. AngelSlim a peut-être évalué en mode thinking (le chat template de Qwen3 l'active par défaut) ;
    2. seulement 4 prompts et 48 tokens ;
    3. fp32 chez nous contre bf16 chez eux ;
    4. un détail d'implémentation de la tête.
    Test prévu : refaire la mesure avec `enable_thinking=True` sur MT-Bench EN.
- 2026-11-19 — `data/prompts.py` : MT-Bench EN (FastChat, `question.jsonl` sur GitHub) et FR (`bofenghuang/mt-bench-french`). 80 questions, **mêmes `question_id`**. Le fichier FR contient aussi `original_turns`. Attention : certaines questions FR sont **adaptées** (la Corse au lieu d'Hawaï), donc les paires ne sont pas strictement des traductions.
- 2026-11-19 — `eval/run_eval.py` + configs `configs/experiments/e0_baselines_qwen3_{1p7b,4b}.yaml` : 2 tours, k ∈ {3, 5}, reprise automatique (un run déjà fait est sauté). Test rapide réussi (1 prompt, 16 tokens, CPU) : JSON et `summary.csv` sont bien écrits.
- 2026-11-19 — **Accès Kaggle par API** (CLI `kaggle` 2.2.5 dans le venv, jeton déjà présent dans `~/.kaggle`, hors dépôt). `scripts/kaggle_push.sh [limit]` :
  - envoie le dernier commit comme dataset **privé** `hassantouayouch/eagle-fr-code` ;
  - lance le notebook **privé** `hassantouayouch/eagle-fr-eval` sur GPU T4 x2 (`--accelerator NvidiaTeslaT4`), avec Internet activé.
  Premier lancement : petit run de test (`limit=3`).
- 2026-11-19 — **Résultat du run de test Kaggle** (3 prompts par jeu ; sortie dans `results/kaggle/test_limit3/`, non commitée) :
  - **Environnement (phase 0)** : Python 3.13.16, torch 2.11.0+cu130, CUDA 13.0, transformers 5.20.2, 2 × Tesla T4 (cc 7.5, 15,6 Go), 20,9 Go de disque libre. vLLM et SGLang ne sont pas préinstallés (leur test reste à faire). `torch.cuda.is_bf16_supported()` répond True sur T4, mais le bf16 y est émulé, pas natif : on reste en fp16.
  - **Non-régression en fp16 sur T4 : OK.** 6/6 sorties identiques à la génération normale.
  - **Vitesse** : environ 40 à 100 s par run de 3 prompts. Pour le run complet, on estime environ 3 h de session.
  - Premiers chiffres (indicatifs, 3 prompts) :
    - non-thinking, k = 2 : τ EN = 1,69, τ FR = 1,30 ;
    - thinking, k = 2 : τ EN = 1,65, τ FR = 1,53 ;
    - E0 k = 3 : B1 EN 1,84 / FR 1,40, n-gram EN 1,19 / FR 1,29.
    Le mode thinking ne semble **pas** expliquer l'écart avec les 2,17 d'AngelSlim en EN, mais l'échantillon est trop petit pour conclure.
  - Avertissement nbformat « cellule sans id » : corrigé dans le générateur.
---

## Phase 2 — E1 : couverture des vocabulaires (2026-11-19)

**Protocole** (`scripts/e1_coverage.py`, `configs/experiments/e1_coverage.yaml`, sortie `results/e1_coverage/`) :
- Tokenizer de Qwen3. Une réponse « assistant » par conversation, suivie de `<|im_end|>`.
- FR : `angeluriot/french_instruct`, sans le code. EN : `ultrachat_200k` (train_sft).
- Pour chaque langue : 20 000 réponses pour construire les vocabulaires, et 2 000 autres réponses pour mesurer la couverture.
- IC par bootstrap sur les réponses. Durée : 218 s sur CPU.

| Vocabulaire (32k) | Couverture EN | Couverture FR | Écart FR − EN |
|---|---|---|---|
| AngelSlim 1.7B | 96,57 % [96,43 ; 96,70] | 78,42 % [78,13 ; 78,73] | −18,1 pts |
| AngelSlim 4B | 97,89 % [97,75 ; 98,01] | 74,26 % [73,93 ; 74,59] | −23,6 pts |
| WhiFlash 4B | 98,11 % [97,97 ; 98,23] | 70,43 % [70,07 ; 70,82] | −27,7 pts |
| V-EN | 98,56 % | 78,04 % | −20,5 pts |
| V-FR | 87,53 % | 99,75 % | +12,2 pts |
| V-MIX 25 % FR | 98,34 % | 99,26 % | +0,9 pt |
| V-MIX 50 % FR | 98,24 % | 99,47 % | +1,2 pt |
| V-MIX 75 % FR | 98,01 % | 99,60 % | +1,6 pt |

**Constats :**
- **Entre 22 et 30 % des tokens d'une réponse française sont hors du draft vocab des drafters publics.** Ces tokens ne peuvent **jamais** être proposés. En anglais, cette part n'est que de 2 à 3,5 %.
- Exemples de tokens absents :
  - de WhiFlash : « les », « vous », « qui », « dans », « pas », « il » ;
  - d'AngelSlim 4B : « peut », « être », « sont », « avec », « nous », « votre ».
- **Surprise :** `<|im_end|>` est **absent du vocab d'AngelSlim 1.7B**. Ce drafter ne peut donc jamais proposer la fin de réponse. **Vérifié :** seul AngelSlim 1.7B est concerné. AngelSlim 4B et WhiFlash 4B contiennent bien `<|im_end|>` (151645).
- **V-MIX** couvre plus de 99 % du français tout en gardant 98 % de l'anglais, soit autant ou mieux que les vocabs publics en EN. **Premier résultat favorable à l'hypothèse principale (Q4)** : un vocabulaire bilingue ne coûte presque rien en anglais.

**Limites (à écrire dans le rapport) :**
- Corpus proxy : ce ne sont pas des réponses de Qwen3. À refaire sur les réponses régénérées (phase 3) et sur les tokens générés en E0 (désormais enregistrés par `run_eval`).
- Nos V-EN, V-FR et V-MIX sont construits sur la **même distribution** que le jeu de test. Ils sont donc avantagés face aux vocabs publics, construits sur d'autres données. La comparaison juste est entre V-EN et V-MIX, pas entre les vocabs publics et V-MIX.
- La couverture est une **borne** : un token couvert n'est pas forcément bien prédit.

---

## Phase 1/2 — Run Kaggle complet (2026-11-19, environ 2 h 40 de session, 2 × T4, fp16)

Résultats dans `results/b1_check_*`, `results/e0_baselines_qwen3_1p7b/` et `results/summary.csv`. 80 questions MT-Bench par langue.

**Validation B1** (AngelSlim 1.7B, k = 2, 1er tour, 512 tokens max) :

| Mode | τ EN | τ FR |
|---|---|---|
| non-thinking | 1,878 [1,831 ; 1,927] | 1,543 [1,499 ; 1,593] |
| thinking | 1,720 [1,692 ; 1,750] | 1,645 [1,613 ; 1,679] |

- Publié par AngelSlim : 2,17. **Notre τ EN est plus bas de 0,29.** Le mode thinking n'explique pas l'écart (il donne même un τ EN plus bas). **Cause inconnue, à investiguer.** Pistes :
  1. les indices des couches aux (décalage d'une couche ?) : tester des variantes ;
  2. l'arithmétique bf16/H20 chez eux, fp16/T4 chez nous ;
  3. des détails de leur benchmark (1024 tokens, Alpaca, etc.).

**E0** (2 tours, 256 tokens max par tour) :

| Drafter | k | τ EN | τ FR | Écart FR − EN |
|---|---|---|---|---|
| B1 AngelSlim | 3 | 2,101 [2,034 ; 2,173] | 1,656 [1,597 ; 1,723] | −0,45 |
| B1 AngelSlim | 5 | 2,236 [2,149 ; 2,330] | 1,699 [1,632 ; 1,776] | −0,54 |
| B2 n-gram | 3 | 1,384 [1,334 ; 1,439] | 1,496 [1,447 ; 1,554] | +0,11 |
| B2 n-gram | 5 | 1,426 [1,367 ; 1,490] | 1,563 [1,503 ; 1,634] | +0,14 |

- **Q1 : l'écart FR/EN existe sur Qwen3-1.7B.** τ baisse d'environ 21 % (k = 3) à 24 % (k = 5) en français. α₁ = 0,58 en EN contre 0,39 en FR (k = 3). Les IC ne se chevauchent pas.
- Le n-gram fait **mieux en FR qu'en EN**, à vérifier : réponses FR plus répétitives, ou recopiant le prompt ? En FR, le n-gram (k = 5 : 1,56) n'est pas loin de B1 (1,70).

**PROBLÈME — non-régression en fp16 :** sur le run non-thinking, la sortie spéculative n'est identique à la génération normale que pour **59/80 prompts EN et 56/80 FR**. Le test à 3 prompts (6/6) ne l'avait pas montré.
- Cause probable (**à confirmer**) : en fp16, vérifier k + 1 tokens en une passe ne donne pas exactement les mêmes logits que de les décoder un par un (ordre des opérations différent). Quand deux tokens sont presque à égalité, l'argmax change, puis les deux sorties divergent. Ce n'est pas un bug de l'algorithme : sur CPU en fp32, les 31 tests sont exacts.
- Impact sur τ : τ mesure bien le processus spéculatif (le drafter est comparé à l'argmax du target dans la passe de vérification), donc **les τ restent valides**. Mais le critère « sortie identique » du README n'est pas tenu en fp16. vLLM et SGLang ont la même limite.
- **À faire :**
  1. enregistrer la position de la première divergence et l'écart de logits (top-1 − top-2) à cet endroit, pour confirmer l'hypothèse des quasi-égalités ;
  2. rendre la référence greedy plus stable, ou documenter un critère « identique sauf quasi-égalité ».

## Diagnostics (2026-11-19, run Kaggle v3, environ 30 min, 30 questions MT-Bench par langue, k = 2, 1er tour)

**1. Couches aux** (`diag_aux_layers_qwen3_1p7b`, 256 tokens max) :

| Couches | τ EN | τ FR |
|---|---|---|
| [2, 14, 25] (défaut) | **1,761** [1,694 ; 1,829] | **1,395** [1,337 ; 1,458] |
| [1, 13, 24] (−1) | 1,703 | 1,351 |
| [3, 15, 26] (+1) | 1,605 | 1,286 |

→ **La convention par défaut est la bonne** : elle donne le meilleur τ dans les deux langues. L'écart avec les 2,17 d'AngelSlim ne vient pas des couches. Il reste inexpliqué, et la précision ne semble pas en cause (le test CPU en fp32 donnait aussi environ 1,86). **Prochain test décisif :** mesurer τ avec **vLLM** (le moteur d'AngelSlim) sur les mêmes prompts. Si vLLM donne aussi environ 1,9, notre évaluateur est validé et l'écart vient de leur protocole.

**2. Divergences en fp16** (`diag_lossless_qwen3_1p7b`, 512 tokens max) : identiques pour 15/30 prompts EN et 19/30 FR.
- Sur les **26 divergences**, l'écart de logits top-1 − top-2 du greedy à la position de divergence vaut **0** (égalité parfaite) **20 fois**, et 0,016 ou 0,031 (1 à 2 pas d'arrondi fp16) **6 fois**. L'écart médian sur les autres positions est de 1,8 à 9,2.
- **Hypothèse confirmée** : les divergences viennent uniquement d'**égalités d'arrondi fp16** entre deux tokens. Les logits du target sont en fp16, avec une résolution d'environ 0,016 à 0,03 à ces valeurs, donc les égalités sont fréquentes. Une passe à k + 1 tokens et une passe à 1 token arrondissent différemment. Ce n'est **pas un bug** de l'algorithme.
- **Correctif à tester** : calculer la LM head du target en **fp32** (copie fp32 de `lm_head`, environ 1,2 Go pour 1.7B et 1,6 Go pour 4B). Cela devrait faire disparaître la plupart des égalités, mais pas les écarts venant des couches internes.

## Run Kaggle v4 (2026-11-19, environ 35 min)

**Correctif « LM head du target en fp32 »** (`diag_lossless_fp32head_qwen3_1p7b`, mêmes 30 prompts que v3) :

| | identiques EN | identiques FR | τ EN | τ FR |
|---|---|---|---|---|
| fp16 pur (v3) | 15/30 | 19/30 | 1,780 | 1,428 |
| LM head fp32 | **22/30** | **26/30** | 1,778 | 1,432 |

- Le correctif supprime les égalités exactes. Les 12 divergences restantes ont un écart top-1 − top-2 de **0,002 à 0,03**. Ce sont des quasi-égalités issues des couches internes en fp16, impossibles à supprimer sans passer tout le modèle en fp32 (trop gros pour T4 en 4B).
- τ est inchangé (les écarts sont dans les IC) : les τ mesurés jusqu'ici restent valides.
- **Décision proposée** : utiliser `fp32_lm_head: true` par défaut pour les évaluations. Remplacer le critère du README « sortie identique » par « identique, sauf divergence sur une quasi-égalité (écart top-1 − top-2 < 0,05) ». Ce dernier critère est vérifié sur 100 % des divergences observées (38/38).

**vLLM** : échec de l'**installation**. Sur Kaggle, `python -m venv` n'a pas `ensurepip`. Ce n'est pas une incompatibilité avec la T4. **Correction :** `kaggle_vllm_check.sh` utilise maintenant `uv venv` + `uv pip install vllm`. Relance prévue.

## Run Kaggle v6 — vLLM sur T4 (2026-11-19, environ 16 min)

- **vLLM 0.34.0 s'installe et tourne sur T4** en fp16 avec EAGLE-3 (AngelSlim 1.7B, k = 2). Il s'installe dans un venv `uv` séparé, en environ 10 min. Débit : environ 1 000 tokens/s générés en batch, contre environ 25 tokens/s pour notre évaluateur. Deux essais ratés avant (v4 : `venv` sans pip ; v5 : `uv` sans `--python` a installé ailleurs).
- **Validation de l'évaluateur maison (critère de la phase 1) : OK.** Mêmes 80 prompts MT-Bench (1er tour, greedy, non-thinking, 512 tokens, k = 2) :

| | τ EN | α EN | τ FR | α FR |
|---|---|---|---|---|
| vLLM 0.34.0 | 1,881 | [0,567 ; 0,314] | 1,549 | [0,373 ; 0,176] |
| Évaluateur maison | 1,878 | [0,565 ; 0,314] | 1,543 | [0,370 ; 0,173] |

  Écart ≤ 0,006 sur τ. Notre implémentation de la tête EAGLE-3 et de la boucle de vérification est donc **conforme à vLLM**. Les 2,17 annoncés par AngelSlim viennent de **leur protocole** (H20, bf16, autre mélange de jeux, 1 024 tokens…), pas d'une erreur chez nous. À écrire dans le rapport.
- Le statut ERROR de la v6 vient de la dernière cellule du notebook (`summary.csv` absent : il n'y avait pas de run maison). Ce n'est pas une erreur de mesure.

### Phase 0 — Décisions (mises à jour)

- **Moteur de génération (phase 3) : vLLM 0.34.0** sur Kaggle T4, fp16, dans un venv `uv` (`scripts/kaggle_vllm_check.sh`). Il est environ 40 fois plus rapide que `transformers` pour régénérer les réponses.
- **Évaluation : l'évaluateur maison reste la source de vérité** (τ, α par position, IC, contrôle de non-régression). vLLM sert de contre-vérification.
- **SGLang : non testé.** Ce n'est plus nécessaire, puisque vLLM couvre le besoin.
- **Framework d'entraînement : encore à décider** au début de la phase 4. SpecForge n'est pas testé sur T4. Le plan B (implémentation maison) est crédible, car la tête EAGLE-3 maison est validée contre vLLM.

- **2026-11-19 — Phases 0 et 1 validées par le porteur du projet.** Lancement d'E0 sur Qwen3-4B (cible principale) : B1 AngelSlim 4B, B1 WhiFlash 4B, B2 n-gram ; MT-Bench EN (GPU 0) et FR (GPU 1) ; k = 3 et 5 ; 2 tours ; `fp32_lm_head`. Estimation : environ 4 h de session.

## Orientation « entreprises » (2026-11-19)

- **Décision (validée par le porteur du projet)** : cible « entreprise » = `mistralai/Ministral-3-8B-Instruct-2512-BF16`, puis `Qwen/Qwen3-8B`. Qwen3-4B reste le terrain des ablations. Nouvelle **phase 7 (industrialisation)** ajoutée au README.
- **Ministral 3 8B** (vérifié sur HF) :
  - Apache-2.0, non gated, 8,92B paramètres (vision comprise) ;
  - texte : 34 couches, hidden 4096, 32 têtes / 8 KV, head_dim 128, vocab 131 072, RoPE **yarn** ;
  - la version par défaut est en **FP8 statique** (non supporté sur T4), d'où la version `-BF16` ;
  - architecture `Mistral3ForConditionalGeneration` : pas de mapping `AutoModelForCausalLM` dans transformers 5.23, il faut un chargeur adapté.
  - Drafter existant : `flaitenberger/economize-eagle3-Ministral-3-8B-Instruct-2512` (4 nov. 2026, format « economize » non standard, 0 téléchargement, vocab 32 768) → baseline B1 possible si on convertit son format.
- **Licence des données (point bloquant pour les entreprises)** : `angeluriot/french_instruct` est sous MIT, mais reprend des prompts d'**Alpaca (CC BY-NC 4.0)**, de Dolly (CC BY-SA), etc. Même en ne gardant que les prompts, la réutilisation commerciale est **à clarifier**. **À faire en phase 3** : filtrer par champ `source` pour exclure les sources non commerciales, ou utiliser des prompts à licence claire.

## E0 sur Qwen3-4B, cible principale (run Kaggle v7, 2026-11-19, environ 3 h 20, LM head fp32)

80 questions MT-Bench, 2 tours, 256 tokens max par tour. Résultats dans `results/e0_baselines_qwen3_4b/`.

| Drafter | k | τ EN | τ FR | Écart FR/EN | α₁ EN | α₁ FR |
|---|---|---|---|---|---|---|
| B1 AngelSlim 4B | 3 | 2,168 [2,116 ; 2,226] | 1,530 [1,484 ; 1,581] | **−29 %** | 0,632 | 0,347 |
| B1 AngelSlim 4B | 5 | 2,247 [2,190 ; 2,311] | 1,541 [1,493 ; 1,595] | **−31 %** | 0,628 | 0,345 |
| B1 WhiFlash 4B | 3 | 2,625 [2,562 ; 2,692] | 1,598 [1,543 ; 1,661] | **−39 %** | 0,728 | 0,341 |
| B1 WhiFlash 4B | 5 | 3,028 [2,927 ; 3,139] | 1,651 [1,586 ; 1,726] | **−45 %** | 0,717 | 0,330 |
| B2 n-gram | 3 | 1,322 | 1,400 | +6 % | 0,169 | 0,201 |
| B2 n-gram | 5 | 1,352 | 1,446 | +7 % | 0,158 | 0,183 |

**Constats (Q1) :**
- **L'écart FR/EN est plus fort sur 4B que sur 1.7B** (−29 à −45 %, contre −21 à −24 %). Tous les IC sont disjoints.
- **Un meilleur drafter anglais n'aide presque pas en français.** WhiFlash (464k exemples, TTT 7) gagne +0,46 à +0,78 de τ en EN par rapport à AngelSlim, mais seulement +0,07 à +0,11 en FR. α₁ FR vaut environ 0,34 pour les deux. Cela concorde avec E1 : WhiFlash a la plus faible couverture FR (70,4 %), et les tokens hors vocab plafonnent l'acceptation.
- En FR, les drafters EAGLE-3 publics (τ ≈ 1,53 à 1,65) font à peine mieux que le **n-gram sans entraînement** (1,40 à 1,45).
- Le n-gram fait encore mieux en FR qu'en EN : à étudier (réponses FR plus répétitives ?).

## Faisabilité Ministral 3 8B sur 2 × T4 (run Kaggle v8, 2026-11-20, environ 14 min)

`mistralai/Ministral-3-8B-Instruct-2512-BF16`, résultats dans `results/feasibility/`.

- **transformers, fp16, réparti sur 2 GPU : OK.**
  - Chargement en 145 s, **8,9 Go par GPU** (LM head fp32 comprise), 34 couches.
  - **Marge fp16 confortable** : max |h| = 640 (à comparer à 65 504), soit une marge **×102**, bien plus que Qwen3-1.7B (×4,4, max 14 872).
  - Réponses FR et EN cohérentes et de bonne qualité.
  - Couches aux [2, 17, 31] : features [T, 12 288], toutes finies.
  - Évaluateur maison (n-gram) : sortie identique au greedy.
  - Greedy HF lent (8 tok/s, pipeline sur 2 GPU) : normal, l'évaluation spéculative sera longue.
- **Comparaison fp16 vs bf16 : non faite** (OOM au chargement bf16). C'est un défaut du script : le modèle fp16 n'était pas libéré, car les hooks gardaient des références. Pas bloquant vu la marge ×102. À corriger si besoin.
- **vLLM 0.34, tensor parallel 2, fp16 : OK.** Format HF accepté directement, sans le mode « mistral ». **666 tok/s en FR et 716 tok/s en EN** (batch 80, 256 tokens). Pour la phase 3 : 20k réponses × environ 500 tokens ≈ 10 M tokens, soit **environ 4 à 5 h** de régénération.
- **Risque identifié pour la phase 4 (entraînement)** : il reste environ 5,5 Go par GPU après le target. Une tête EAGLE-3 de taille standard pour hidden 4096 (MLP 14 336, lm_head 32k) fait environ 0,4B paramètres, soit environ 7 Go en fp32 avec Adam : **ça ne tient pas tel quel**. Pistes : Adam 8 bits, MLP plus étroit, poids du drafter en fp16 avec master fp32 partiel, ou gradient checkpointing côté drafter. À trancher au début de la phase 4.

**Conclusion : Ministral 3 8B est faisable sur Kaggle (2 × T4)**, pour l'évaluation et la régénération, et probablement pour l'entraînement moyennant une optimisation de la mémoire.

---

## Phase 3 — Données régénérées (2026-11-20)

- **Phases 0, 1 et 2 validées** (MT-Bench suffit pour Q1). Traduction et résumé reportés à E5.
- **Sélection des prompts** (`configs/data/prompts_v1.yaml`, `scripts/build_prompts.py`, stats dans `results/data/prompts_v1_stats.json`) :
  - **FR** : 25 807 prompts de `french_instruct`, **uniquement des sources à licence compatible commercial**. Licences vérifiées sur HF : HC3 CC BY-SA 4.0, Evol Instruct MIT, Dolly CC BY-SA 3.0, Logic Inference OA Apache 2.0, GSM8K MIT, Aya Apache 2.0, OASST Apache 2.0. **Exclus** : Alpaca (CC BY-NC), LIMA (other, gated), WikiHow (non commercial), ShareGPT (flou), ENS Sup et Doremiti (inconnu). Quotas par source (Logic et GSM8K limités à 7 %), code ≤ 8 %.
  - **EN** : 22 000 prompts d'`ultrachat_200k` (MIT).
  - Premier message utilisateur seulement. Dédoublonnage (texte normalisé) et **exclusion des prompts MT-Bench** (1 621 retirés). 4 prompts « NSFW » exclus.
  - **Build reproductible** : versions des datasets HF figées, et empreintes SHA-256 vérifiées. Le build sur Kaggle donne des fichiers IDENTIQUES au build local.
- **Incident réseau** : l'envoi de fichiers de données vers Kaggle reste bloqué depuis la connexion locale (29 Mo, puis 9 Mo en gzip : plus de 15 min sans résultat), alors que le téléchargement est normal (environ 1,5 Mo/s) et que l'envoi du code (1,4 Mo) fonctionne. **Contournement** : les prompts sont construits directement sur Kaggle (voir ci-dessus).
- **Test de régénération** (run v9, 200 prompts, Qwen3-4B, vLLM 0.34, greedy, non-thinking, 1 536 tokens max) — `results/data/qc_regen_test_v9.json` :
  - qualité bonne (relecture de 12 exemples) ; langue correcte à 100 % en EN et 96 % en FR (les 3 « EN » sont à vérifier : probablement des réponses très chargées en code) ; aucune réponse vide ni en boucle ;
  - **tronquées à 1 536 tokens : 17 % en EN, 8 % en FR**. Longueur moyenne 839 tokens (EN) et 684 (FR).
  - Débit trop faible avec des shards de 100 (environ 220 tok/s par GPU, le GPU attend les réponses les plus longues). → shards de 2 000.
- **Décision** : on **garde les réponses tronquées**, avec un marqueur (`finish_reason`). Ce sont de vraies sorties du target, donc un signal valide pour le drafter, et l'entraînement coupe de toute façon à 2 048 tokens. Le critère « réponses non tronquées » du README s'applique au contrôle qualité, pas à l'utilité pour l'entraînement.

---

## Phase 4 — Code d'entraînement (2026-11-20, écrit pendant la régénération)

- **TTT** (`Eagle3Head.ttt_forward`) : `steps` pas de draft déroulés pour toutes les positions d'un coup. Au pas s, la chaîne i reçoit le vrai token x_{i+1+s} et prédit x_{i+2+s}. Elle voit les clés du pas 0 en causal et ses propres clés des pas 1..s (diagonale). **Test : identique à l'inférence pas à pas à 1e-9 près** (float64, toutes les chaînes et tous les pas). L'inférence étant validée contre vLLM, l'entraînement optimise exactement ce qui est mesuré.
- **`train/train_online.py`** :
  - mode online ; target gelé sur cuda:0, drafter sur cuda:1 ;
  - perte = entropie croisée avec la distribution du target renormalisée sur le draft vocab, pondérée par `step_decay^s`. Les tokens hors vocab sont exclus de la perte mais comptés comme échecs dans l'accuracy ;
  - AMP fp16 + GradScaler (T4) ; AdamW, warmup + cosinus ;
  - init `scratch` : vocab V-MIX construit sur les réponses d'entraînement, tokens de fin **toujours inclus**, lm_head initialisée avec les lignes du target ;
  - checkpoint atomique toutes les 30 min et **reprise automatique** ; export au format public.
- **`train/data.py`** : sous-ensembles emboîtés et reproductibles (FR-1k ⊂ FR-5k ⊂ FR-20k), validation séparée (200 exemples par langue).
- **Tests CPU** (`tests/test_train.py`) : la perte baisse ; l'export se recharge ; le drafter entraîné ne change pas la sortie (identique au greedy) et donne τ > 1 ; la reprise après coupure (arrêt au pas 5) va bien jusqu'au bout. **40 tests au total, tous OK.**
- **Logistique Kaggle** : chaque nouvelle version d'un notebook **remplace sa sortie**. `eagle-fr-eval` v10 contient la régénération : **ne plus le relancer**. Les entraînements passent par un notebook séparé (`KERNEL=eagle-fr-train`), qui lit la sortie d'`eagle-fr-eval` en entrée (`EXTRA_KERNELS`).
- Config E2 : `configs/experiments/e2_ft_fr5k_qwen3_4b.yaml` (fine-tuning d'AngelSlim 4B, variantes 1k / 5k / 20k via `--set`).

---

## INCIDENT — régénération complète perdue (2026-11-20)

- Le run v10 (47 807 prompts, Qwen3-4B, shards de 2 000, 2 GPU) a tourné **12 h** (de 01:33 à 13:34) puis a été **coupé par Kaggle** (`CANCEL_ACKNOWLEDGED`). **Kaggle n'a gardé AUCUN fichier de sortie** : les fichiers visibles sont ceux du test v9. Environ **12 h de quota GPU perdues**. Il reste environ 9 h cette semaine (environ 21 h utilisées sur 30).
- Débit réel inconnu (logs perdus), mais inférieur à 36 M tokens / 12 h, soit moins d'environ 830 tok/s pour les 2 GPU.
- **Leçons et corrections :**
  1. **Budget de temps interne** : `vllm_regenerate.py --time-budget-h` (9,5 h par défaut) ne démarre plus de shard s'il risque de dépasser, et le run se termine proprement (sortie sauvegardée). Même chose pour l'entraînement (`train.time_budget_h`, 10,5 h par défaut).
  2. **Progression visible en direct** (tee vers la sortie du notebook), au lieu de logs inaccessibles avant la fin.
  3. **Reprise** entre runs : `--resume-from` (régénération) et `train.resume_from` (entraînement), à partir de la sortie d'un notebook précédent montée en entrée.
  4. Viser des runs de **4 à 6 h** plutôt qu'un seul run proche de la limite.

## Régénération FR, partie 1 (2026-11-20, notebook `eagle-fr-regen-fr1` v2, 3 h 20 de génération)

- Suivi en direct par canal ntfy : **opérationnel** (logs Kaggle indisponibles avant la fin d'un run lancé par l'API).
- **8 000 réponses FR** (shards 0 à 7, 5,7 M tokens). Débit **240 à 254 tok/s par GPU** (environ 49 min par shard de 1 000). Arrêt propre par le budget de temps (3,3 h). La v1 (sans suivi) a été remplacée après environ 18 min.
- **Cause probable de la lenteur** : sur T4, vLLM utilise `TRITON_ATTN` (pas de FlashAttention sur sm75). Pistes : décodage spéculatif avec AngelSlim pendant la régénération, réglages mémoire, `max_tokens` 1 024.
- **QC** (`results/data/qc_regen_fr1.json`) :
  - 784 tronquées (9,8 %, gardées) ;
  - **230 réponses en anglais (2,9 %)**, dont 211 sur HC3 : sur les prompts « explique comme si j'avais 5 ans », Qwen3 non-thinking **raisonne à voix haute en anglais** (« Okay, let's see. The user is asking… ») ;
  - **11 boucles** (0,14 %).
- **Biais de sources** : ces 8 000 premières réponses ont **23 % de Logic Inference** (7 % visés), car cette source a rempli son quota tôt dans l'ordre de sélection. **Leçon** : entrelacer les sources dans l'ordre des prompts pour qu'un préfixe soit équilibré.
- **Corrections** (`train/data.py`, `data/quality.py`) :
  - filtres « mauvaise langue » et « boucle » activés par défaut ;
  - plafonds par source (`max_source_share`). FR-5k : Logic 9 %, HC3 44 %, Evol 33 %, Dolly 8 %, GSM 5 %.
  - FR-1k ⊂ FR-5k vérifié ; longueur moyenne d'environ 800 tokens.

## E2 — fine-tuning FR-5k d'AngelSlim 4B (2026-11-20, notebook `eagle-fr-train` v1, 179 min)

Config `e2_ft_fr5k_qwen3_4b.yaml` : 5 000 exemples FR (filtrés et plafonnés), 2 époques, 626 pas, lr 6e-5, TTT 3, decay 0,9, target cuda:0 et drafter cuda:1, AMP fp16. Vitesse environ 1,05 ex/s, mémoire OK. Résultats dans `results/e2_ft_fr5k_qwen3_4b/` (poids du drafter hors git, 417 Mo, dans `results/kaggle/e2_fr5k_v1/`).

**Accuracy de validation** (200 exemples FR jamais vus, 140k positions, TTT forcé par la vraie suite) :

| Pas | pos 1 | pos 2 | pos 3 |
|---|---|---|---|
| 10 (entraînement, environ le départ) | 0,425 | 0,335 | 0,268 |
| 100 | 0,592 | 0,550 | 0,523 |
| 200 | 0,617 | 0,578 | 0,553 |
| 300 | 0,628 | 0,591 | 0,567 |
| 400 | 0,635 | 0,599 | 0,576 |
| 500 | 0,639 | 0,603 | 0,580 |
| **600 / fin** | **0,640** | **0,605** | **0,583** |

- Plateau vers le pas 500. **Pas de sur-apprentissage** : la validation monte encore pendant la 2e époque.
- Projection (produit des accuracies, k = 3) : τ_FR ≈ **2,25**, contre 1,53 pour B1 AngelSlim en E0 (≈ +47 %). **Ce n'est qu'une projection** : l'accuracy en TTT forcé n'est pas l'acceptation réelle. À confirmer par l'évaluation MT-Bench (`configs/experiments/e2_eval_qwen3_4b.yaml`, même protocole qu'E0), qui mesurera aussi la **régression EN** (aucune donnée EN dans cet entraînement).
- Il manquait la validation au pas 0 (ajoutée depuis, `eval_at_start`).

- 2026-11-19 — Incidents : une coupure réseau a été prise pour une erreur Kaggle par `kaggle_wait.sh`. **Correction :** le script ne réagit plus qu'au vrai statut `KernelWorkerStatus.*`. Un téléchargement HF a échoué (CDN xet) : contourné avec `HF_HUB_DISABLE_XET=1`.

---

- **Reprise (prochaine session) :**
  1. Relancer `scripts/check_b1.py` avec `python -u`, en peu de tokens (par ex. `--max-new-tokens 48 --k 2`), pour obtenir un τ EN/FR sur CPU.
  2. Comparer avec la valeur d'AngelSlim (τ ≈ 2,17 pour k = 2 sur MT-Bench). Faire ensuite la même chose sur Kaggle (GPU, fp16) avec plus de prompts.
  3. Écrire `eval/run_eval.py` (MT-Bench EN/FR) et les configs YAML.
  4. Test d'environnement Kaggle (phase 0) : toujours à faire.

## E2 — évaluation MT-Bench du drafter FR-5k (2026-11-21, notebook `eagle-fr-bench` v1, environ 1 h)

Même protocole qu'E0 (Qwen3-4B fp16 + tête LM fp32, non-thinking, 80 prompts × 2 tours, 256 tokens). Résultats dans `results/e2_eval_qwen3_4b/` et `results/summary.csv`.

| τ (IC 95 %) | B1 AngelSlim (E0) | **E2 FR-5k** | Gain |
|---|---|---|---|
| FR, k = 3 | 1,530 | **2,100** [2,036 ; 2,168] | **+37 %** |
| FR, k = 5 | 1,541 | **2,250** [2,164 ; 2,346] | **+46 %** |
| EN, k = 3 | 2,168 | **2,378** [2,308 ; 2,457] | +10 % |
| EN, k = 5 | 2,247 | **2,611** [2,509 ; 2,722] | +16 % |

- **Objectif FR atteint** : τ_FR = 2,25 (k = 5), exactement la projection faite à partir de l'accuracy de validation. Écart FR/EN réduit de −31 % à −14 %.
- **Pas de régression EN, au contraire** (+10 à +16 %), alors qu'aucune donnée EN n'a été utilisée. Explication probable : on entraîne sur les **sorties du target lui-même** (régénérées en non-thinking, même gabarit de chat). Le drafter apprend donc le style de Qwen3-4B non-thinking, qui ne dépend pas de la langue.
- WhiFlash (CC BY-NC, comparaison seulement) reste devant en EN (2,62 / 3,03), mais E2 le dépasse nettement en FR (1,60 / 1,65).
- Vérification lossless non activée dans cette config (comme E0) : la vérification gloutonne ne dépend pas du drafter (déjà validée en phase 2).
- Incident : le lancement automatique après la remise à zéro du quota a échoué (bit exécutable de `kaggle_push.sh` perdu après édition), relancé à la main 3 min plus tard.

**Suite :** E2 sur FR-1k et FR-20k (effet de la taille des données), E3 (mélange FR/EN), E4 (scratch avec V-MIX).

## E2 — FR-1k : effet de la taille des données (2026-11-21, notebook `eagle-fr-train-1k` v1, 39 min d'entraînement + 1 h d'évaluation)

Même config que FR-5k avec `data.n_fr=1000` (126 pas, sous-ensemble de FR-5k). Entraînement et évaluation MT-Bench dans le même notebook (`configs/experiments/e2_eval_fr1k_qwen3_4b.yaml`).

| | B1 AngelSlim | **FR-1k** | FR-5k |
|---|---|---|---|
| Accuracy val. FR (pos 1 / 2 / 3) | 0,443 / 0,323 / 0,233 | 0,588 / 0,546 / 0,520 | 0,640 / 0,605 / 0,583 |
| τ FR, k = 3 | 1,530 | **1,917** [1,852 ; 1,986] | 2,100 |
| τ FR, k = 5 | 1,541 | **2,018** [1,937 ; 2,107] | 2,250 |
| τ EN, k = 3 | 2,168 | **2,399** [2,331 ; 2,475] | 2,378 |
| τ EN, k = 5 | 2,247 | **2,635** [2,539 ; 2,745] | 2,611 |

- **FR** : 1 000 exemples donnent déjà 62 à 66 % du gain de FR-5k. Passer de 1k à 5k ajoute encore +10 % (k = 3) à +12 % (k = 5), IC disjoints : **plus de données FR aide encore** → FR-20k justifié.
- **EN** : identique entre 1k et 5k (IC qui se recouvrent). Le gain EN vient très vite, ce qui confirme que c'est l'adaptation au style du target (non-thinking), pas à la langue.
- Données FR utilisables dans les 8 000 premières réponses : environ 6 400 seulement après filtres et plafonds par source. D'où le lancement de la régénération des 18 000 prompts FR restants (notebook `eagle-fr-regen-fr2`, sortie `qwen3_4b_fr_all`, qui recopie aussi les 8 000 premières).

## Régénération FR complète + EN (2026-11-21, notebooks `eagle-fr-regen-fr2` et `eagle-fr-regen-en`, en parallèle)

- **FR** : les 25 807 prompts sont faits (shards 8 à 25 générés, 0 à 7 recopiés depuis `regen-fr1`), environ 7 h, 210 à 320 tok/s par GPU. Sortie `qwen3_4b_fr_all`. QC (`results/data/qc_regen_fr_all.json`) : 0 vide, 52 boucles (0,2 %), 626 en anglais (2,4 %), 2 895 tronquées (11 %, gardées), 704 tokens en moyenne. **24 000 exemples utilisables** après filtres et plafonds par source.
- **EN** : 10 000 prompts UltraChat (sur 22 000 sélectionnés), environ 5 h 20. Sortie `qwen3_4b_en`. QC (`results/data/qc_regen_en.json`) : 0 vide, 13 boucles, 16 en français, 13 % tronquées, 832 tokens en moyenne.
- Les prompts reconstruits sur Kaggle sont IDENTIQUES (SHA-256) dans les deux notebooks.
- Quota après ces runs : 15,4 h utilisées sur 30.

## E2 FR-20k — lancé (2026-11-21, notebook `eagle-fr-train-20k`)

- `configs/experiments/e2_ft_fr20k_qwen3_4b.yaml` : 20 000 exemples FR, **1 époque** (budget T4 : 2 époques ≈ 10,5 h), le reste identique à FR-5k. Évaluation MT-Bench dans le même notebook.
- **Attention** : le jeu de validation est tiré des 25 807 réponses ; il est donc différent de celui de FR-1k/FR-5k (0 exemple commun). Les accuracies de validation ne sont pas comparables entre runs : **comparer sur MT-Bench**. 4 015 des 5 000 exemples de FR-5k sont dans FR-20k.

## E2 FR-20k — résultats (2026-11-22, notebook `eagle-fr-train-20k` v1, 314 min d'entraînement + 1 h d'évaluation)

1 250 pas (20 000 exemples, 1 époque), terminé. Validation FR (jeu complet, pas comparable aux runs précédents) : 0,446 / 0,338 / 0,252 au départ, puis **0,655 / 0,623 / 0,599** à la fin.

| τ MT-Bench | B1 AngelSlim | FR-1k | FR-5k | **FR-20k** |
|---|---|---|---|---|
| FR, k = 3 | 1,530 | 1,917 | 2,100 | **2,171** [2,110 ; 2,236] |
| FR, k = 5 | 1,541 | 2,018 | 2,250 | **2,344** [2,260 ; 2,436] |
| EN, k = 3 | 2,168 | 2,399 | 2,378 | 2,375 |
| EN, k = 5 | 2,247 | 2,635 | 2,611 | 2,609 |

**Différences appariées** (bootstrap sur les mêmes 80 prompts, 4 000 tirages, IC 95 %) :

| | FR k = 3 | FR k = 5 | EN k = 3 | EN k = 5 |
|---|---|---|---|---|
| FR-5k − FR-1k | +0,183 [0,169 ; 0,196] | +0,232 [0,216 ; 0,251] | −0,020 [−0,033 ; −0,008] | −0,025 [−0,043 ; −0,006] |
| FR-20k − FR-5k | **+0,071** [0,061 ; 0,082] | **+0,094** [0,080 ; 0,108] | −0,004 (n.s.) | −0,002 (n.s.) |
| FR-20k − B1 | **+0,641** (+42 %) | **+0,802** (+52 %) | +0,206 (+10 %) | +0,362 (+16 %) |

- **Plus de données FR aide encore, mais avec des rendements décroissants** : +0,18 à +0,23 de 1k à 5k, puis +0,07 à +0,09 de 5k à 20k (avec 1 époque au lieu de 2, donc 2x plus d'exemples vus seulement). Gains significatifs (IC appariés loin de 0).
- **EN stable** dès 1k (l'écart 1k → 5k est minuscule, −1 %).
- **Écart FR/EN** (k = 5) : −31 % pour B1, −10 % pour FR-20k.
- **Meilleur drafter à ce jour : FR-20k.**

## E3 (15k FR + 5k EN) — incident : coupé par le budget, évaluation non faite (2026-11-22, notebook `eagle-fr-train-e3` v1)

- Plus lent que prévu : 0,85 à 1 ex/s (contre 1,15 pour FR-20k), car les réponses EN sont plus longues (832 tokens contre 704). Le budget de 5,3 h a arrêté proprement l'entraînement au **pas 972 / 1 250** (checkpoint sauvegardé, 2,5 Go).
- **Bug** : en cas d'arrêt par le budget, le drafter n'était pas exporté (seulement le checkpoint), donc l'évaluation MT-Bench du même notebook a échoué (`HFValidationError`, dossier `drafter` absent). **Corrigé** : export systématique (`train.export_partial`, vrai par défaut) ; `finished` dans le résumé dit si le run est allé au bout. Test mis à jour, 40 tests OK.
- Validation au pas 972 : FR 0,646 / 0,612 / 0,588 (FR-20k fini : 0,655 / 0,623 / 0,599, même jeu) ; EN 0,728 / 0,684 / 0,660.
- **À faire** (quota renouvelé le 28/11) : reprendre au pas 972 (`train.resume_from`, sortie d'`eagle-fr-train-e3` en entrée), environ 1 h 15, puis l'évaluation.
- **Leçon** : estimer le budget avec la longueur moyenne réelle des exemples, pas avec la vitesse d'un autre run.

## E4 — préparation (2026-11-22, sans GPU)

- **Choix** : plutôt qu'un drafter « from scratch » (couche aléatoire : avec 20k exemples sur T4, il serait probablement moins bon pour des raisons qui n'ont rien à voir avec le vocab), E4 garde la couche et `fc` d'AngelSlim et **remplace seulement le draft vocab** par V-MIX (`drafter.vocab: rebuild`). Seule différence avec E2 FR-20k : le vocab. Le mode `scratch` reste disponible.
- **lm_head** : lignes d'AngelSlim conservées pour les 26 996 tokens communs ; pour les ~5 000 nouveaux, lignes du lm_head du target remises à l'échelle.
- **Vocab** compté sur toutes les réponses régénérées FR + EN (`drafter.vocab_sources`, validation exclue), pour ne pas perdre l'anglais même quand on entraîne en FR seul.
- **Couverture mesurée sur nos réponses Qwen3-4B** (validation FR tenue à part) :

| Vocab (32k) | FR | EN |
|---|---|---|
| AngelSlim | **81,9 %** | 98,5 % |
| V-MIX w_fr = 0,5 (retenu) | **99,1 %** | 98,0 % |
| V-MIX w_fr = 0,7 | 99,3 % | 97,8 % |

  Avec le vocab d'AngelSlim, 18 % des tokens FR ne peuvent **jamais** être proposés par le drafter : c'est un plafond dur sur l'acceptation (accuracy pos. 1 de FR-20k : 65,5 %). Gros potentiel pour E4.
- Code : `build_vocab_ids` + mode `rebuild` dans `train_online.py` ; reprise depuis la sortie d'un notebook précédent cherchée dans `/kaggle/input` (`checkpoint.py`). Nouveau test (`test_rebuild_vocab_from_public_drafter`), **41 tests OK**.
- Configs : `configs/experiments/e4_vocab_fr20k_qwen3_4b.yaml`, `configs/experiments/e4_eval_qwen3_4b.yaml`.

**Plan au renouvellement du quota (samedi 28/11, 01:00), en parallèle :**

```bash
# E3 : reprise au pas 972 (nouveau notebook : ne pas écraser la sortie d'eagle-fr-train-e3, qui contient le checkpoint)
TRAIN='!python -u -m hyperglot.train.train_online --config configs/experiments/e3_mix_fr15k_en5k_qwen3_4b.yaml --set train.resume_from=[train/e3_mix_fr15k_en5k_qwen3_4b/ckpt] train.time_budget_h=3.0'
KERNEL=eagle-fr-train-e3b EXTRA_KERNELS="hassantouayouch/eagle-fr-regen-fr2 hassantouayouch/eagle-fr-regen-en hassantouayouch/eagle-fr-train-e3" \
  scripts/kaggle_push.sh --no-tests --both "$TRAIN" --gpu0 "configs/experiments/e3_eval_qwen3_4b.yaml --datasets mt_bench_en" --gpu1 "configs/experiments/e3_eval_qwen3_4b.yaml --datasets mt_bench_fr"

# E4 : vocab V-MIX (environ 6 h 30 avec l'évaluation)
TRAIN='!python -u -m hyperglot.train.train_online --config configs/experiments/e4_vocab_fr20k_qwen3_4b.yaml --set train.time_budget_h=6.5'
KERNEL=eagle-fr-train-e4 EXTRA_KERNELS="hassantouayouch/eagle-fr-regen-fr2 hassantouayouch/eagle-fr-regen-en" \
  scripts/kaggle_push.sh --no-tests --both "$TRAIN" --gpu0 "configs/experiments/e4_eval_qwen3_4b.yaml --datasets mt_bench_en" --gpu1 "configs/experiments/e4_eval_qwen3_4b.yaml --datasets mt_bench_fr"
```
- **Test sur Kaggle** (notebook `eagle-fr-smoke`, environ 20 min) :
  - **reprise E3 OK** : checkpoint trouvé dans `/kaggle/input/notebooks/hassantouayouch/eagle-fr-train-e3/...`, reprise au pas 973 ;
  - **E4 OK** : drafter AngelSlim + vocab V-MIX construit, entraînement lancé. Accuracy de départ 0,449 / 0,345 / 0,261, identique à AngelSlim avec son vocab (0,446 / 0,338 / 0,252) : rien n'est cassé. La perte de départ est plus haute (4,57 contre 2,54), ce qui est normal : la distribution du target est maintenant comparée sur les ~5 000 nouveaux tokens FR, que le drafter ne sait pas encore prédire.

- **E3, reprise de l'entraînement lancée tout de suite** (2026-11-22, notebook `eagle-fr-train-e3b`, budget 1,9 h) avec le quota restant (2,9 h). L'évaluation (environ 1 h) est repoussée à samedi pour garder une marge : un run qui épuise le quota est coupé et sa sortie perdue. Samedi : `KERNEL=eagle-fr-eval-e3 EXTRA_KERNELS="hassantouayouch/eagle-fr-train-e3b" scripts/kaggle_push.sh --no-tests --gpu0 "configs/experiments/e3_eval_input_qwen3_4b.yaml --datasets mt_bench_en" --gpu1 "configs/experiments/e3_eval_input_qwen3_4b.yaml --datasets mt_bench_fr"`.
- **E3 terminé** (notebook `eagle-fr-train-e3b`, 91 min, pas 972 → 1 250, `finished: true`, drafter exporté). Validation finale : FR **0,648 / 0,615 / 0,591**, EN 0,729 / 0,686 / 0,662. À comparer à FR-20k sur la même validation FR : 0,655 / 0,623 / 0,599. E3 est donc légèrement en dessous en FR (environ −0,7 point), ce qui est attendu avec 15k FR au lieu de 20k. La question est de savoir si l'EN y gagne : réponse sur MT-Bench samedi. Quota restant : 1,4 h.

## E3 — résultats MT-Bench (2026-11-22, notebook `eagle-fr-eval-e3`, k = 5 seulement, environ 40 min)

| τ, k = 5 | B1 AngelSlim | WhiFlash (NC) | FR-20k | **E3 15k FR + 5k EN** |
|---|---|---|---|---|
| FR | 1,541 | 1,651 | **2,344** | 2,307 [2,224 ; 2,401] |
| EN | 2,247 | 3,028 | 2,609 | **2,887** [2,784 ; 3,003] |

Différences appariées (mêmes 80 prompts, bootstrap 4 000) :
- E3 − FR-20k : **FR −0,037** [−0,047 ; −0,027] (−1,6 %), **EN +0,278** [0,254 ; 0,303] (+10,7 %).
- E3 − B1 : FR +0,766 (+50 %), EN +0,640 (+28 %).
- E3 − WhiFlash : FR +0,656, EN −0,141 (WhiFlash, non commercial, reste devant en EN).

**Conclusion E3** : remplacer 5 000 exemples FR par 5 000 EN **coûte très peu en FR (−1,6 %) et rapporte beaucoup en EN (+10,7 %)**. Écart FR/EN (k = 5) : −20 % pour E3, contre −10 % pour FR-20k et −31 % pour B1. Pour un drafter « bilingue » (cas réel d'une entreprise française, avec du contenu en anglais), **le mélange est le meilleur compromis**. Pour E4 (vocab) on garde FR-20k comme référence (comparaison propre), puis on combinera vocab V-MIX + mélange pour le drafter final.

## Plan validé pour le samedi 28/11 (2026-11-23)

Validé par le porteur du projet. Environ 17 h de quota sur 30 h.

1. **En parallèle, dès le renouvellement du quota** (2 sessions GPU) :
   - **E4** : vocab V-MIX, 20 000 FR (seule différence avec FR-20k : le vocab). Budget d'entraînement 6,5 h, puis MT-Bench k = 3 et 5.
   - **E4b, candidat final** : vocab V-MIX + mélange 15 000 FR / 5 000 EN (`e4b_vocab_mix_qwen3_4b.yaml`, seule différence avec E3 : le vocab). Budget 7,0 h (environ 0,9 ex/s, soit environ 6,2 h), puis MT-Bench k = 3 et 5.
2. **Phase 5, vitesse réelle avec vLLM** (`scripts/vllm_speed.py`, environ 1 h). Lancée après 1. Mesure les tokens/s en batch 1 et 8 de Qwen3-4B seul et avec AngelSlim, FR-20k, E3, E4 et E4b (k = 3, 40 questions MT-Bench FR + 40 EN), et vérifie que les textes sont identiques à ceux de la cible seule.

```bash
chmod +x scripts/*.sh
# 1a. E4
TRAIN='!python -u -m hyperglot.train.train_online --config configs/experiments/e4_vocab_fr20k_qwen3_4b.yaml --set train.time_budget_h=6.5'
KERNEL=eagle-fr-train-e4 EXTRA_KERNELS="hassantouayouch/eagle-fr-regen-fr2 hassantouayouch/eagle-fr-regen-en" \
  scripts/kaggle_push.sh --no-tests --both "$TRAIN" --gpu0 "configs/experiments/e4_eval_qwen3_4b.yaml --datasets mt_bench_en" --gpu1 "configs/experiments/e4_eval_qwen3_4b.yaml --datasets mt_bench_fr"
# 1b. E4b
TRAIN='!python -u -m hyperglot.train.train_online --config configs/experiments/e4b_vocab_mix_qwen3_4b.yaml --set train.time_budget_h=7.0'
KERNEL=eagle-fr-train-e4b EXTRA_KERNELS="hassantouayouch/eagle-fr-regen-fr2 hassantouayouch/eagle-fr-regen-en" \
  scripts/kaggle_push.sh --no-tests --both "$TRAIN" --gpu0 "configs/experiments/e4b_eval_qwen3_4b.yaml --datasets mt_bench_en" --gpu1 "configs/experiments/e4b_eval_qwen3_4b.yaml --datasets mt_bench_fr"
# 2. Vitesse (après 1a et 1b)
S='!/tmp/vllm_env/bin/python scripts/vllm_speed.py --k 3 --n-per-lang 40'
KERNEL=eagle-fr-speed EXTRA_KERNELS="hassantouayouch/eagle-fr-train-20k hassantouayouch/eagle-fr-train-e3b hassantouayouch/eagle-fr-train-e4 hassantouayouch/eagle-fr-train-e4b" \
  scripts/kaggle_push.sh --no-tests --both '!bash scripts/kaggle_vllm_setup.sh' \
  --gpu0 "$S --name base" "$S --name angelslim --drafter AngelSlim/Qwen3-4B_eagle3" "$S --name e3 --drafter train/e3_mix_fr15k_en5k_qwen3_4b/drafter" \
  --gpu1 "$S --name fr20k --drafter train/e2_ft_fr20k_qwen3_4b/drafter" "$S --name e4 --drafter train/e4_vocab_fr20k_qwen3_4b/drafter" "$S --name e4b --drafter train/e4b_vocab_mix_qwen3_4b/drafter"
```
- Le **notebook Colab** préparé le 2026-11-23 pour la phase 5 a été retiré : Colab ne permet pas de lancer des notebooks de façon autonome. Tout reste sur Kaggle.

## E4 et E4b — vocab V-MIX (2026-11-28, notebooks `eagle-fr-train-e4` et `eagle-fr-train-e4b`, en parallèle)

- **E4** (vocab V-MIX, 20 000 FR) : 1 250 pas en 342 min, `finished: true`. Validation FR finale **0,747 / 0,703 / 0,673**, contre 0,655 / 0,623 / 0,599 pour FR-20k (même validation).
- **E4b** (vocab V-MIX, 15 000 FR + 5 000 EN) : 1 250 pas en 416 min, `finished: true`. Validation FR **0,736 / 0,692 / 0,660**, EN **0,725 / 0,682 / 0,657**, contre FR 0,648 / 0,615 / 0,591 et EN 0,729 / 0,686 / 0,662 pour E3.
- Quota utilisé : 14,2 h pour les deux, évaluation comprise.

**MT-Bench (80 prompts × 2 tours, 256 tokens, τ) :**

| τ | B1 AngelSlim | WhiFlash (NC) | FR-20k | E3 | **E4** | **E4b** |
|---|---|---|---|---|---|---|
| FR k = 3 | 1,530 | 1,598 | 2,171 | — | **2,468** [2,392 ; 2,546] | 2,422 [2,345 ; 2,501] |
| EN k = 3 | 2,168 | **2,625** | 2,374 | — | 2,343 [2,271 ; 2,423] | 2,521 [2,452 ; 2,597] |
| FR k = 5 | 1,541 | 1,651 | 2,344 | 2,307 | **2,741** [2,629 ; 2,855] | 2,678 [2,567 ; 2,798] |
| EN k = 5 | 2,247 | **3,028** | 2,609 | 2,887 | 2,571 [2,469 ; 2,687] | 2,845 [2,742 ; 2,961] |

**Différences appariées (k = 5, bootstrap 4 000) :**
- **Effet du vocab, recette identique :**
  - E4 − FR-20k : FR **+0,397** [0,351 ; 0,443] (**+16,9 %**), EN −0,038 [−0,055 ; −0,022] (−1,5 %).
  - E4b − E3 : FR **+0,371** [0,327 ; 0,416] (**+16,1 %**), EN −0,042 [−0,059 ; −0,026] (−1,5 %).
  - À k = 3 : +13,7 % en FR (E4 − FR-20k).
- **Mélange, à vocab V-MIX égal :** E4b − E4 : FR −0,063 (−2,3 %), EN **+0,274** (+10,7 %). C'est le même compromis que E3 face à FR-20k.
- **E4b face aux drafters publics :**
  - face à B1 : FR **+73,8 %**, EN **+26,6 %** ;
  - face à WhiFlash : FR +62,2 %, EN −6,1 %.
  - Toutes les différences sont significatives.

**Conclusions :**
1. **Q4 (vocab) : oui, nettement.** Remplacer le draft vocab anglais par V-MIX (couverture FR 82 % → 99 %) apporte environ +16 % de τ en FR, pour environ −1,5 % en EN. C'est le plus gros gain du projet après le fine-tuning lui-même.
2. Les deux effets (vocab et mélange) **s'additionnent presque sans interférer**.
3. **Drafter retenu pour la publication : E4b** (`e4b_vocab_mix_qwen3_4b`). Il est seulement 2,3 % sous E4 en FR, mais 10,7 % au-dessus en EN. Écart FR/EN de −6 %, contre −31 % pour B1.
4. Reste à confirmer en **vitesse réelle** (vLLM) : notebook `eagle-fr-speed` lancé le 2026-11-28.

## Phase 5 — vitesse réelle avec vLLM (2026-11-28, notebook `eagle-fr-speed`, 0,9 h de quota)

Réglages :
- vLLM 0.34.0, Tesla T4, fp16, CUDA graphs ;
- Qwen3-4B non-thinking, greedy, k = 3 ;
- MT-Bench 1er tour, 40 questions EN + 40 FR, 256 tokens max (`scripts/vllm_speed.py`).

Cible seule sur GPU 0 ; les drafters se répartissent entre GPU 0 et GPU 1 (deux T4 identiques). Gain = tokens/s avec drafter ÷ tokens/s de la cible seule.

| tokens/s (gain) | FR batch 1 | EN batch 1 | FR batch 8 | EN batch 8 |
|---|---|---|---|---|
| Cible seule | 19,3 | 18,9 | 154,6 | 141,4 |
| B1 AngelSlim | 30,9 (×1,60) | 44,0 (×2,32) | 141,8 (**×0,92**) | 192,1 (×1,36) |
| FR-20k | 44,1 (×2,29) | 48,8 (×2,57) | 201,7 (×1,31) | 211,7 (×1,50) |
| E3 | 43,8 (×2,27) | **53,0 (×2,80)** | 200,2 (×1,30) | **232,2 (×1,64)** |
| E4 | **50,6 (×2,62)** | 48,2 (×2,55) | **229,1 (×1,48)** | 211,8 (×1,50) |
| **E4b (retenu)** | 49,5 (**×2,57**) | 52,1 (**×2,75**) | 224,6 (×1,45) | 228,7 (×1,62) |

τ mesuré par vLLM (k = 3, 1er tour) : FR 1,43 (B1) → 2,32 (E4b), EN 2,05 → 2,45. Le classement est cohérent avec notre évaluateur.

**Conclusions :**
- **E4b génère le français 1,60 fois plus vite qu'avec AngelSlim** (49,5 contre 30,9 tok/s en batch 1), et **2,57 fois plus vite que la cible seule**. En anglais : ×2,75 contre ×2,32 pour AngelSlim.
- **En batch 8, AngelSlim ralentit le français** (×0,92, plus lent que sans drafter). E4b reste à ×1,45. Le gain baisse quand le serveur est chargé, comme attendu (à préciser en phase 7 : batch 32 et 64).
- **Sorties « identiques » à la cible seule : 30/40 en FR et 32/40 en EN pour E4b, 29/40 et 33/40 pour AngelSlim.** Les écarts tombent sur les **mêmes questions et aux mêmes positions** quel que soit le drafter. Ils ne viennent donc pas du drafter, mais de l'arrondi fp16 de vLLM sur T4 : la vérification de plusieurs tokens à la fois change l'ordre des calculs, ce qui inverse des quasi-égalités de l'argmax. À documenter dans la fiche : sans perte au sens de l'algorithme, aux arrondis fp16 près.
- **Critère de la phase 5 validé** : le drafter se charge dans vLLM (`method: eagle3`) sans conversion.

## Veille : qu'est-ce qui est nouveau ? (2026-11-28, avant la publication et un éventuel article)

**Travaux proches :**
- **FR-Spec** (ACL 2025, arXiv 2502.14856) et **VocabTrim** (ICML 2025, arXiv 2506.22694) : vocab de drafter réduit aux tokens fréquents pour **gagner en vitesse** (LM head plus petite). Ces travaux ne traitent pas de l'adaptation à une langue.
- **Ben Shoham** (arXiv 2603.05210) : compromis couverture / latence pour le vocab du drafter, orienté domaine.
- **SpecVocab** (Findings ACL 2026, arXiv 2602.13836) : sous-vocab choisi dynamiquement à chaque pas. Il note qu'un vocab fixe réduit fait rejeter les tokens hors liste.
- ***Speculative Decoding Across Languages / and the Curse of Multilinguality*** (arXiv 2605.30580) : traduction vers 11 langues, distillation et n-gram. Pas de travail sur le vocab.
- ***The Disparate Impacts of Speculative Decoding*** (arXiv 2510.02128) : acceptation plus faible en japonais.
- **vLLM, issue #50158, commentaire du 1er août 2026** : le vocab 32k d'un drafter EAGLE-3 public (Gemma-4-31B) couvre 95,7 % de l'anglais, mais seulement 40,6 % des prompts et **19,4 % des sorties en russe**. L'auteur attribue la faible acceptation à la couverture du vocab. C'est **le même diagnostic que le nôtre, constaté de façon informelle**, sans correctif.
- **Kolibri-1 EAGLE3 drafter** (HF, josch15366) : drafter anglais/allemand, vocab 32k fixe (94,7 % des tokens générés). L'allemand reste le moins bon (accord au 1er pas 0,52). Pas de reconstruction du vocab par langue.

**Ce qui reste nouveau, à notre connaissance :**
1. La **mesure systématique** du plafond de couverture du vocab d'un drafter EAGLE-3 public dans une autre langue (FR 81,9 % contre EN 98,5 %), reliée à l'acceptation.
2. La **greffe de vocab** sur un drafter déjà entraîné : on garde la couche et fc, on reconstruit d2t/t2d en V-MIX à partir des sorties du modèle cible, et on recopie les lignes communes de la LM head. Coût : 7 h sur T4.
3. L'**ablation à recette égale** : vocab +16 % en FR, −1,5 % en EN. Le vocab et le mélange FR/EN s'additionnent.
4. La **vitesse réelle avec vLLM sous charge** : un drafter anglais **ralentit** le français en batch 8 (×0,92), alors que le drafter adapté garde ×1,45.
5. Les **ressources ouvertes** pour le français.

À citer obligatoirement : FR-Spec, VocabTrim, SpecVocab, arXiv 2605.30580, et l'issue vLLM #50158 (observation antérieure du même problème en russe).

## E5 — tâches françaises hors dialogue (2026-11-28/29, notebook `eagle-fr-e5`)

Le notebook est resté environ 4 h en file d'attente Kaggle (samedi après-midi), puis a tourné environ 6 h, soit environ 6 h de quota. Le résumé est beaucoup plus lent que prévu (articles longs : 30 à 60 min par mesure).

Jeux d'évaluation :
- **traduction EN → FR** : WMT14 newstest, 200 extraits de 3 phrases ;
- **résumé FR** : OrangeSum, 200 articles tronqués à 600 mots.

Réglages : 1 tour, 256 tokens. Aucune de ces deux tâches n'est vue à l'entraînement.

| τ | B1 AngelSlim | WhiFlash (NC) | E4 | **E4b** |
|---|---|---|---|---|
| Traduction k = 3 | 1,209 | 1,298 | **1,899** | 1,841 |
| Traduction k = 5 | 1,211 | 1,309 | **1,962** | 1,896 |
| Résumé k = 3 | 1,415 | 1,514 | **2,248** | 2,193 |
| Résumé k = 5 | 1,419 | 1,550 | **2,433** | 2,366 |

Différences appariées (bootstrap 4 000), k = 5 :

| Comparaison | Traduction | Résumé |
|---|---|---|
| E4b − B1 | **+0,685** [0,666 ; 0,705] (**+56,6 %**) | **+0,947** [0,917 ; 0,978] (**+66,8 %**) |
| E4b − WhiFlash | +0,587 (+44,9 %) | +0,816 (+52,7 %) |
| E4b − E4 | −0,066 (−3,4 %) | −0,067 (−2,7 %) |

**Conclusions (Q6) :**
- **Le gain se généralise** à des tâches françaises non vues à l'entraînement : +57 % en traduction et +67 % en résumé face à AngelSlim. Toutes les différences sont significatives.
- Les drafters anglais n'apportent presque rien en traduction (τ ≈ 1,2), ce qui est cohérent avec arXiv 2605.30580.
- E4b reste environ 3 % sous E4 en français, comme sur MT-Bench. C'est le prix du mélange FR/EN. **E4b reste le drafter retenu**, pour son anglais.

## Ablation du vocab : part de FR 0,7 au lieu de 0,5 (2026-11-29, notebook `eagle-fr-abl-vocab07`)

Recette identique à E4 ; seul `vocab_mix_fr` change (0,7).
- Le budget de 6 h a arrêté l'entraînement au **pas 1 234 sur 1 250** (99 %), un peu plus lent qu'E4. Le drafter a été exporté quand même (`export_partial`). L'écart est négligeable : le taux d'apprentissage est presque nul en fin d'entraînement.
- Quota utilisé : environ 6,3 h.

| | Vocab FR 0,5 (E4) | Vocab FR 0,7 | Différence appariée |
|---|---|---|---|
| Validation FR (acc. 1/2/3) | 0,747 / 0,703 / 0,673 | 0,747 / 0,703 / 0,673 | — |
| MT-Bench FR, τ k = 5 | 2,741 | 2,739 | −0,002 [−0,010 ; +0,006] |
| MT-Bench EN, τ k = 5 | 2,571 | 2,563 | −0,007 [−0,015 ; −0,000] |

**Conclusion** : au-delà de 0,5, donner plus de place au français dans le vocab n'apporte rien. La couverture FR passe seulement de 99,1 % à 99,3 %, et l'anglais perd très légèrement. **Le gain vient de la couverture, pas du réglage fin du mélange : 0,5 est confirmé.** Pour l'article, le point 0,3 (moins de FR) montrera où la couverture commence à manquer. Il est prévu après le renouvellement du quota.

## Publication v0.1 sur Hugging Face, en privé (2026-12-01)

- Dépôt **privé** `Hassan-touayouch/hyperglot-qwen3-4b` : `config.json`, `model.safetensors` (drafter E4b) et `README.md` (fiche, `hf/e4b/README.md`).
- L'envoi depuis le PC était bloqué (environ 3 Ko/s en upload, même problème que pour Kaggle en novembre). Les poids ont donc été envoyés depuis Kaggle, à partir des sorties de `eagle-fr-train-e4b`, sans GPU.
- **Vérifié :** le SHA-256 des poids sur Hugging Face (`8ffbe63f…b3ba8`) est identique à celui du drafter testé avec vLLM.
- Le notebook d'envoi a été supprimé. Le token utilisé doit être révoqué.

## 2e langue : prompts allemands (2026-12-05, sans GPU)

**Évaluation :** MT-Bench DE = `VAGOsolutions/MT-Bench-TrueGerman` (traduction relue à la main), avec les correctifs publiés par `Aleph-Alpha/MTBench-German` (script `ed`). On obtient 80 questions × 2 tours, avec les mêmes `question_id` qu'en anglais. Les révisions sont figées. Licence non indiquée : le jeu sert seulement à l'évaluation et n'est pas redistribué (même situation que MT-Bench FR).

**Prompts natifs à licence commerciale** (`configs/data/prompts_de_v1.yaml`, révisions figées) :

| Source | Licence | Prompts gardés |
|---|---|---|
| Dolly 15k DE (Argilla), consigne + contexte | CC BY-SA 3.0 | 6 000 (plafond, sur 15 015) |
| OASST2, messages racines DE | Apache 2.0 | 537 |
| Aya Dataset, DE | Apache 2.0 | 196 |
| UltraChat DE (bjoernp) | MIT | 911 |
| **Total** | | **7 644** |

- **Exclus :** ShareGPT allemand (statut flou), dérivés d'Alpaca (non commercial), jeux sans licence indiquée (mayflowergmbh, Evol-Instruct allemands, OpenSchnabeltier).
- **Trop peu de prompts natifs, et trop de Dolly :** on complète avec environ 11 000 prompts UltraChat (MIT) **traduits en allemand par Qwen3-4B** (`scripts/translate_prompts.py`). Ils sont distincts de ceux du pool anglais. Seuls les prompts sont traduits ; les réponses seront régénérées par le target, comme pour le français.
- Filtres de traduction : traduction non tronquée, longueur cohérente avec la source, texte bien en allemand, préambule retiré.
- **Prochaine étape (GPU) :** traduction (environ 30 min) puis régénération des réponses DE (environ 4 à 5 h) sur Kaggle.

## 2e langue : traduction et régénération DE (2026-12-05/06, `eagle-fr-regen-de`)

- **Traduction EN → DE** (Qwen3-4B, greedy, 2 GPU, environ 1 h) : 11 000 prompts UltraChat, **10 126 gardés** (92 %). Rejets : 60 tronqués, 487 de longueur incohérente, 327 pas en allemand.
- **Pool DE :** 7 644 prompts natifs + 10 126 traduits = 17 770 prompts.
- **Régénération** (Qwen3-4B, non-thinking, max 1 536 tokens, 2 GPU) : 14 shards sur 18 faits avant la fin du budget (7,8 h et 8,4 h), soit **14 000 réponses DE**. Débit de 185 à 240 tok/s par GPU. Sortie `regen/qwen3_4b_de`, archivée localement dans `results/kaggle/regen_de_v1`.
- **QC** (`results/data/qc_qwen3_4b_de.json`, plus un contrôle de langue par mots-outils allemands, car `guess_lang` ne connaît que FR/EN) :
  - 0 vide, 48 boucles (0,3 %) ;
  - **97,8 % des réponses en allemand** (environ 80 en anglais, 10 en français, 150 indéterminées, surtout des réponses très courtes) ;
  - **2 652 tronquées (19 %, gardées**, même décision que pour FR/EN). Le taux est de 32 % sur les prompts UltraChat traduits (demandes longues), contre 5 % sur Dolly ;
  - longueur moyenne de 855 tokens (FR : 704, EN : 832).
- Par source : Dolly 6 000, UltraChat traduit 6 356, UltraChat DE 911, OASST2 537, Aya 196.
- **Environ 13 700 exemples DE utilisables** après filtres (boucles, mauvaise langue). Les 3 770 prompts restants ne sont pas générés : c'est assez pour un drafter DE-mix (analogue de E3 : DE + 5 000 EN), et cela économise environ 2 h de GPU.

## Ablation du vocab : part de FR 0,3 (2026-12-06, notebook `eagle-fr-abl-vocab03`)

Recette identique à E4 ; seul `vocab_mix_fr` change (0,3). Le notebook est resté environ 14 h en file d'attente, puis l'entraînement s'est terminé (1 250 pas sur 1 250, 305 min).

| | FR 0,3 | FR 0,5 (E4) | FR 0,7 |
|---|---|---|---|
| Validation FR (acc. 1/2/3) | 0,746 / 0,703 / 0,673 | 0,747 / 0,703 / 0,673 | 0,747 / 0,703 / 0,673 |
| MT-Bench FR, τ k = 5 | 2,744 (+0,003 [−0,001 ; +0,008]) | 2,741 | 2,739 (−0,002) |
| MT-Bench EN, τ k = 5 | 2,579 (**+0,008 [+0,002 ; +0,016]**) | 2,571 | 2,563 (−0,007) |

**Conclusion :** τ en français est plat entre 0,3 et 0,7. L'anglais gagne un peu quand sa part du vocab augmente. Ce qui compte, c'est d'avoir le français dans le vocab, pas le dosage exact. Le rapport (§3.4) est mis à jour : on ne dit plus que « 0,5 est confirmé », mais que la part n'est pas critique. On garde 0,5 pour les drafters publiés, car l'écart est négligeable (+0,3 %).

## DE1 : drafter allemand (2026-12-06/07, notebook `eagle-fr-train-de1`)

- Le notebook est resté environ 11 h en file d'attente (dimanche). Pendant ce temps, le token Kaggle actif sur le PC a été remplacé par celui d'un autre compte (19 h 00, hors de ce projet), puis remis par l'utilisateur à 21 h 25. Le notebook n'a pas été touché.
- Recette E4b avec DE à la place de FR : 13 500 DE + 5 000 EN, vocab V-MIX DE/EN (`drafter.vocab_lang: de`, part 0,5), 1 époque.
- Le budget de 6,8 h a arrêté l'entraînement au **pas 1 142 sur 1 157** (98,7 %, 416 min). Le drafter a été exporté (`export_partial`).
- Validation finale (acc. 1/2/3) : DE 0,704 / 0,661 / 0,631 (contre 0,390 / 0,289 / 0,220 avant entraînement), EN 0,724 / 0,681 / 0,656.

| τ k = 5 | AngelSlim | E4b (FR) | DE1 | DE1 − AngelSlim | DE1 − E4b |
|---|---|---|---|---|---|
| MT-Bench DE | 1,496 | 1,647 | **2,578** | **+1,083 [+1,034 ; +1,132]** (+72,4 %) | +0,931 [+0,892 ; +0,970] |
| MT-Bench EN | 2,247 | 2,845 | 2,826 | +0,580 [+0,529 ; +0,634] | −0,018 [−0,042 ; +0,004] |

**Conclusion :** la méthode se transfère à l'allemand sans aucun réglage, avec le même gain qu'en français (+72 % contre +74 %). Le drafter FR n'aide presque pas en allemand (+10 %). Rapport : nouvelle section §3.9.

## Vitesse vLLM en allemand (2026-12-07, notebook `eagle-fr-speed-de`)

- `scripts/vllm_speed.py` reçoit une option `--langs` (en, fr, de). MT-Bench DE est lu par le chargeur commun, avec les correctifs.
- Réglages du §3.7 : vLLM, 1 × T4, fp16, k = 3, 40 questions (1er tour), 256 tokens. Environ 1 h de GPU.

| tok/s (gain) | DE batch 1 | DE batch 8 | τ vLLM |
|---|---|---|---|
| Cible seule | 15,7 | 140,9 | — |
| AngelSlim | 28,1 (×1,79) | 126,1 (×0,89) | 1,41 |
| E4b (FR) | 33,4 (×2,13) | 150,1 (×1,07) | 1,53 |
| **DE1** | **49,1 (×3,12)** | **224,6 (×1,59)** | 2,24 |

- DE1 en anglais : 52,7 tok/s (batch 1) et 234,2 (batch 8), τ 2,43. C'est le niveau d'E4b dans le run du §3.7, mais mesuré dans une autre session.
- Même constat qu'en français : en batch 8, AngelSlim ralentit l'allemand (×0,89), alors que DE1 reste rentable.
- Les messages `sitecustomize ... wrapt` dans les logs sont sans effet (environnement Kaggle).

## Q0 Ministral-3-8B : faisabilité sur 2 × T4 (2026-12-07, notebook `eagle-fr-ministral-q0`, v1 à v3)

Cible : `mistralai/Ministral-3-8B-Instruct-2512-BF16`, chargée en fp16 (le T4 n'a pas de bf16 rapide ni de FP8).

**1. vLLM 0.34, TP = 2, k = 3, 20 questions MT-Bench (1er tour) par langue :**

| tok/s | FR batch 1 | EN batch 1 | FR batch 8 | EN batch 8 | τ FR | τ EN |
|---|---|---|---|---|---|---|
| Ministral seul | 20,6 | 20,9 | 150,2 | 144,2 | — | — |
| Drafter public economize (converti) | 25,6 (×1,25) | 35,4 (×1,70) | 118,4 (**×0,79**) | 153,7 (×1,07) | **1,18** | 1,63 |

- Réponses fp16 saines (64 réponses RAG régénérées : toutes `stop`, bon français).
- Le seul drafter EAGLE-3 public pour Ministral (`flaitenberger/economize-eagle3-…`, Apache 2.0) utilise l'architecture standard avec d'autres noms de poids. `scripts/convert_economize.py` le convertit en recopiant la RoPE **yarn** du target, car il n'a pas de table rotary propre. Il sert de baseline B1.
- **Même problème que sur Qwen, en plus fort :** τ 1,18 en français contre 1,63 en anglais, et un ralentissement du français en batch 8. C'est la motivation directe de la version entreprise.
- v1 : avec ce drafter (428M), `gpu_memory_utilization` 0,85 ne laissait plus de cache KV. v2 : 0,93 et `max_model_len` 3 072.

**2. Entraînement en ligne (target sur 2 GPU, drafter sur le GPU 1) :**
- v1 : `max_memory` à 4 Gio sur le GPU 1, donc une partie des poids est partie sur le disque (tenseurs `meta`).
- v2 : `device_map: auto` équilibre le modèle (8,6 Go par GPU), et Adam ne tient plus sur le GPU 1.
- v3 : `device_map: sequential` avec `max_memory` 13 500 Mio / 14 Gio (GPU 0 rempli d'abord). **Un drafter de largeur MLP 6 144 s'entraîne** (8 pas faits, la perte baisse). Avec la largeur du target (14 336, comme economize), Adam ne tient toujours pas.
- **Décision :** drafter Ministral avec un MLP de 6 144 (environ 300M paramètres, contre 428M pour economize). Il est aussi moins coûteux à chaque cycle de draft.
- Vitesse indicative : environ 0,4 ex/s sur des exemples courts. Pour 20 000 exemples, il faut donc au moins 14 h, sur 2 sessions Kaggle avec reprise depuis le checkpoint (déjà testée). Il faut ajouter la régénération FR/EN par Ministral (estimée à environ 19 h : Ministral occupe les 2 GPU).

## Outil `hyperglot` testé de bout en bout : cas RAG français (2026-12-07, notebook `eagle-fr-rag-demo`)

- **Outil** (`src/hyperglot/cli.py`, mode d'emploi `docs/outil.md`) : `prepare`, `regen`, `config`, `train`, `eval`. Entrées JSONL, CSV ou texte. Jeu de test tiré des requêtes ou fourni. Toutes les langues sont acceptées (`n_<langue>`, `-1` = tous les exemples).
- **Cas test :** RAG en français construit à partir de PIAF (MIT) avec `scripts/make_rag_demo.py`, sous la forme « document + question ». Le test fait 100 questions sur 20 articles **jamais vus à l'entraînement**. L'entraînement utilise 3 456 requêtes, dont 3 256 en train et 200 en validation.
- **Départ :** drafter public AngelSlim, vocab reconstruit sur les réponses RAG du target. C'est le cas d'une entreprise sans Hyperglot.
- **Durée totale : 37 min** sur 2 × T4, dont environ 7 min de régénération (2 GPU), 17 min d'entraînement (1 époque) et 6 min d'évaluation. Les réponses RAG sont courtes (environ 46 tokens).
- La première tentative (`eagle-fr-byod-rag`) est restée 7 h 30 en file d'attente, même après un nouvel envoi. Le notebook a été supprimé (il n'avait jamais tourné) et relancé sous un autre nom, qui a démarré immédiatement. Une commande `kaggle kernels status` n'est pas un diagnostic suffisant : un notebook peut rester coincé dans la file.

| τ k = 5, test RAG (100 questions, 1 tour) | AngelSlim (départ) | **Drafter adapté** | Différence appariée |
|---|---|---|---|
| Qwen3-4B | 1,654 [1,592 ; 1,724] | **2,422 [2,300 ; 2,571]** | **+0,768 [+0,688 ; +0,861] (+46,5 %)** |

**Conclusion :** avec 3 000 requêtes de son domaine et moins d'une heure de GPU, une entreprise gagne +46 % de τ sur des documents nouveaux. Le critère de la phase 7 (« outil testé de bout en bout ») est rempli.

## Q0b Ministral, v1 : échec (2026-12-07, notebook `eagle-fr-ministral-q0b`, 14 min)

- **Régénération** : vLLM ne démarre pas (`custom_all_reduce.cuh: invalid argument`). L'option `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` était active avant vLLM ; la même régénération marchait sans elle dans Q0. Elle n'est maintenant activée qu'après vLLM.
- **Évaluation** : le target et le drafter sont sur deux GPU différents, et les embeddings n'étaient pas déplacés. Corrigé dans `eval/drafters.py`.
- **Entraînement** : non testé, faute de données régénérées.
- Les mémoires max affichées par Q0 et Q0b v1 étaient fausses (comparaison de texte dans `awk`). Corrigé dans Q0b.

## Q0b v2, Q0c, Q0d : mémoire de l'entraînement Ministral (2026-12-08 au 12)

- **Q0b v2 :** régénération OK (1 000 prompts en 41 min, 375 tok/s) et évaluation OK. Entraînement : mémoire insuffisante dans la perte, corrigé par un calcul par blocs de 256 positions.
- **Q0c :** le premier pas passe, puis mémoire insuffisante dans l'attention TTT, corrigé par un calcul par blocs de lignes.
- **Q0d :** 10 pas réussis avec les exemples les plus longs en premier. Maximum 14 199 Mo (GPU 0) et 14 115 Mo (GPU 1).

## Régénération Ministral (2026-12-12, notebooks `eagle-fr-regen-ministral-0` et `-1`)

- 22 000 réponses sur 22 500 (le dernier lot de 500 prompts anglais manque dans la partie 0).
- Partie 1 vérifiée en entier : 99,3 % dans la bonne langue, aucune réponse vide. Partie 0 : seul le premier lot a été vérifié (99,7 % en français).

## M1 : drafter Ministral, session 1 (2026-12-12/13, notebook `eagle-fr-train-m1c`)

- **Attente :** environ 12 h en file entre le premier envoi et le départ. Relancer sous un autre nom n'a rien débloqué cette fois ; des tests GPU vides passaient puis restaient eux aussi en file.
- **852 pas sur 1 250** en 10 h (environ 0,4 ex/s), arrêt propre sur le budget de temps, checkpoint sauvegardé.

| Validation (1re position, 100 exemples par langue) | Départ (economize) | Pas 400 | Pas 800 | Pas 852 |
|---|---|---|---|---|
| Précision FR | 0,275 | 0,569 | 0,602 | 0,605 |
| Précision EN | 0,526 | 0,549 | 0,560 | 0,561 |

- **Lecture :** la précision en français fait plus que doubler, et l'anglais ne baisse pas. C'est une mesure de validation, pas un τ : l'acceptation sur MT-Bench reste à mesurer.
- **Suite :** session 2 avec `m1_ministral_fr15k_en5k_s2.yaml` (398 pas, environ 5 h) après le retour du quota (0,95 h restante jusqu'au 2026-12-19), puis évaluation et vitesse vLLM.

## M1 : session 2, évaluation et vitesse (2026-12-19, notebooks `eagle-fr-train-m1-s2`, `eagle-fr-eval-m1`, `eagle-fr-speed-m1`)

- **Reprise** depuis le checkpoint de la session 1 : 1 250 pas sur 1 250 en 265 min, `terminé=True`. Validation finale (1re position) : FR 0,613, EN 0,564 (départ economize : 0,275 / 0,526).
- **τ (notre évaluateur, MT-Bench, 80 questions × 2 tours, 256 tokens)** :

| τ | economize | **M1** |
|---|---|---|
| FR, k = 3 | 1,359 [1,314 ; 1,412] | **1,945** [1,866 ; 2,034] |
| FR, k = 5 | 1,374 [1,325 ; 1,432] | **2,029** [1,932 ; 2,136] |
| EN, k = 3 | 1,903 [1,827 ; 1,983] | **1,970** [1,891 ; 2,051] |
| EN, k = 5 | 1,968 [1,879 ; 2,062] | **2,066** [1,969 ; 2,168] |

- **Vitesse vLLM 0.35** (2 × T4, TP = 2, fp16, k = 3, 40 questions par langue) :

| tok/s (gain) | FR batch 1 | FR batch 8 | EN batch 1 | EN batch 8 |
|---|---|---|---|---|
| Ministral seul | 25,9 | 170,1 | 26,0 | 165,4 |
| economize | 28,7 (×1,11) | 140,2 (×0,82) | 40,1 (×1,54) | 191,5 (×1,16) |
| **M1** | **41,3 (×1,60)** | **196,2 (×1,15)** | **41,9 (×1,61)** | **201,1 (×1,22)** |

- En batch 1, les 40 textes par langue sont identiques à ceux de la cible seule, pour les deux drafters.
- Gain plus faible que sur Qwen3-4B, probablement à cause du MLP gelé (contrainte mémoire du T4).

## Comparaison avec les drafters publics récents de Qwen3-4B (2026-12-19, notebooks `eagle-fr-compare-qwen3-4b` et `-b`)

- Même protocole que la phase 5, avec **vLLM 0.35** (1 × T4, fp16, 40 questions par langue). Le modèle seul y est plus rapide qu'avec vLLM 0.34 (26,5 contre 19,3 tok/s en FR), donc les gains relatifs baissent par rapport au §3.7.

| Gain | FR batch 1 | FR batch 8 | EN batch 1 | EN batch 8 |
|---|---|---|---|---|
| AngelSlim | ×1,19 | ×0,93 | ×1,70 | ×1,37 |
| WhiFlash | ×1,26 | ×1,00 | ×2,11 | **×1,76** |
| DeepSeek EAGLE-3 ttt7, k = 3 | ×1,22 | ×0,98 | ×1,55 | ×1,24 |
| DeepSeek DSpark (block 7, k = 7) | ×1,47 | ×0,94 | **×2,42** | ×1,50 |
| **E4b** | **×1,91** | **×1,48** | ×2,02 | ×1,64 |

- **Conclusion :** E4b est le plus rapide en français dans les deux cas. En anglais, DSpark (batch 1) et WhiFlash (batch 8) font mieux.
- DeepSeek EAGLE-3 : architecture `Qwen3Eagle3Model` inconnue de vLLM 0.35, renommée en `Eagle3Qwen3ForCausalLM` (poids inchangés, 5 couches auxiliaires). k = 7 est plus lent que k = 3.
- z-lab DFlash (5 couches) : ne tient pas en mémoire à côté de Qwen3-4B sur un T4, même à 0,93 et contexte 2 048.
- Option `--method` (eagle3, dflash, dspark) ajoutée à `scripts/vllm_speed.py`.

## Nouveau nom et dépôt Hugging Face unique (2026-12-19)

- Le projet s'appelle **Hyperglot** : paquet et commande `hyperglot`, distribution `hyperglot-spec`, dépôt GitHub `Touayouch/hyperglot`. Les anciens notebooks Kaggle gardent leurs noms `eagle-fr-*`.
- **Hugging Face : un seul dépôt `Hassan-touayouch/hyperglot`, un drafter par branche** (`qwen3-4b`, `qwen3-4b-de`, `ministral-3-8b`). vLLM choisit la branche avec `"revision"` dans `--speculative-config` ; notre code accepte `dépôt@branche`.
- Envoi des poids depuis Kaggle (notebook `hyperglot-hf-upload`, sans GPU), avec un jeton limité à ce dépôt, supprimé juste après : l'envoi depuis le PC plafonne à environ 7 Ko/s.
- Readme réécrit (court, en anglais), licence Apache 2.0 ajoutée, ancien cahier des charges retiré du dépôt.

## Test du champ `revision` de vLLM (2026-12-19, notebook `hyperglot-revision-test`, 5 min de GPU)

- But : vérifier que vLLM 0.35 charge bien le drafter de la branche demandée (`"revision"` dans `--speculative-config`), ce dont dépend le dépôt Hugging Face unique.
- Drafter public AngelSlim, 3 questions EN : une branche inexistante **échoue** (404 sur la révision), le commit exact **marche** (37,2 tok/s, τ 1,84). vLLM transmet donc bien la révision.
- Le test sur `Hassan-touayouch/hyperglot` lui-même se fera après la publication : le dépôt privé n'est pas accessible depuis Kaggle sans jeton.
