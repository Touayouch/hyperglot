# EAGLE-FR — Adapter un drafter EAGLE-3 au français

Rapport du projet, version du 2026-11-30. Il sert aussi de brouillon d'article. Le détail de chaque run (dates, incidents, décisions) est dans [journal.md](journal.md).

## Résumé

Les drafters EAGLE-3 publics sont entraînés presque uniquement en anglais. Sur Qwen3-4B, ils acceptent **29 à 45 % de tokens en moins en français** qu'en anglais. Les drafters publics comparés ici sont AngelSlim et WhiFlash.

Nous montrons que la cause principale est le **draft vocab**. Les 32 000 tokens que le drafter peut proposer ne couvrent que **82 %** des tokens des réponses françaises de Qwen3-4B, contre 98 % en anglais. Le reste ne peut jamais être proposé.

Notre drafter final, **E4b**, est obtenu en trois étapes, pour environ 7 h d'entraînement sur 2 GPU T4 :

1. Nous partons du drafter public AngelSlim.
2. Nous lui greffons un vocab bilingue reconstruit à partir des sorties du modèle (couverture FR de 99 %).
3. Nous le fine-tunons sur 15 000 réponses françaises et 5 000 réponses anglaises régénérées par Qwen3-4B.

Ce drafter donne les résultats suivants :

- **τ en français** : +74 % sur MT-Bench, et en anglais +27 % (k = 5, face à AngelSlim).
- **Tâches non vues à l'entraînement** : +57 % en traduction EN → FR et +67 % en résumé français.
- **Vitesse réelle avec vLLM sur un T4** :
  - en français, la génération est **2,57 fois plus rapide** que sans drafter, contre 1,60 avec AngelSlim ;
  - en batch 8, AngelSlim *ralentit* le français (×0,92), alors qu'E4b reste à ×1,45.

## 1. Contexte

Dans le décodage spéculatif EAGLE-3, un petit drafter (1 couche de décodeur) propose k tokens à partir des états cachés du modèle cible. Le modèle cible vérifie ces k tokens en une seule passe. La sortie est identique à la génération normale. On mesure le gain par la **longueur d'acceptation τ** : le nombre moyen de tokens produits par passe du modèle cible.

Le drafter ne prédit que dans un **draft vocab** réduit (32k tokens sur 152k), avec des tables de correspondance d2t et t2d. Un token absent de ce vocab fait échouer le cycle de draft dès qu'il apparaît.

**Questions étudiées :**

- **Q1.** Quel est l'écart FR/EN des drafters publics ?
- **Q2.** Combien de données françaises faut-il ?
- **Q3.** Faut-il garder de l'anglais dans les données ?
- **Q4.** Le draft vocab limite-t-il le français ?
- **Q5.** Le gain se voit-il en vitesse réelle ?
- **Q6.** Le gain se généralise-t-il à d'autres tâches ?

## 2. Protocole

**Cible.** `Qwen/Qwen3-4B` en mode non-thinking, en fp16 avec une LM head en fp32.

**Évaluateur.** Un évaluateur maison, en greedy, avec un draft en chaîne. Il est validé contre vLLM : même τ et mêmes couches auxiliaires [2, 18, 33]. Il est testé pour donner une sortie identique à la génération normale, à 31 tests sur CPU.

**Jeux d'évaluation :**

- **MT-Bench** : 80 questions × 2 tours, en anglais et dans sa traduction française, 256 tokens par tour.
- **Traduction EN → FR** : WMT14 newstest, 200 extraits de 3 phrases.
- **Résumé français** : OrangeSum, 200 articles tronqués à 600 mots.

**Statistiques.** Intervalles de confiance à 95 % par bootstrap sur les prompts. Les comparaisons entre drafters sont **appariées** (mêmes prompts, 4 000 tirages).

**Données d'entraînement.** Seules les réponses sont régénérées par Qwen3-4B, en greedy et en non-thinking. Le drafter apprend donc la vraie distribution du modèle cible.

- **Prompts FR** : 25 807 prompts de `angeluriot/french_instruct`. Nous gardons **seulement les sources dont la licence permet un usage commercial** : HC3, Evol-Instruct, Dolly, Logic Inference OA, GSM8K, Aya, OASST. Alpaca, LIMA, WikiHow et ShareGPT sont exclus.
- **Prompts EN** : 22 000 prompts d'`ultrachat_200k` (MIT).
- **Nettoyage** : les prompts MT-Bench sont retirés, les doublons et les réponses dans la mauvaise langue ou en boucle sont filtrés, et la part de chaque source est plafonnée.

**Entraînement.** Entraînement online, avec la cible sur un GPU et le drafter sur l'autre.

- Training-time test (TTT) sur 3 pas, avec un poids décroissant de 0,9 par pas.
- 1 époque, taux d'apprentissage 6e-5, accumulation de gradient 16.
- Initialisation depuis `AngelSlim/Qwen3-4B_eagle3` (Apache 2.0).

**Matériel.** Kaggle, 2 × Tesla T4.

## 3. Résultats

### 3.1 Écart FR/EN des drafters publics (Q1)

| Drafter (MT-Bench) | τ EN, k = 5 | τ FR, k = 5 | Écart FR/EN |
|---|---|---|---|
| AngelSlim 4B | 2,247 | 1,541 | −31 % |
| WhiFlash 4B (non commercial) | 3,028 | 1,651 | −45 % |
| n-gram (sans entraînement) | 1,352 | 1,446 | +7 % |

Un meilleur drafter anglais n'aide presque pas en français. WhiFlash gagne +0,78 de τ en anglais face à AngelSlim, mais seulement +0,11 en français. En français, les deux drafters EAGLE-3 font à peine mieux qu'un simple n-gram.

### 3.2 Couverture du draft vocab (Q4, diagnostic)

Couverture des tokens de réponses françaises et anglaises par des vocabs de 32k tokens. Le corpus proxy est `french_instruct` et UltraChat.

| Vocab | Couverture EN | Couverture FR |
|---|---|---|
| AngelSlim 4B | 97,9 % | 74,3 % |
| WhiFlash 4B | 98,1 % | 70,4 % |
| V-EN (construit sur l'anglais) | 98,6 % | 78,0 % |
| **V-MIX 50 % FR** | **98,2 %** | **99,5 %** |

Entre 22 et 30 % des tokens d'une réponse française ne peuvent jamais être proposés par un drafter public. Ce sont des mots très courants : « les », « vous », « dans », « être », « avec »…

Sur les réponses de Qwen3-4B elles-mêmes, le vocab d'AngelSlim couvre 81,9 % du français, contre 98,5 % de l'anglais. Un vocab bilingue V-MIX couvre **99 %** du français sans rien perdre en anglais.

### 3.3 Fine-tuning en français : quantité de données (Q2)

| τ MT-Bench FR, k = 5 | AngelSlim | FR-1k | FR-5k | FR-20k |
|---|---|---|---|---|
| τ | 1,541 | 2,018 | 2,250 | **2,344** |

- 1 000 exemples donnent déjà environ 65 % du gain total.
- Au-delà, les rendements sont décroissants mais significatifs : FR-20k − FR-5k = +0,094 [0,080 ; 0,108].
- En anglais, τ est stable dès 1k exemples (+16 % face à AngelSlim). Ce gain vient de l'adaptation au style non-thinking de la cible.

### 3.4 Mélange français/anglais (Q3)

Le drafter E3 remplace 5 000 des 20 000 exemples français par 5 000 exemples anglais.

| Différence appariée, k = 5 | τ FR | τ EN |
|---|---|---|
| E3 − FR-20k | −0,037 (−1,6 %) | **+0,278 (+10,7 %)** |

Garder un quart d'anglais coûte très peu en français et rapporte beaucoup en anglais.

### 3.5 Greffe d'un vocab bilingue (Q4)

**Méthode.** Nous gardons la couche et la projection `fc` déjà entraînées d'AngelSlim, et nous remplaçons le draft vocab par V-MIX (50 % FR) :

1. V-MIX est construit à partir des réponses régénérées par la cible, sans le jeu de validation.
2. Les tables d2t et t2d sont reconstruites.
3. Les lignes de la LM head des tokens communs aux deux vocabs sont recopiées (27 000 sur 32 000).

Nous entraînons ensuite avec la même recette que sans greffe.

**Effet du vocab, à recette identique (k = 5, différences appariées) :**

| Comparaison | τ FR | τ EN |
|---|---|---|
| E4 (V-MIX, 20k FR) − FR-20k | **+0,397 (+16,9 %)** | −0,038 (−1,5 %) |
| E4b (V-MIX, 15k FR + 5k EN) − E3 | **+0,371 (+16,1 %)** | −0,042 (−1,5 %) |

**Ablation de la part de français dans le vocab :**

| Part de FR | τ FR, k = 5 | Différence FR | τ EN, k = 5 | Différence EN |
|---|---|---|---|---|
| 0,3 | 2,744 | +0,003 [−0,001 ; +0,008] | 2,579 | +0,008 [+0,002 ; +0,016] |
| 0,5 (E4) | 2,741 | — | 2,571 | — |
| 0,7 | 2,739 | −0,002 [−0,010 ; +0,006] | 2,563 | −0,007 [−0,015 ; −0,000] |

**Constats :**

- Le vocab apporte environ +16 % en français, pour −1,5 % en anglais.
- Les effets du vocab et du mélange **s'additionnent** presque sans interférer.
- Entre 30 % et 70 % de français, τ en français est **plat** (écarts ≤ 0,003, non significatifs). L'anglais gagne très légèrement quand on lui laisse plus de place (+0,008 à 0,3). **Le gain vient de la présence du français dans le vocab, pas du réglage fin du mélange** : le choix exact de la part n'est pas critique, et 0,3 serait aussi bon que 0,5.

### 3.6 Drafter final E4b, face aux drafters publics

| τ MT-Bench | AngelSlim | WhiFlash (NC) | FR-20k | E3 | E4 | **E4b** |
|---|---|---|---|---|---|---|
| FR, k = 3 | 1,530 | 1,598 | 2,171 | — | 2,468 | 2,422 |
| FR, k = 5 | 1,541 | 1,651 | 2,344 | 2,307 | **2,741** | 2,678 |
| EN, k = 3 | 2,168 | **2,625** | 2,375 | — | 2,343 | 2,521 |
| EN, k = 5 | 2,247 | **3,028** | 2,609 | 2,887 | 2,571 | 2,845 |

- **E4b face à AngelSlim** (k = 5) : FR **+73,8 %**, EN **+26,6 %**.
- **E4b face à WhiFlash** : FR +62,2 %, EN −6,1 %.
- **L'écart FR/EN** passe de −31 % (AngelSlim) à −6 % (E4b).

Nous publions **E4b** plutôt qu'E4. Il n'est que 2,3 % sous E4 en français, mais 10,7 % au-dessus en anglais.

### 3.7 Vitesse réelle avec vLLM (Q5)

Réglages : vLLM 0.34.0, 1 × T4, fp16, k = 3, MT-Bench 1er tour, 40 questions par langue, 256 tokens.

| tokens/s (gain) | FR batch 1 | EN batch 1 | FR batch 8 | EN batch 8 |
|---|---|---|---|---|
| Cible seule | 19,3 | 18,9 | 154,6 | 141,4 |
| AngelSlim | 30,9 (×1,60) | 44,0 (×2,32) | 141,8 (**×0,92**) | 192,1 (×1,36) |
| **E4b** | **49,5 (×2,57)** | **52,1 (×2,75)** | **224,6 (×1,45)** | **228,7 (×1,62)** |

Le drafter se charge dans vLLM sans conversion (`method: eagle3`).

En batch 8, un drafter anglais **ralentit** le français : chaque cycle coûte plus cher que les tokens qu'il fait gagner. Le drafter adapté reste rentable sous charge.

### 3.8 Tâches françaises non vues à l'entraînement (Q6)

| τ, k = 5 | AngelSlim | WhiFlash | E4 | **E4b** |
|---|---|---|---|---|
| Traduction EN → FR (WMT14) | 1,211 | 1,309 | 1,962 | 1,896 (**+56,6 %**) |
| Résumé FR (OrangeSum) | 1,419 | 1,550 | 2,433 | 2,366 (**+66,8 %**) |

Le gain se généralise. En traduction, les drafters anglais n'apportent presque rien (τ ≈ 1,2).

### 3.9 Deuxième langue : l'allemand (Q7)

Même recette qu'E4b, avec l'allemand à la place du français :
- 13 500 réponses DE régénérées par Qwen3-4B, à partir de prompts natifs (Dolly DE, OASST2, Aya, UltraChat DE) et de prompts UltraChat traduits par Qwen3-4B ;
- 5 000 réponses EN ;
- un vocab V-MIX DE/EN.

Évaluation sur MT-Bench DE (VAGOsolutions, avec les correctifs d'Aleph-Alpha).

| τ, k = 5 | AngelSlim | E4b (drafter FR) | **DE1** |
|---|---|---|---|
| MT-Bench DE | 1,496 | 1,647 | **2,578 (+72,4 %)** |
| MT-Bench EN | 2,247 | 2,845 | 2,826 |

- **La méthode se transfère telle quelle :** +72 % en allemand face à AngelSlim, presque exactement le gain obtenu en français (+74 %). L'IC 95 % apparié est [+1,03 ; +1,13].
- En allemand, AngelSlim tombe au même niveau qu'en français (1,50 contre 1,54). Le problème des drafters anglais n'est donc pas propre au français.
- **Le drafter FR n'aide presque pas l'allemand** (+10 % seulement). Il faut un drafter par langue, ou un drafter multilingue.
- En anglais, DE1 reste au niveau d'E4b : −0,018, IC [−0,042 ; +0,004].
- Coût : 1 traduction de prompts (~1 h de GPU), 1 régénération (~16 h de GPU) et 1 entraînement (~7 h). Aucun hyperparamètre n'a été réglé pour l'allemand.

Vitesse réelle en allemand (vLLM, mêmes réglages qu'au §3.7 : 1 × T4, k = 3, 40 questions, MT-Bench DE 1er tour) :

| tokens/s (gain) | DE batch 1 | DE batch 8 |
|---|---|---|
| Cible seule | 15,7 | 140,9 |
| AngelSlim | 28,1 (×1,79) | 126,1 (**×0,89**) |
| E4b (drafter FR) | 33,4 (×2,13) | 150,1 (×1,07) |
| **DE1** | **49,1 (×3,12)** | **224,6 (×1,59)** |

Comme en français, un drafter anglais **ralentit** l'allemand en batch 8, alors que le drafter adapté reste rentable. En anglais, DE1 atteint 52,7 tok/s en batch 1 et 234,2 en batch 8, soit le niveau d'E4b (52,1 et 228,7).

## 4. Limites

- **Une seule cible.** Nous n'avons testé que Qwen3-4B, en mode non-thinking. Une deuxième langue et une deuxième cible sont prévues : allemand, Qwen3-8B.
- **Arrondis fp16.**
  - Le décodage spéculatif est sans perte en arithmétique exacte. En fp16 sur T4, environ 30 textes sur 40 sont identiques à la génération normale.
  - Les écarts tombent sur les mêmes prompts et aux mêmes positions quel que soit le drafter. Ils viennent de quasi-égalités de l'argmax (écart top-1 − top-2 < 0,05 dans 38 cas sur 38 vérifiés), pas du drafter.
- **Vitesse.** Elle n'est mesurée que sur un T4 et en batch 1 et 8. Les batchs 32 à 64 et les modèles quantifiés restent à mesurer.
- **Décodage greedy uniquement.** Le gain avec échantillonnage (température > 0) n'est pas mesuré.
- **Couverture (§3.2).** Elle est mesurée en partie sur un corpus proxy, et nos vocabs sont construits sur la même distribution que le test. La comparaison juste est entre V-EN et V-MIX.
- **MT-Bench FR est une traduction.** Elle peut être moins naturelle qu'un vrai corpus français.
- **Licences.**
  - Les licences d'OrangeSum et de la traduction de MT-Bench restent à confirmer. Ces jeux servent seulement à l'évaluation et ne sont pas redistribués.
  - WhiFlash est sous licence non commerciale. Il sert seulement de point de comparaison.

## 5. Travaux liés

- **FR-Spec** (arXiv 2502.14856) et **VocabTrim** (arXiv 2506.22694) réduisent le vocab du drafter pour **gagner en vitesse**, sans adaptation à une langue.
- **SpecVocab** (arXiv 2602.13836) choisit un sous-vocab dynamique à chaque pas. **Ben Shoham** (arXiv 2603.05210) étudie le compromis entre couverture et latence pour un domaine.
- *Speculative Decoding Across Languages* (arXiv 2605.30580) et *The Disparate Impacts of Speculative Decoding* (arXiv 2510.02128) constatent une acceptation plus faible hors de l'anglais. Ils ne touchent pas au vocab.
- **Issue vLLM #50158** (commentaire du 1er août 2026) : un vocab 32k public couvre 19,4 % des sorties en russe. C'est le même diagnostic que le nôtre, fait de façon informelle et sans correctif.
- **Kolibri-1 EAGLE3** : drafter anglais/allemand avec un vocab fixe.

**Ce qui est nouveau, à notre connaissance :**

1. la mesure systématique du plafond de couverture et son lien avec τ ;
2. la greffe d'un vocab bilingue sur un drafter déjà entraîné ;
3. l'ablation à recette égale entre vocab et mélange ;
4. la vitesse réelle sous charge avec vLLM ;
5. des ressources ouvertes pour le français.

## 6. Coût

- **Drafter final** : environ 7 h d'entraînement sur 2 × T4 (Kaggle).
- **Données régénérées** : générées une seule fois, elles sont réutilisables pour tout nouveau drafter de Qwen3-4B.
- Le temps GPU de chaque run est noté dans [journal.md](journal.md).

## 7. Reproduire

- **Configs** : `configs/experiments/` (E4b : `e4b_vocab_mix_qwen3_4b.yaml`, évaluation : `e4b_eval_qwen3_4b.yaml`).
- **Résultats bruts** : `results/` (un JSON par run et par jeu), avec `results/summary.csv`.
- **Vitesse** : `scripts/vllm_speed.py`.
- **Tests** : `pytest` (41 tests, sur CPU).

## Crédits

- Qwen3 (Alibaba, Apache 2.0) ;
- AngelSlim (Tencent, Apache 2.0) ;
- EAGLE-3 (Li et al., 2025) ;
- vLLM ;
- `angeluriot/french_instruct`, UltraChat 200k, WMT14, OrangeSum, MT-Bench.
