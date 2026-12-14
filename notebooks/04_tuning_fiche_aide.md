# 04 — Calibration, Seuils, Benchmark Linéaire & Tuning Ciblé (`04_calibration_and_tuning.ipynb`)

> **Objectif :** Séparer ce qui relève du **réglage post-hoc des décisions** (calibration des probabilités + choix des seuils sans fuite) de ce qui relève d'un **gain intrinsèque de modèle** (benchmark linéaire L2 + variantes ciblées de fonction de perte), afin de verrouiller le modèle final avant l'interprétabilité biologique (`05`).

---

## Pipeline en un coup d'œil

```text
results/ae128_joint_l0.1_oof.csv (prédictions hors-pli de 03)
   └─► Section 01 : Audit de calibration (Brier, ECE, courbes) + Platt LOFO & seuils (0.50 / Macro-F1 / BalAcc)

data/processed/ (mêmes 5 plis stratifiés & préprocessing in-fold que 02 & 03)
   └─► Section 02 : 4 nouveaux modèles sur 5 plis
         ├─ L2_LogReg (1 régression L2 / tête, C choisi par CV interne 3 plis)
         ├─ AE128_Joint_SqrtPW (pos_weight amorti : √pos_weight)
         ├─ AE128_Joint_NoPW (BCE non pondérée)
         └─ AE128_Joint_TaskW (poids par tâche : 0.5 / 1.25 / 1.25)

results/*_oof.csv (6 modèles réunis)
   └─► Section 03 : Comparaison calibrée à conditions égales (Platt 0.50 vs Platt LOFO BalAcc)
         └─► Concordance 4 groupes (n = 725) + axe hormonal ER × PR (n = 1 039) & PR | ER+ (n = 804)
```

---

## Ce qui a été fait & Pourquoi

| Étape | Action réalisée | Pourquoi (enjeu méthodo) |
| :--- | :--- | :--- |
| **1. Calibration & seuils LOFO** | Courbes de fiabilité (*reliability diagrams*), Brier et ECE sur `AE128_Joint_l0.1`, puis recalibrage **Platt scaling** sur logits + recherche de seuils en *Leave-One-Fold-Out* (`4` stratégies : `Raw 0.50`, `Platt 0.50`, `Platt Macro-F1`, `Platt BalAcc`). | `pos_weight` décale mécaniquement les probabilités sigmoïdes (sous-estimation d'`ER`/`PR`, surestimation d'`HER2`). Le seuil `0.50` brut n'est donc pas neutre et pénalisait `HR+/HER2+` et `ER+/PR-`. |
| **2. Benchmark linéaire L2** | Entraînement d'une `LogisticRegressionCV` L2 par tête sur les mêmes `~17 065` gènes actifs standardisés *in-fold*, avec sélection interne de `C ∈ {1e-4, 1e-3, 1e-2, 1e-1, 1.0}` (CV 3 plis, `average_precision`, `class_weight="balanced"`). | Vérifier rigoureusement en régime `p >> n` (`876` patientes vs `17 065` gènes) si l'architecture neuronale multi-tête apporte un gain réel face à un modèle linéaire convexe bien régularisé. |
| **3. Tuning ciblé de la perte** | Test de 3 hypothèses ciblées sur `AE128_Joint_l0.1` (sans grille aveugle) : `SqrtPW` (`√pos_weight`), `NoPW` (BCE brute) et `TaskW` (`0.5 / 1.25 / 1.25`). | Éviter de surapprendre les 5 plis par un *grid search* massif et tester directement si réduire la pression sur `ER` ou adoucir `pos_weight` améliore `PR_IHC` et `HER2_Final`. |
| **4. Arbitrage calibré (6 modèles)** | Application uniforme de `Platt 0.50` et `Platt LOFO BalAcc` aux 6 modèles (`L2_LogReg`, `Baseline_MLP`, `AE128_Joint_l0.1`, `SqrtPW`, `NoPW`, `TaskW`) sur les 4 groupes cliniques et `ER × PR`. | Les probabilités brutes n'ayant pas la même échelle selon la perte (`NoPW` vs `FullPW` vs `LogReg`), seule une évaluation **à calibration égale** permet de départager les modèles en décision clinique. |

---

## Outils, Scripts & Paramètres clés

* **Scripts `src/` appelés :**
  * `src/dataset.py` : `TARGET_COLS`, `load_processed_data`, `get_cv_splits(n_splits=5, random_state=42)`, `prepare_fold_data(batch_size=32, use_pos_weight=True)`.
  * `src/models.py` : `MultiHeadAutoencoderMLP` (architecture `AE128_Joint` figée : `encoder_dims=(256,)`, `bottleneck_dim=128`, `head_dims=(32,)`, `input_dropout=0.40`, `noise_std=0.10`, `hidden_dropout=0.35`, `layernorm`, `silu`).
  * `src/engine.py` : `set_seed`, `get_device`, `fit_autoencoder_fold(recon_weight=0.1, lr=3e-4, weight_decay=3e-2, max_epochs=80, patience=12)`, `compute_head_metrics`.
* **Librairies & fonctions principales :**
  * `scipy.special.logit` (transformation probabilité → logit avant Platt scaling).
  * `sklearn.linear_model.LogisticRegression(C=1e6, solver="lbfgs")` (Platt scaling non régularisé à 2 paramètres : pente + ordonnée à l'origine).
  * `sklearn.linear_model.LogisticRegressionCV(Cs=[1e-4..1.0], cv=3, scoring="average_precision", class_weight="balanced")`.
  * `sklearn.calibration.calibration_curve(n_bins=8, strategy="quantile")`, `brier_score_loss`, `compute_ece(n_bins=10)`, `find_best_threshold()` (grille `0.10–0.90` / `0.05–0.95`).
* **Paramètres clés observés en Section 01 (`AE128_Joint_l0.1`, moyenne ± std sur 5 plis) :**
  * **Intercepts Platt :** `ER_IHC = +1.1176`, `PR_IHC = +0.4025`, `HER2_Final = -0.9420` (signes exactement opposés au biais de `pos_weight`).
  * **Seuils LOFO `BalAcc` (très stables) :** `ER_IHC = 0.681 ± 0.017`, `PR_IHC = 0.662 ± 0.016`, `HER2_Final = 0.126 ± 0.008` (vs seuils `Macro-F1` très instables : `± 0.125` sur `ER`, `± 0.137` sur `PR`).

---

## Choix méthodologiques majeurs

1. **Pourquoi `Platt scaling` (2 paramètres) plutôt qu'une régression isotonique ?**
   Avec `~764–1 044` patientes par tête, une régression isotonique (non paramétrique) surapprend facilement les queues de distribution. Le décalage induit par `pos_weight` étant une translation linéaire dans l'espace des logits, une régression logistique à 2 paramètres corrige exactement ce biais tout en préservant l'ordre des prédictions intra-pli.
2. **Pourquoi privilégier un tuning par hypothèses plutôt qu'un *grid search* ?**
   Sur `n = 1 095` patientes, optimiser des dizaines d'hyperparamètres sur les mêmes 5 plis crée un biais d'optimisme sur la validation croisée. Trois variantes ciblées + un benchmark linéaire répondent à des questions scientifiques précises sans exploser le temps CPU.
3. **Pourquoi séparer deux points de fonctionnement calibrés (`Platt 0.50` vs `Platt BalAcc`) ?**
   En clinique, maximiser l'exactitude globale (`Platt 0.50`) favorise mécaniquement la classe majoritaire (`HR+/HER2-`) au détriment des profils minoritaires/discordants (`HR+/HER2+`, `ER+/PR-`). Présenter les deux régimes explicite clairement le compromis sensibilité/spécificité.

---

## Ce qu'on aurait pu faire différemment

* **Calibration *nested* stricte :** le *Platt scaling* LOFO ajuste le calibrateur sur les OOF des 4 autres plis (`≠ k`), dont les modèles ont vu les patientes du pli `k` lors de leur entraînement (couplage de second ordre faible). Une validation imbriquée complète (ou un jeu de test externe type METABRIC) supprimerait totalement ce couplage.
* **Fixer `C` par tête pour `L2_LogReg` :** la forte ECE de `L2_LogReg` (`0.0398`) vient du saut d'ordre de grandeur de `C` d'un pli à l'autre (`1e-4` vs `1.0`), qui change l'échelle des logits. Un `C` fixé par tête ou un Platt scaling ajusté *intra-pli* sur validation interne réduirait ce défaut de calibration.
* **Régularisation différenciée par tête dans le réseau :** puisque `ER`/`PR` préfèrent `C = 1e-4` et `HER2` préfère `C = 1.0`, une architecture hybride (encodeur partagé + connexion résiduelle linéaire parcimonieuse dédiée à `HER2`) aurait pu réconcilier les deux régimes.
* **Métriques seuillées par `PR | ER+` :** optimiser le seuil de `PR_IHC` conditionnellement aux patientes prédites `ER+` plutôt que globalement sur toute la cohorte améliorerait encore la séparation `ER+/PR+` vs `ER+/PR-`.

---

## Conclusions & Artefacts générés

* **1. Effet de la calibration (`AE128_Joint_l0.1`, OOF) :**
  * L'ECE chute de **`94%` sur `ER_IHC`** (`0.0781 → 0.0048`), **`65%` sur `PR_IHC`** (`0.0581 → 0.0204`) et **`80%` sur `HER2_Final`** (`0.0799 → 0.0162`), avec baisse du Brier sur les 3 têtes et alignement exact des moyennes prédites sur les prévalences (`0.7728`, `0.6705`, `0.1500`).
  * Le seuil `Platt BalAcc` relève simultanément tous les sous-groupes durs par rapport à `Raw 0.50` : **`HR+/HER2+` (`61.25% → 68.75%`)**, **`HR-/HER2+` (`80.00% → 86.67%`)**, **`ER+/PR-` (`21.14% → 25.20%`)** et **`PR | ER+` (`0.6839 → 0.6991`)**, portant le **Macro F1 4 groupes à `0.7750`**.

* **2. Classement 5-Fold CV (`Mean ± Std`) — le benchmark linéaire révèle un conflit de régularisation :**

| Modèle | Macro ROC-AUC | Macro PR-AUC | `ER_IHC` PR-AUC | `PR_IHC` PR-AUC | `HER2_Final` PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`L2_LogReg`** | **`0.9277 ± 0.0181`** | **`0.9162 ± 0.0083`** | **`0.9787 ± 0.0106`** | `0.9420 ± 0.0166` | **`0.8280 ± 0.0110`** |
| **`Baseline_MLP`** | `0.9210 ± 0.0126` | `0.9095 ± 0.0132` | `0.9725 ± 0.0193` | **`0.9426 ± 0.0155`** | `0.8132 ± 0.0352` |
| **`AE128_Joint_SqrtPW`** | `0.9257 ± 0.0133` | `0.9071 ± 0.0094` | `0.9752 ± 0.0120` | `0.9405 ± 0.0157` | `0.8056 ± 0.0243` |
| **`AE128_Joint_TaskW`** | `0.9230 ± 0.0158` | `0.9051 ± 0.0118` | `0.9746 ± 0.0167` | `0.9321 ± 0.0269` | `0.8085 ± 0.0176` |
| **`AE128_Joint_NoPW`** | `0.9178 ± 0.0186` | `0.9045 ± 0.0152` | `0.9726 ± 0.0112` | `0.9379 ± 0.0148` | `0.8029 ± 0.0329` |
| **`AE128_Joint_l0.1`** | `0.9264 ± 0.0138` | `0.9036 ± 0.0109` | `0.9719 ± 0.0150` | `0.9371 ± 0.0261` | `0.8018 ± 0.0217` |

  * *Explication biologique :* en CV interne, `L2_LogReg` choisit une pénalité L2 massive pour **`ER_IHC` (`C = 1e-4` sur 4/5 plis)** et **`PR_IHC` (`C = 1e-4–1e-3`)** (programme luminal diffus), mais une pénalité **`1 000×–10 000×` plus faible pour `HER2_Final` (`C = 1.0` sur 4/5 plis)** (amplicon focal `17q12`/`ERBB2`). Un tronc neuronal partagé impose un compromis unique aux 3 têtes.

* **3. Décision clinique calibrée (Section 03) — victoire des autoencodeurs conjoints :**

| Modèle | Mean ECE | Acc 4 grp (`Platt 0.50`) | MF1 4 grp (`Platt 0.50`) | Acc 4 grp (`BalAcc`) | MF1 4 grp (`BalAcc`) | `HR+/HER2+` (`BalAcc`) | `PR \| ER+` (`BalAcc`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`L2_LogReg`** | `0.0398` | `86.21%` | `0.7250` | `81.10%` | `0.7239` | `63.75%` | `0.7158` |
| **`Baseline_MLP`** | `0.0224` | `85.93%` | `0.7505` | `84.97%` | `0.7587` | `61.25%` | `0.7104` |
| **`AE128_Joint_l0.1`** | `0.0138` | `86.76%` | `0.7670` | **`85.52%`** | **`0.7750`** | **`68.75%`** | `0.6991` |
| **`AE128_Joint_SqrtPW`** | `0.0167` | `87.45%` | `0.7632` | `83.59%` | `0.7299` | `58.75%` | **`0.7209`** |
| **`AE128_Joint_NoPW`** | **`0.0136`** | **`87.86%`** | **`0.7685`** | `84.00%` | `0.7284` | `60.00%` | `0.7094` |
| **`AE128_Joint_TaskW`** | `0.0165` | `86.07%` | `0.7455` | `84.97%` | `0.7464` | `58.75%` | `0.6748` |

  * `L2_LogReg` souffre d'une calibration presque `3×` moins bonne (`ECE = 0.0398`) à cause des sauts de `C` entre plis et décroche en concordance 4 groupes (`mf1_4grp = 0.724–0.725`), malgré le meilleur rappel exact sur `ER+/PR-` (`30.08%`).
  * **`AE128_Joint_NoPW`** est le meilleur modèle orienté exactitude pure à `Platt 0.50` (**`87.86%`** 4 groupes, `83.35%` `ER × PR`).
  * **`AE128_Joint_l0.1` (+ Platt LOFO)** est **verrouillé comme modèle principal** pour `05_biological_interpretability.ipynb` : meilleure concordance clinique équilibrée de toute l'étude (**`MF1 4 groupes = 0.7750`**, `HR+/HER2+ = 68.75%`, `HR-/HER2+ = 86.67%`, `ECE = 0.0138`) + espace latent unifié `128D` exploitable.

* **Fichiers exportés dans `results/` :**
  * `tuning_and_linear_fold_metrics.csv`.
  * `l2_logreg_oof.csv`, `ae128_joint_sqrtpw_oof.csv`, `ae128_joint_nopw_oof.csv`, `ae128_joint_taskw_oof.csv`.