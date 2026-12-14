# 03 — Autoencoder Bottleneck + Multi-Head MLP (`03_autoencoder_mlp.ipynb`)

> **Objectif :** Évaluer, à capacité d'encodeur strictement égale à la baseline (`~17 065 → 256 → 128`), si contraindre la représentation latente par une perte de reconstruction transcriptomique (pré-entraînée ou conjointe) améliore la généralisation, la stabilité sur `HER2_Final`, la concordance clinique en 4 groupes et l'axe hormonal `ER × PR`.

---

## Pipeline en un coup d'œil

```text
data/processed/ (mêmes 5 plis stratifiés & préprocessing in-fold que 02)
   ├─► Vérification de parité (Pli 0) ──► Encodeur AE128 ≈ tronc Baseline MLP (~4.4M params)
   ├─► Ablation contrôlée (Pli 0) ──────► Largeur (128D vs 64D), Warm-up (15→7 ep), λ ∈ {0.05, 0.1, 0.5}
   ├─► Benchmark 5-Fold CV (4 régimes AE vs Baseline_MLP)
   │     ├─ Phase 1 non supervisée (128D, 100 ep) ──► AE128_Frozen & AE128_Warmup_FT
   │     └─ Entraînement conjoint depuis zéro ──────► AE128_Joint_l0.1 & AE64_Joint_l0.1
   ├─► Diagnostic apparié par pli (Δ = AE - Baseline) & concordance 4 groupes (n = 725)
   └─► Audits du modèle retenu (AE128_Joint_l0.1) ──► 4 groupes + PAM50 + axe dédié ER × PR
```

---

## Ce qui a été fait & Pourquoi

| Étape | Action réalisée | Pourquoi (enjeu méthodo) |
| :--- | :--- | :--- |
| **1. Parité d'encodeur** | Alignement de `MultiHeadAutoencoderMLP` sur `encoder_dims=(256,)` → `bottleneck_dim=128` (vs `shared_dims=(256, 128)` en baseline) et vérification des formes/paramètres sur le Pli 0. | Isoler l'effet pur de la **contrainte de reconstruction** sans le confondre avec une profondeur ou une largeur d'encodeur différente. |
| **2. Ablation Pli 0** | Pré-entraînement `128D` et `64D` (`100` époques), puis comparaison de `Frozen` (`128D`/`64D`), `Warmup_FT` (`15` époques de warm-up), et `Joint` (`λ ∈ {0.05, 0.1, 0.5}` en `128D`, `λ = 0.1` en `64D`). | Calibrer la durée du warm-up (`15 → 7` époques, l'optimum gelé étant atteint à l'époque `7`) et verrouiller les 4 régimes pertinents avant de lancer 5 plis sur CPU. |
| **3. Benchmark 5-Fold CV** | Pré-entraînement `128D` partagé par pli (pour `Frozen` et `Warmup_FT`) + entraînement de `AE128_Joint_l0.1` et `AE64_Joint_l0.1` sur les 5 plis (`seed = 42 + fold`), comparaison directe avec `Baseline_MLP`. | Mesurer moyenne et variance inter-plis par tête et comparer les régimes sur des données strictement identiques. |
| **4. Diagnostic apparié** | Calcul des écarts appariés pli par pli (`AE - Baseline`) sur `Macro PR-AUC` et `HER2_Final`, boxplots par tête, et comparaison des 5 modèles en concordance clinique 4 groupes (`n = 725`, seuil `0.5`). | Vérifier si les gains/pertes sont systématiques ou tirés par 1–2 plis, et traduire les scores en décision clinique conjointe. |
| **5. Audits du modèle lead** | Sur `AE128_Joint_l0.1` : matrices 4 groupes (`n = 725`), `PAM50` (`n = 1 095`), tumeurs sans `HER2` (`n = 331`), **plus audit dédié `PR_IHC` conditionnel sur `ER+` (`n = 804`) et matrice `ER × PR` (`n = 1 039`)**. | Détailler les erreurs résiduelles (`HR+/HER2+`, `ER+/PR-`) que le regroupement `HR+ = ER+ ou PR+` masquait jusqu'ici. |

---

## Outils, Scripts & Paramètres clés

* **Scripts `src/` appelés :**
  * `src/dataset.py` : `TARGET_COLS`, `load_processed_data`, `get_cv_splits(n_splits=5, random_state=42)`, `prepare_fold_data(batch_size=32, use_pos_weight=True)`.
  * `src/models.py` : `MultiHeadMLP` (référence), `MultiHeadAutoencoderMLP` (encodeur + bottleneck `Linear → LayerNorm` + décodeur symétrique + 3 têtes).
  * `src/engine.py` : `set_seed`, `get_device`, `pretrain_autoencoder`, `fit_autoencoder_fold` (modes gelé, warm-up + fine-tuning différentiel, et conjoint `L_MaskedBCE + λ · L_MSE`), `compute_head_metrics`.
* **Librairies & fonctions locales :**
  * `sklearn.metrics` (`accuracy_score`, `f1_score`, `roc_auc_score`, `average_precision_score`, `balanced_accuracy_score`, `recall_score`), `plotly.graph_objects` / `make_subplots`.
  * Fonctions d'audit dans le notebook : `assign_clinical_group()`, `assign_er_pr_group()`, `evaluate_pr_subset()`.
* **Hyperparamètres communs (`AE_COMMON_CFG`) :**
  * **Architecture :** `encoder_dims=(256,)`, `bottleneck_dim=128` (ou `64`), `head_dims=(32,)`, `norm_type="layernorm"`, `activation="silu"`.
  * **Débruitage & régularisation :** `input_dropout=0.40`, `noise_std=0.10` (MSE calculée contre l'entrée propre), `hidden_dropout=0.35`, `batch_size=32`, `use_pos_weight=True`.
  * **Par régime (5-Fold CV) :**
    * *Pretrain `128D` :* `lr=1e-3`, `weight_decay=1e-2`, `max_epochs=100`, `patience=10`.
    * *`AE128_Frozen` :* `freeze_encoder=True`, `lr=1e-3`, `weight_decay=1e-2`, `max_epochs=80`, `patience=12`.
    * *`AE128_Warmup_FT` :* `warmup_epochs=7` (`warmup_lr=1e-3`), puis `lr=3e-4`, `encoder_lr=1e-4`, `weight_decay=3e-2`.
    * *`AE128_Joint_l0.1` & `AE64_Joint_l0.1` :* `recon_weight=0.1`, `lr=3e-4`, `weight_decay=3e-2`, early stopping sur `val_cls_loss` uniquement.

---

## Choix méthodologiques majeurs

1. **Pourquoi aligner la profondeur d'encodeur sur la baseline (`256 → 128`) ?**
   Le tronc du `Baseline_MLP` (`17 065 → 256 → 128`) projette déjà en `128D`. Aligner l'encodeur garantit que la différence vient uniquement des gradients de reconstruction (`MSE`) et non d'un changement d'architecture.
2. **Pourquoi monitorer l'early stopping uniquement sur `val_cls_loss` en mode `Joint` ?**
   La reconstruction joue le rôle de **régularisateur auxiliaire**, pas d'objectif clinique final. Monitorer la perte totale retarderait l'arrêt et laisserait les têtes de classification surapprendre.
3. **Pourquoi deux vues d'audit à 4 classes (`HR × HER2` et `ER × PR`) plutôt qu'une matrice `8 × 8` ?**
   Croiser les 3 récepteurs d'un coup crée des cellules quasi vides (`ER-/PR+` ne compte que `16` patientes). Séparer les deux axes reste lisible et expose l'audit conditionnel strict **`PR_IHC | ER_IHC = 1`**, seul moyen de prouver que la tête `PR` apprend un signal propre et ne recopie pas `ER`.

---

## Ce qu'on aurait pu faire différemment

* **Pré-entraînement sur données externes / non étiquetées :** le pré-entraînement non supervisé n'a vu que les `876` patientes d'entraînement par pli ; avec des milliers de transcriptomes externes (ex. METABRIC ou pan-cancer), `Frozen`/`Warmup_FT` pourraient mieux résister.
* **Reconstruction pondérée par gène :** la `MSE` uniforme favorise les axes à forte variance globale (`ER`/basal) au détriment d'amplicons localisés (`ERBB2`/`17q12`) ; une reconstruction pondérée ou un VAE / autoencodeur masqué plus ciblé aurait pu atténuer cet effet.
* **Joint après pré-entraînement :** on a testé `Joint` depuis zéro et `Warmup_FT` sans perte de reconstruction (`recon_weight=0.0`) ; maintenir un petit `recon_weight` pendant le fine-tuning aurait fait le pont entre les deux régimes.
* **Seuils calibrés dès la comparaison :** les matrices de la Section 05 reposent encore sur le seuil brut `0.50` malgré `pos_weight` (corrigé dans `04_calibration_and_tuning.ipynb`).

---

## Conclusions & Artefacts générés

* **Synthèse 5-Fold CV (`Mean ± Std` entre plis) :**

| Modèle | Macro ROC-AUC | Macro PR-AUC | Macro F1 | `HER2` PR-AUC | Recon R² | Acc 4 grp (`n=725`) | Macro F1 4 grp |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Baseline_MLP`** | `0.9210 ± 0.0126` | **`0.9095 ± 0.0132`** | `0.8622 ± 0.0195` | **`0.8132 ± 0.0352`** | `NaN` | `84.14%` | `0.7450` |
| **`AE128_Frozen`** | `0.9116 ± 0.0215` | `0.8853 ± 0.0280` | `0.8261 ± 0.0275` | `0.7426 ± 0.0857` | `0.5503` | `80.41%` | `0.7002` |
| **`AE128_Warmup_FT`** | `0.9130 ± 0.0240` | `0.8860 ± 0.0353` | `0.8364 ± 0.0229` | `0.7422 ± 0.0986` | `0.5496` | `81.79%` | `0.7098` |
| **`AE128_Joint_l0.1`** | **`0.9264 ± 0.0138`** | `0.9036 ± 0.0109` | **`0.8689 ± 0.0196`** | `0.8018 ± 0.0217` | `0.2861` | **`86.07%`** | **`0.7678`** |
| **`AE64_Joint_l0.1`** | `0.9224 ± 0.0130` | `0.9071 ± 0.0116` | `0.8607 ± 0.0101` | `0.8041 ± 0.0281` | `0.2583` | `84.97%` | `0.7477` |

* **Enseignement architectural central :**
  * **Le pré-entraînement non supervisé pur nuit à `HER2_Final` :** malgré une reconstruction solide (`R² = 55.0% ± 1.3%`) qui préserve `ER` (`0.977`) et `PR` (`0.936`), `Frozen` et `Warmup_FT` perdent `~7.1` points sur `HER2` avec une variance multipliée par `2.4×–2.8×` (effondrement sur Pli 1 et Pli 4 : `0.589–0.628`).
  * **L'entraînement conjoint (`λ = 0.1`) régularise sans sacrifier le signal :** `AE128_Joint_l0.1` et `AE64_Joint_l0.1` restent dans le bruit inter-plis de la baseline en `Macro PR-AUC` (`-0.0058 ± 0.0163` et `-0.0024 ± 0.0158`), suppriment l'effondrement sur `HER2` (`std = 0.0217` vs `0.0352`), et dominent en **décision clinique conjointe**.
* **Modèle retenu (`AE128_Joint_l0.1`) — points forts et goulets d'étranglement identifiés pour le `04` :**
  * **4 groupes cliniques (`n = 725`, seuil `0.5`) :** **`86.07%`** (`624/725`, `+14` patientes vs baseline), `Macro F1 = 0.7678` ; rappels `HR+/HER2-` `89.7%`, `TNBC` `89.3%`, `HR-/HER2+` `80.0%` (`90.0%` prédits `HER2+`), **`HR+/HER2+` `61.3%`** (`49/80`, dont `22` prédits `HR+/HER2-`).
  * **Axe hormonal `ER × PR` (`n = 1 039`, exactitude `82.5%`) & `PR_IHC` conditionnel :** sur `ER+` uniquement (`n = 804`), `PR_IHC` garde un **`ROC-AUC = 0.8015`** (signal spécifique confirmé), mais le seuil `0.5` ne retrouve que `44.7%` des `PR-` (`ER+/PR-` exact = **`21.1%`**, `26/123`). Cohérence biologique marquée face à `PAM50` : `Basal` = `100.0%` `ER-/PR-`, et `LumB` présente >`3×` plus de prédictions `ER+/PR-` (`13.4%`) que `LumA` (`4.1%`).
* **Fichiers exportés dans `results/` :**
  * `ae_mlp_fold_metrics.csv`, `ae_pretrain_fold_metrics.csv`.
  * `ae128_frozen_oof.csv`, `ae128_warmup_ft_oof.csv`, `ae128_joint_l0.1_oof.csv`, `ae64_joint_l0.1_oof.csv`.