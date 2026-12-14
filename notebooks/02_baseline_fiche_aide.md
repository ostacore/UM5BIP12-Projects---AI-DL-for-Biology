# 02 — Baseline Multi-Head MLP (`02_baseline_multihead_mlp.ipynb`)

> **Objectif :** Établir une référence supervisée solide, reproductible et sans fuite de données sur 5 plis stratifiés, en prédisant conjointement **`ER_IHC`**, **`PR_IHC`** et **`HER2_Final`** à partir de l'ensemble du transcriptome actif — avant d'évaluer l'apport d'un autoencodeur (`03`).

---

## Pipeline en un coup d'œil

```text
data/processed/ (59 427 gènes × 1 095 patientes)
   ├─► Stratified 5-Fold conjoint (ER × PR × HER2) ────────► 876 train / 219 val par pli
   ├─► Préprocessing IN-FOLD (train uniquement)
   │     ├─ Filtre prévalence (> 1.0 dans >= 20% train) ──► ~17 065 gènes actifs (zéro HVG arbitraire)
   │     └─ StandardScaler (z-score) + pos_weight inverses
   ├─► Calibration régularisation sur Pli 0 (4 configs) ──► Modèle verrouillé (lr=3e-4, drop=0.40/0.35)
   ├─► CV 5 plis : MultiHeadMLP (256 -> 128 -> 3×[32->1]) ► MaskedMultiTaskBCELoss + Early Stopping
   └─► Audit clinique (4 groupes, n=725) & PAM50 (n=1095) ► results/baseline_mlp_*.csv
```

---

## Ce qui a été fait & Pourquoi

| Étape | Action réalisée | Pourquoi (enjeu méthodo) |
| :--- | :--- | :--- |
| **1. Split & vérif. Pli 0** | Découpage en 5 plis stratifiés sur le triplet joint `ER × PR × HER2` (profils `< 5` patients regroupés en `RARE_PROFILE`). Filtrage de prévalence et z-score calculés *in-fold*. | Garantir des proportions identiques de positifs, négatifs **et manquants** (`30.2%` sur `HER2`) dans chaque pli, avec zéro *data leakage*. |
| **2. Calibration `p >> n`** | Comparaison de 4 régimes (capacité, *dropout*, `lr`, `weight_decay`) sur le Pli 0 uniquement. | Avec `~17 063` gènes pour `876` patientes, un `lr` trop fort (`1e-3`) surapprend dès l'époque 3 ; une régularisation excessive (`128 → 64`, `drop=0.50`) dégrade `PR` (`0.8382`) et `HER2` (`0.827`). |
| **3. Benchmark 5-Fold CV** | Entraînement de la config verrouillée (`2_mod_reg_lr3e-4`) sur les 5 plis (`seed = 42 + fold`), calcul des moyennes ± std par pli et des métriques hors-pli empilées (`OOF`). | Obtenir une référence fiable de performance et de variance inter-plis avant toute complexification architecturale. |
| **4. Audit clinique & PAM50** | Conversion des prédictions `OOF` (seuil `0.5`) en 4 groupes thérapeutiques (`HR+/HER2-`, `HR+/HER2+`, `HR-/HER2+`, `TNBC`), matrice de confusion (`n = 725`), croisement avec `PAM50_audit` (`n = 1 095`) et focus sur les `331` tumeurs sans label `HER2`. | Traduire les métriques statistiques par tête en **décision clinique conjointe** et vérifier la cohérence biologique sur les patientes dépourvues de label `HER2`. |

---

## Outils, Scripts & Paramètres clés

* **Scripts `src/` appelés :**
  * `src/dataset.py` : `TARGET_COLS`, `load_processed_data`, `get_cv_splits(n_splits=5, random_state=42)`, `prepare_fold_data(batch_size=32, use_pos_weight=True)`.
  * `src/models.py` : `MultiHeadMLP` (tronc partagé `Linear → LayerNorm → SiLU → Dropout` + 3 têtes indépendantes).
  * `src/engine.py` : `set_seed`, `get_device`, `fit_fold` (intègre `MaskedMultiTaskBCELoss`, optimiseur `AdamW`, *early stopping*), `compute_head_metrics`.
* **Librairies & fonctions locales :**
  * `sklearn.metrics` (`accuracy_score`, `f1_score`), `plotly.graph_objects` / `make_subplots`, `assign_clinical_group()` (définie en Section 04).
* **Hyperparamètres verrouillés (`BASELINE_CFG`) :**
  * **Architecture :** `shared_dims=(256, 128)`, `head_dims=(32,)`, `norm_type="layernorm"`, `activation="silu"`, `n_heads=3`.
  * **Régularisation :** `input_dropout=0.40`, `hidden_dropout=0.35`, `weight_decay=3e-2`.
  * **Entraînement :** `lr=3e-4`, `batch_size=32`, `max_epochs=80`, `patience=12`, `use_pos_weight=True` (`ER ≈ 0.30`, `PR ≈ 0.49`, `HER2 ≈ 5.71`).

---

## Choix méthodologiques majeurs

1. **Pourquoi garder tout le transcriptome actif (`~17 065` gènes) sans sélection HVG ?**
   Un filtre HVG non supervisé favorise les grands axes de variance (`ER`/basal) et risque d'écarter des signaux localisés comme l'amplicon `ERBB2` (`HER2`). Le `input_dropout=0.40` + `weight_decay` régularise directement la première couche.
2. **Pourquoi `MaskedMultiTaskBCELoss` + `pos_weight` ?**
   Le masquage par tête évite de jeter les `331` patientes sans statut `HER2_Final` (elles continuent d'entraîner le tronc partagé et les têtes `ER`/`PR`). Les `pos_weight` compensent la polarité inversée entre `ER`/`PR` (majoritaires positifs) et `HER2` (`14.9%` positifs).
3. **Pourquoi ne pas tuner davantage ici ?**
   Le notebook vise une **baseline propre**, pas un tuning exhaustif : optimiser finement les hyperparamètres est reporté après la comparaison architecturale (`03`) pour éviter de biaiser la confrontation MLP vs Autoencodeur.

---

## Ce qu'on aurait pu faire différemment

* **Validation imbriquée pour le choix des 4 configs :** la sélection de `2_mod_reg_lr3e-4` s'est faite sur le Pli 0 uniquement (léger biais optimiste sur le Pli 0, mais sans fuite sur les Plis 1–4).
* **Audit dédié de `PR_IHC` :** regrouper `HR+ = ER+ ou PR+` dans la matrice `4 × 4` masque les erreurs de `PR_IHC` chez les patientes `ER+` (point corrigé dans la Section 05 du notebook `03`).
* **Seuil et calibration :** la concordance clinique utilise un seuil brut à `0.50` malgré les `pos_weight` asymétriques (traité dans `04_calibration_and_tuning.ipynb`).
* **Baseline linéaire dès l'étape 2 :** une Régression Logistique L2 aurait pu servir de repère *baseline 0* avant le premier réseau de neurones (ajoutée en `04`).

---

## Conclusions & Artefacts générés

* **Performances 5-Fold CV (`Mean ± Std`, arrêt entre époques `3` et `7`, `val_loss = 0.3281–0.3580`) :**

| Tête | `n` valides | ROC-AUC | PR-AUC | Balanced Acc | F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`ER_IHC`** | 1 044 | `0.9475 ± 0.0191` | `0.9725 ± 0.0193` | `0.9246 ± 0.0181` | `0.9483 ± 0.0100` |
| **`PR_IHC`** | 1 041 | `0.9093 ± 0.0177` | `0.9426 ± 0.0155` | `0.8326 ± 0.0079` | `0.8914 ± 0.0108` |
| **`HER2_Final`** | 764 | `0.9062 ± 0.0294` | `0.8132 ± 0.0352` | `0.8712 ± 0.0104` | `0.7470 ± 0.0626` |
| **Macro** | — | **`0.9210`** | **`0.9095`** | `0.8761` | `0.8622` |

* **Signal de calibration détecté sur `HER2_Final` :** la PR-AUC empilée (`OOF`) passe à `0.7613` (vs `0.8132` en moyenne par pli) à `Balanced Acc` identique (`0.8712`) → décalage d'échelle des probabilités entre plis.
* **Concordance clinique (`n = 725`, seuil `0.5`) :** Exactitude exacte 4 groupes = **`84.1%`**, Macro F1 = **`0.7450`**. Rappels solides sur `HR-/HER2+` (`90.0%`), `TNBC` (`89.3%`) et `HR+/HER2-` (`86.8%`), mais goulet d'étranglement sur **`HR+/HER2+` (`57.5%`, `46/80`)** (erreurs quasi exclusivement sur un seul axe : `23.8%` `HR+/HER2-`, `17.5%` `HR-/HER2+`).
* **Cohérence `PAM50` (`n = 1 095`, hors entraînement) :** `98.9%` des `Basal` prédits `TNBC`, `91.3%` des `LumA` en `HR+/HER2-`, `85.4%` des `Her2` en `HER2+` ; sur les `331` patientes sans `HER2`, `60/60` (`100%`) des `Basal` vont en `TNBC` et `15/19` (`78.9%`) des `Her2` en `HER2+`.
* **Fichiers exportés dans `results/` :**
  * `baseline_mlp_fold_metrics.csv` (métriques par pli et par tête).
  * `baseline_mlp_oof.csv` (vérités terrain, probabilités `OOF` et `PAM50_audit` sur les `1 095` tumeurs).