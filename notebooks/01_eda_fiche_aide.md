# 01 — EDA, Contrôle Qualité & Préparation de la Cohorte (`01_eda.ipynb`)

> **Objectif :** Auditer les données brutes TCGA-BRCA (RNA-seq, clinique, survie), éliminer les biais techniques et doublons, sélectionner des cibles cliniques non circulaires, et exporter une matrice propre sans aucune fuite de données (*leakage*) pour les modèles suivants.

---

## Pipeline en un coup d'œil

```text
Raw RNA-seq (60 661 ENSG × 1 226)
   ├─► Mapping GENCODE v36 + somme linéaire des doublons ──► 59 427 gènes uniques × 1 226
   ├─► Filtre tumeurs primaires (-01 uniquement) ──────────► 59 427 × 1 106
   ├─► Normalisation profondeur : log2(CPM + 1) ───────────► 1 000 000 reads / patiente
   ├─► Déduplication flacons secondaires (-01B/-01C) ──────► 1 095 patientes uniques (1:1)
   └─► Jointure UCSC Xena (IHC + PAM50) & export float32 ──► data/processed/
```

---

## Ce qui a été fait & Pourquoi

| Étape | Action réalisée | Pourquoi (enjeu méthodo) |
| :--- | :--- | :--- |
| **1. Mapping génique** | `ENSG` → `HGNC` (GENCODE v36) ; retour en comptes bruts (`2^x - 1`), somme des `1 233` loci dupliqués (`110` gènes, incl. `_PAR_Y`), puis retour en `log2(sum + 1)`. | Additionner directement des valeurs en `log2` fausserait mathématiquement les comptes de reads. |
| **2. Filtre tissulaire** | Conservation stricte des tumeurs primaires (`-01`, `n = 1 106`), retrait des tissus normaux (`-11`) et métastases (`-06`). | Éviter de mélanger des tissus biologiquement hétérogènes et de biaiser la normalisation. |
| **3. Normalisation CPM** | Passage en `log2(CPM + 1)` calculé sur **tous les `59 427` gènes** avant tout filtrage. | La profondeur de séquençage varie d'un facteur **`5.93×`** (`19.2M` à `114.0M` reads, médiane `57.6M`). Filtrer avant CPM fausserait la taille de librairie. |
| **4. Audit PCA & Biais** | Filtre de prévalence + Top `2 000` HVG (**uniquement pour la PCA exploratoire**), `StandardScaler`, PCA 20 composantes + loadings + coloration par profondeur et hôpital (`TSS`). | Vérifier que la variance dominante est biologique et non technique (profondeur ou effet centre). |
| **5. Déduplication** | Retrait des `11` flacons secondaires (`10 × -01B`, `1 × -01C`, tous issus du centre `TCGA-A7`) pour ne garder que `-01A`. | Éviter les artefacts FFPE (`r = 0.898–0.943` vs `-01A`) et toute fuite patient entre *train* et *val*. |
| **6. Cibles externes** | Nettoyage des sentinelles GDC → `NaN` ; jointure sur code-barres 15 car. des tables UCSC Xena (Pan-Cancer `PAM50` + Legacy `IHC`). | La table GDC ne contient que le stade/histologie. L'IHC fournit une vérité terrain **protéique**, orthogonale au RNA-seq. |
| **7. Export propre** | Export de la matrice complète (`59 427 × 1 095`, `float32`) **sans sélection HVG figée** + table des cibles binarisées. | Le filtrage de prévalence et le z-score seront ajustés *in-fold* dans `src/dataset.py` (zéro *leakage*). |

---

## Outils, Scripts & Paramètres clés

* **Scripts `src/` appelés :** Aucun (notebook autonome en amont du pipeline `src/`).
* **Librairies & fonctions principales :**
  * `pandas` (`read_csv`, `groupby`, `reindex`, `to_pickle`), `numpy` (`power`, `log2`), `re` (nettoyage regex des sentinelles manquantes).
  * `scipy.stats.gaussian_kde` (densités pré/post CPM sur 30 tumeurs dont min/max profondeur).
  * `sklearn.preprocessing.StandardScaler`, `sklearn.decomposition.PCA(n_components=20, random_state=42)`.
  * `plotly.graph_objects` / `make_subplots` (boxplots, KDE, mean-variance, scree plot, PCA, loadings).
* **Paramètres & seuils retenus :**
  * Filtre d'expression exploratoire : `log2(CPM + 1) > 1` dans `≥ 20%` des tumeurs.
  * HVG exploratoires (PCA uniquement) : `top_n = 2 000` gènes par variance.
  * Encodage binaire des cibles : `{"Positive": 1.0, "Negative": 0.0}` ; `Equivocal` / `Indeterminate` mappés à `NaN` (ignorés par la perte masquée).
  * Reproductibilité : `seed = 42` (`np.random.default_rng(42)` et `PCA`).

---

## Choix méthodologiques majeurs

1. **Pourquoi `ER_IHC`, `PR_IHC`, `HER2_Final` (et pas `PAM50` comme cible) ?**
   `PAM50` est défini par une signature de 50 ARNm : le prédire depuis le RNA-seq serait en partie circulaire. Les statuts IHC/FISH sont mesurés indépendamment sur lames histologiques ; `PAM50_audit` (`100%` complet) est gardé **strictement hors entraînement** pour l'audit biologique *a posteriori*.
2. **Pourquoi la survie (`OS`, `OS.time`) a été écartée ?**
   `201` décès pour `1 095` patientes, forte censure à droite (`OS = 0`). Une régression sur `OS.time` ou une classification binaire sur `OS` sont statistiquement invalides ; cela imposerait un modèle de Cox + C-index.
3. **Pourquoi aucun ajustement de batch (`ComBat`) ?**
   Les 6 plus gros hôpitaux (`BH`, `A2`, `E2`, `A8`, `D8`, `AR` = `51.9%` de la cohorte) se mélangent uniformément dans l'espace PCA. Appliquer ComBat risquerait d'écraser du signal biologique réel.

---

## Ce qu'on aurait pu faire différemment

* **Normalisation ARN :** Utiliser **TMM** (*edgeR*) ou **DESeq2 (median-of-ratios / VST)** plutôt que `log2(CPM + 1)` pour mieux compenser les biais de composition (quand quelques transcrits très abondants accaparent une part de la librairie).
* **Doublons `_PAR_Y` :** Supprimer directement les entrées pseudo-autosomiques `_PAR_Y` avant mapping plutôt que de sommer tous les loci dupliqués.
* **Audit d'effet centre (`TSS`) :** Compléter la vérification visuelle `PC1 × PC2` par un test quantitatif sur `PC1–PC10` (ANOVA / score de silhouette / kBET par `TSS`).
* **Statuts `HER2` équivoques :** Modéliser `HER2` en classification ordinale/3 classes au lieu de masquer `Equivocal` / `Indeterminate` en `NaN`.

---

## Conclusions & Artefacts générés

* **Biais techniques maîtrisés :** Corrélation résiduelle profondeur vs PCA négligeable (**`r = 0.014`** sur PC1, **`r = -0.027`** sur PC2) ; aucun cluster lié aux hôpitaux (`TSS`).
* **Structure biologique confirmée (`n = 1 095`) :**
  * **PC1 (`15.3%`) :** Axe **Luminal/ER+** (`ESR1`, `FOXA1`, `XBP1`, `AGR3`) vs **Basal-like** (`FOXC1`, `BCL11A`, `VGLL1`).
  * **PC2 (`8.6%`) :** Axe **Stroma/MEC** (`MFAP4`, `CCDC80`, `COL14A1`) vs **Prolifération** (`BIRC5`, `UBE2C`, `TPX2`, `AURKB`, `FOXM1`).
  * `ER_IHC` (`95.5%` brut) et `PR_IHC` (`95.4%`) s'alignent fortement sur PC1 ; `HER2_Final` (`70.7%` brut, ~`30%` de manquants après masquage des équivoques) n'est pas séparé par les axes globaux → justifie une approche supervisée multi-tête sur l'ensemble du transcriptome actif.
* **Fichiers exportés dans `data/processed/` :**
  * `expr_primary_log2cpm.pkl` : `(59 427 × 1 095)`, `float32`.
  * `targets_clinical.csv` : `(1 095 × 7)` (`submitter_id`, `tss`, `lib_size_millions`, `ER_IHC`, `PR_IHC`, `HER2_Final`, `PAM50_audit`).