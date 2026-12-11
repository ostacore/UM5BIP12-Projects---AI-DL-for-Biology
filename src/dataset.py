"""
Data loading, leakage-free stratified cross-validation, in-fold preprocessing,
and masked multi-task PyTorch Dataset utilities for TCGA-BRCA transcriptomics.
"""

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

TARGET_COLS: List[str] = ["ER_IHC", "PR_IHC", "HER2_Final"]


def load_processed_data(
    processed_dir: str | Path = "../data/processed",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load the normalized primary-tumor expression matrix and clinical target table."""
    processed_path = Path(processed_dir)
    expr_df = pd.read_pickle(processed_path / "expr_primary_log2cpm.pkl")
    targets_df = pd.read_csv(processed_path / "targets_clinical.csv", index_col="sample")

    if not (expr_df.columns == targets_df.index).all():
        raise ValueError("Sample barcodes in expression matrix and targets table do not match.")

    return expr_df, targets_df


def build_stratification_labels(
    targets_df: pd.DataFrame,
    target_cols: List[str] = TARGET_COLS,
    min_count: int = 5,
) -> np.ndarray:
    """
    Build a composite stratification key across (ER, PR, HER2), encoding missing or
    ambiguous labels as 'M' and pooling rare profiles (< min_count) so StratifiedKFold
    preserves class and missingness proportions across every fold.
    """
    encoded_cols = [
        targets_df[col].map({0.0: "0", 1.0: "1"}).fillna("M")
        for col in target_cols
    ]
    composite = encoded_cols[0]
    for col_series in encoded_cols[1:]:
        composite = composite + "_" + col_series

    counts = composite.value_counts()
    rare_labels = counts[counts < min_count].index
    strat_labels = composite.where(~composite.isin(rare_labels), other="RARE_PROFILE")
    return strat_labels.to_numpy()


def get_cv_splits(
    targets_df: pd.DataFrame,
    n_splits: int = 5,
    random_state: int = 42,
    target_cols: List[str] = TARGET_COLS,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Generate reproducible stratified K-fold train/validation index splits."""
    strat_labels = build_stratification_labels(
        targets_df, target_cols=target_cols, min_count=n_splits
    )
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    dummy_x = np.zeros(len(targets_df))
    return list(skf.split(dummy_x, strat_labels))


class MultiTaskTranscriptomicsDataset(Dataset):
    """
    PyTorch Dataset yielding (features, targets, observation_mask) per patient.
    NaN labels are replaced by 0.0 in `y` after constructing `mask` to prevent
    IEEE-754 `NaN * 0.0 = NaN` propagation in masked loss functions.
    """

    def __init__(self, x_array: np.ndarray, y_raw: np.ndarray) -> None:
        self.x = torch.tensor(x_array, dtype=torch.float32)
        valid_mask = ~np.isnan(y_raw)
        self.mask = torch.tensor(valid_mask, dtype=torch.float32)
        y_filled = np.where(valid_mask, y_raw, 0.0)
        self.y = torch.tensor(y_filled, dtype=torch.float32)

    def __len__(self) -> int:
        return self.x.shape[0]

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.x[idx], self.y[idx], self.mask[idx]


def compute_pos_weights(y_train_raw: np.ndarray) -> torch.Tensor:
    """
    Compute per-head positive class weights (n_neg / n_pos) strictly over observed
    training labels to compensate for asymmetric class imbalances across receptors.
    """
    weights = []
    for col_idx in range(y_train_raw.shape[1]):
        col_vals = y_train_raw[:, col_idx]
        valid_vals = col_vals[~np.isnan(col_vals)]
        n_pos = np.sum(valid_vals == 1.0)
        n_neg = np.sum(valid_vals == 0.0)
        weights.append(float(n_neg / max(n_pos, 1)))
    return torch.tensor(weights, dtype=torch.float32)


def prepare_fold_data(
    expr_df: pd.DataFrame,
    targets_df: pd.DataFrame,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    target_cols: List[str] = TARGET_COLS,
    min_expr: float = 1.0,
    min_sample_frac: float = 0.20,
    batch_size: int = 32,
    use_pos_weight: bool = True,
) -> Dict[str, object]:
    """
    Fit prevalence gene filtering and z-score standardization strictly on the training
    fold, then build PyTorch DataLoaders and fold metadata without data leakage.
    """
    x_train_genes = expr_df.iloc[:, train_idx]
    x_val_genes = expr_df.iloc[:, val_idx]

    # Retain active transcriptome strictly from training prevalence (no HVG cutoff)
    expressed_mask = (x_train_genes > min_expr).mean(axis=1) >= min_sample_frac
    selected_genes = expr_df.index[expressed_mask].tolist()

    x_train_raw = x_train_genes.loc[selected_genes].T.to_numpy(dtype=np.float32)
    x_val_raw = x_val_genes.loc[selected_genes].T.to_numpy(dtype=np.float32)

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train_raw)
    x_val_scaled = scaler.transform(x_val_raw)

    y_train_raw = targets_df.iloc[train_idx][target_cols].to_numpy(dtype=np.float32)
    y_val_raw = targets_df.iloc[val_idx][target_cols].to_numpy(dtype=np.float32)

    train_dataset = MultiTaskTranscriptomicsDataset(x_train_scaled, y_train_raw)
    val_dataset = MultiTaskTranscriptomicsDataset(x_val_scaled, y_val_raw)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    pos_weight = (
        compute_pos_weights(y_train_raw)
        if use_pos_weight
        else torch.ones(len(target_cols), dtype=torch.float32)
    )

    return {
        "train_loader": train_loader,
        "val_loader": val_loader,
        "train_dataset": train_dataset,
        "val_dataset": val_dataset,
        "n_features": len(selected_genes),
        "selected_genes": selected_genes,
        "scaler": scaler,
        "pos_weight": pos_weight,
        "val_samples": targets_df.index[val_idx].tolist(),
    }