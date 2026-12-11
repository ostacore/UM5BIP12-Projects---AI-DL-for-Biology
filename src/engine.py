"""
Training engine, masked multi-task loss, early stopping, and clinical evaluation
metrics for TCGA-BRCA multi-head receptor classification.
"""

import copy
import random
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader

from src.dataset import TARGET_COLS


def set_seed(seed: int = 42) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for reproducible folds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Select GPU when available, otherwise fall back to CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class MaskedMultiTaskBCELoss(nn.Module):
    """
    Per-head masked binary cross-entropy with logits.
    Normalizes each head independently by its count of observed labels in the batch
    so heads with higher missingness (e.g., HER2) keep equal gradient influence.
    """

    def __init__(
        self,
        pos_weight: Optional[torch.Tensor] = None,
        task_weights: Optional[Sequence[float]] = None,
    ) -> None:
        super().__init__()
        if pos_weight is not None:
            self.register_buffer("pos_weight", pos_weight.clone().detach().float())
        else:
            self.pos_weight = None

        if task_weights is not None:
            self.register_buffer("task_weights", torch.tensor(task_weights, dtype=torch.float32))
        else:
            self.task_weights = None

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        per_elem_loss = nn.functional.binary_cross_entropy_with_logits(
            logits,
            targets,
            pos_weight=self.pos_weight,
            reduction="none",
        )
        masked_loss = per_elem_loss * mask

        # Average strictly over observed labels per head
        head_counts = mask.sum(dim=0)
        valid_heads = head_counts > 0
        head_losses = masked_loss.sum(dim=0) / head_counts.clamp(min=1.0)

        if self.task_weights is not None:
            weights = self.task_weights * valid_heads.float()
            return (head_losses * weights).sum() / weights.sum().clamp(min=1e-8)

        return head_losses[valid_heads].mean()


def compute_head_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    mask: np.ndarray,
    target_cols: List[str] = TARGET_COLS,
    threshold: float = 0.5,
) -> Dict[str, object]:
    """Compute per-head and macro clinical metrics strictly on observed labels."""
    per_head: Dict[str, Dict[str, float]] = {}

    for idx, col in enumerate(target_cols):
        valid = mask[:, idx] > 0.5
        yt = y_true[valid, idx]
        yp = y_prob[valid, idx]
        y_pred = (yp >= threshold).astype(int)

        has_both_classes = len(np.unique(yt)) == 2
        per_head[col] = {
            "n_valid": int(valid.sum()),
            "roc_auc": float(roc_auc_score(yt, yp)) if has_both_classes else float("nan"),
            "pr_auc": float(average_precision_score(yt, yp)) if has_both_classes else float("nan"),
            "balanced_acc": float(balanced_accuracy_score(yt, y_pred)) if has_both_classes else float("nan"),
            "f1": float(f1_score(yt, y_pred, zero_division=0)),
        }

    macro = {
        metric: float(np.nanmean([per_head[col][metric] for col in target_cols]))
        for metric in ["roc_auc", "pr_auc", "balanced_acc", "f1"]
    }
    return {"per_head": per_head, "macro": macro}


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    grad_clip: Optional[float] = 1.0,
) -> float:
    """Run one training epoch and return sample-weighted average loss."""
    model.train()
    total_loss = 0.0
    total_samples = 0

    for x_batch, y_batch, mask_batch in loader:
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)
        mask_batch = mask_batch.to(device)

        optimizer.zero_grad()
        logits = model(x_batch)
        loss = criterion(logits, y_batch, mask_batch)
        loss.backward()

        if grad_clip is not None:
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)

        optimizer.step()

        batch_size = x_batch.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

    return total_loss / max(total_samples, 1)


@torch.no_grad()
def evaluate_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate model without gradients; return loss, probabilities, targets, and masks."""
    model.eval()
    total_loss = 0.0
    total_samples = 0

    all_probs, all_targets, all_masks = [], [], []

    for x_batch, y_batch, mask_batch in loader:
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)
        mask_batch = mask_batch.to(device)

        logits = model(x_batch)
        loss = criterion(logits, y_batch, mask_batch)
        probs = torch.sigmoid(logits)

        batch_size = x_batch.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

        all_probs.append(probs.cpu().numpy())
        all_targets.append(y_batch.cpu().numpy())
        all_masks.append(mask_batch.cpu().numpy())

    avg_loss = total_loss / max(total_samples, 1)
    return (
        avg_loss,
        np.vstack(all_probs),
        np.vstack(all_targets),
        np.vstack(all_masks),
    )


def fit_fold(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    pos_weight: Optional[torch.Tensor],
    device: torch.device,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    max_epochs: int = 60,
    patience: int = 10,
    task_weights: Optional[Sequence[float]] = None,
    grad_clip: Optional[float] = 1.0,
    use_scheduler: bool = True,
    target_cols: List[str] = TARGET_COLS,
) -> Dict[str, object]:
    """
    Train a multi-head model on one CV fold with early stopping on validation loss,
    restore the best checkpoint, and return history, predictions, and clinical metrics.
    """
    model = model.to(device)
    criterion = MaskedMultiTaskBCELoss(pos_weight=pos_weight, task_weights=task_weights).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=max(2, patience // 3)
        )
        if use_scheduler
        else None
    )

    history = {"train_loss": [], "val_loss": [], "val_macro_pr_auc": [], "val_macro_roc_auc": []}
    best_val_loss = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    epochs_no_improve = 0

    for epoch in range(1, max_epochs + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device, grad_clip=grad_clip)
        val_loss, val_probs, val_targets, val_masks = evaluate_epoch(model, val_loader, criterion, device)
        val_metrics = compute_head_metrics(val_targets, val_probs, val_masks, target_cols=target_cols)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_macro_pr_auc"].append(val_metrics["macro"]["pr_auc"])
        history["val_macro_roc_auc"].append(val_metrics["macro"]["roc_auc"])

        if scheduler is not None:
            scheduler.step(val_loss)

        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break

    # Restore best checkpoint and compute final validation predictions
    model.load_state_dict(best_state)
    best_val_loss, best_probs, best_targets, best_masks = evaluate_epoch(
        model, val_loader, criterion, device
    )
    best_metrics = compute_head_metrics(best_targets, best_probs, best_masks, target_cols=target_cols)

    return {
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "metrics": best_metrics,
        "history": history,
        "val_probs": best_probs,
        "val_targets": best_targets,
        "val_masks": best_masks,
        "best_state_dict": best_state,
    }