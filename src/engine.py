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

@torch.no_grad()
def evaluate_autoencoder_epoch(
    model: nn.Module,
    loader: DataLoader,
    cls_criterion: Optional[nn.Module],
    device: torch.device,
) -> Dict[str, object]:
    """
    Evaluate an autoencoder model without gradients.
    Computes streaming reconstruction MSE and global R^2; if `cls_criterion` is
    provided, also computes masked classification loss and predicted probabilities.
    """
    model.eval()
    sse = 0.0
    sum_x = 0.0
    sum_x2 = 0.0
    n_elems = 0

    cls_loss_sum = 0.0
    total_samples = 0
    all_probs, all_targets, all_masks = [], [], []

    for x_batch, y_batch, mask_batch in loader:
        x_batch = x_batch.to(device)
        z = model.encode(x_batch, corrupt=False)
        recon = model.decode(z)

        diff = recon - x_batch
        sse += float((diff * diff).sum().item())
        sum_x += float(x_batch.sum().item())
        sum_x2 += float((x_batch * x_batch).sum().item())
        n_elems += x_batch.numel()

        if cls_criterion is not None:
            y_batch = y_batch.to(device)
            mask_batch = mask_batch.to(device)
            logits = model.classify(z)
            cls_loss = cls_criterion(logits, y_batch, mask_batch)
            probs = torch.sigmoid(logits)

            batch_size = x_batch.size(0)
            cls_loss_sum += cls_loss.item() * batch_size
            total_samples += batch_size

            all_probs.append(probs.cpu().numpy())
            all_targets.append(y_batch.cpu().numpy())
            all_masks.append(mask_batch.cpu().numpy())

    recon_mse = sse / max(n_elems, 1)
    mean_x = sum_x / max(n_elems, 1)
    sst = sum_x2 - n_elems * (mean_x ** 2)
    recon_r2 = 1.0 - (sse / max(sst, 1e-8))

    out: Dict[str, object] = {"recon_mse": recon_mse, "recon_r2": recon_r2}
    if cls_criterion is not None:
        out["cls_loss"] = cls_loss_sum / max(total_samples, 1)
        out["probs"] = np.vstack(all_probs)
        out["targets"] = np.vstack(all_targets)
        out["masks"] = np.vstack(all_masks)
    return out


def pretrain_autoencoder(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    max_epochs: int = 80,
    patience: int = 10,
    grad_clip: Optional[float] = 1.0,
    use_scheduler: bool = True,
) -> Dict[str, object]:
    """
    Phase 1 unsupervised pretraining of the denoising autoencoder (encoder + decoder)
    using MSE reconstruction loss against clean expression inputs.
    """
    model = model.to(device)
    model.set_encoder_trainable(True)

    ae_params = (
        list(model.encoder_trunk.parameters())
        + list(model.bottleneck.parameters())
        + list(model.decoder_trunk.parameters())
        + list(model.decoder_out.parameters())
    )
    optimizer = torch.optim.AdamW(ae_params, lr=lr, weight_decay=weight_decay)
    mse_criterion = nn.MSELoss()
    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=max(2, patience // 3)
        )
        if use_scheduler
        else None
    )

    history = {"train_mse": [], "val_mse": [], "val_r2": []}
    best_val_mse = float("inf")
    best_val_r2 = float("-inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    epochs_no_improve = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        train_mse_sum = 0.0
        train_samples = 0

        for x_batch, _, _ in train_loader:
            x_batch = x_batch.to(device)
            optimizer.zero_grad()
            z = model.encode(x_batch, corrupt=True)
            recon = model.decode(z)
            loss = mse_criterion(recon, x_batch)
            loss.backward()

            if grad_clip is not None:
                nn.utils.clip_grad_norm_(ae_params, max_norm=grad_clip)
            optimizer.step()

            batch_size = x_batch.size(0)
            train_mse_sum += loss.item() * batch_size
            train_samples += batch_size

        train_mse = train_mse_sum / max(train_samples, 1)
        val_eval = evaluate_autoencoder_epoch(model, val_loader, cls_criterion=None, device=device)
        val_mse = float(val_eval["recon_mse"])
        val_r2 = float(val_eval["recon_r2"])

        history["train_mse"].append(train_mse)
        history["val_mse"].append(val_mse)
        history["val_r2"].append(val_r2)

        if scheduler is not None:
            scheduler.step(val_mse)

        if val_mse < best_val_mse - 1e-4:
            best_val_mse = val_mse
            best_val_r2 = val_r2
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break

    model.load_state_dict(best_state)
    return {
        "best_epoch": best_epoch,
        "best_val_mse": best_val_mse,
        "best_val_r2": best_val_r2,
        "history": history,
        "best_state_dict": best_state,
    }


def fit_autoencoder_fold(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    pos_weight: Optional[torch.Tensor],
    device: torch.device,
    freeze_encoder: bool = False,
    recon_weight: float = 0.0,
    lr: float = 3e-4,
    encoder_lr: Optional[float] = None,
    weight_decay: float = 3e-2,
    max_epochs: int = 80,
    patience: int = 12,
    warmup_epochs: int = 0,
    warmup_lr: float = 1e-3,
    task_weights: Optional[Sequence[float]] = None,
    grad_clip: Optional[float] = 1.0,
    use_scheduler: bool = True,
    target_cols: List[str] = TARGET_COLS,
) -> Dict[str, object]:
    """
    Train the multi-head classifier on top of an Autoencoder bottleneck:
      - Frozen probe          : freeze_encoder=True, recon_weight=0.0
      - Warm-up + fine-tuning : freeze_encoder=False, warmup_epochs>0, encoder_lr<lr
      - Joint semi-supervised : freeze_encoder=False, recon_weight>0.0
    Early stopping monitors `val_cls_loss`.
    """
    if freeze_encoder and recon_weight > 0.0:
        raise ValueError("Cannot use recon_weight > 0 when the encoder is frozen.")

    model = model.to(device)
    cls_criterion = MaskedMultiTaskBCELoss(pos_weight=pos_weight, task_weights=task_weights).to(device)
    mse_criterion = nn.MSELoss()

    best_val_loss = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())

    if warmup_epochs > 0 and not freeze_encoder:
        model.set_encoder_trainable(False)
        warmup_opt = torch.optim.AdamW(model.heads.parameters(), lr=warmup_lr, weight_decay=weight_decay)
        for _ in range(warmup_epochs):
            model.encoder_trunk.eval()
            model.bottleneck.eval()
            model.decoder_trunk.eval()
            model.decoder_out.eval()
            model.heads.train()
            for x_batch, y_batch, mask_batch in train_loader:
                x_batch = x_batch.to(device)
                y_batch = y_batch.to(device)
                mask_batch = mask_batch.to(device)
                warmup_opt.zero_grad()
                with torch.no_grad():
                    z = model.encode(x_batch, corrupt=False)
                loss = cls_criterion(model.classify(z), y_batch, mask_batch)
                loss.backward()
                if grad_clip is not None:
                    nn.utils.clip_grad_norm_(model.heads.parameters(), max_norm=grad_clip)
                warmup_opt.step()

        warmup_eval = evaluate_autoencoder_epoch(model, val_loader, cls_criterion=cls_criterion, device=device)
        best_val_loss = float(warmup_eval["cls_loss"])
        best_state = copy.deepcopy(model.state_dict())

    model.set_encoder_trainable(not freeze_encoder)

    enc_lr = lr if encoder_lr is None else encoder_lr
    param_groups = [{"params": list(model.heads.parameters()), "lr": lr}]
    active_params = list(model.heads.parameters())

    if not freeze_encoder:
        enc_params = list(model.encoder_trunk.parameters()) + list(model.bottleneck.parameters())
        param_groups.append({"params": enc_params, "lr": enc_lr})
        active_params.extend(enc_params)

    if recon_weight > 0.0:
        dec_params = list(model.decoder_trunk.parameters()) + list(model.decoder_out.parameters())
        param_groups.append({"params": dec_params, "lr": enc_lr})
        active_params.extend(dec_params)

    optimizer = torch.optim.AdamW(param_groups, weight_decay=weight_decay)
    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=max(2, patience // 3)
        )
        if use_scheduler
        else None
    )

    history = {
        "train_cls_loss": [],
        "train_recon_mse": [],
        "val_cls_loss": [],
        "val_recon_mse": [],
        "val_recon_r2": [],
        "val_macro_roc_auc": [],
        "val_macro_pr_auc": [],
    }
    epochs_no_improve = 0

    for epoch in range(1, max_epochs + 1):
        if freeze_encoder:
            model.encoder_trunk.eval()
            model.bottleneck.eval()
            model.decoder_trunk.eval()
            model.decoder_out.eval()
            model.heads.train()
        else:
            model.train()

        train_cls_sum = 0.0
        train_mse_sum = 0.0
        train_samples = 0

        for x_batch, y_batch, mask_batch in train_loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)
            mask_batch = mask_batch.to(device)

            optimizer.zero_grad()

            if freeze_encoder:
                with torch.no_grad():
                    z = model.encode(x_batch, corrupt=False)
                logits = model.classify(z)
                cls_loss = cls_criterion(logits, y_batch, mask_batch)
                recon_loss_val = 0.0
                loss = cls_loss
            elif recon_weight > 0.0:
                logits, recon = model(x_batch)
                cls_loss = cls_criterion(logits, y_batch, mask_batch)
                recon_loss = mse_criterion(recon, x_batch)
                recon_loss_val = recon_loss.item()
                loss = cls_loss + recon_weight * recon_loss
            else:
                z = model.encode(x_batch, corrupt=True)
                logits = model.classify(z)
                cls_loss = cls_criterion(logits, y_batch, mask_batch)
                recon_loss_val = 0.0
                loss = cls_loss

            loss.backward()
            if grad_clip is not None:
                nn.utils.clip_grad_norm_(active_params, max_norm=grad_clip)
            optimizer.step()

            batch_size = x_batch.size(0)
            train_cls_sum += cls_loss.item() * batch_size
            train_mse_sum += recon_loss_val * batch_size
            train_samples += batch_size

        val_eval = evaluate_autoencoder_epoch(model, val_loader, cls_criterion=cls_criterion, device=device)
        val_cls_loss = float(val_eval["cls_loss"])
        val_metrics = compute_head_metrics(
            val_eval["targets"], val_eval["probs"], val_eval["masks"], target_cols=target_cols
        )

        history["train_cls_loss"].append(train_cls_sum / max(train_samples, 1))
        history["train_recon_mse"].append(train_mse_sum / max(train_samples, 1))
        history["val_cls_loss"].append(val_cls_loss)
        history["val_recon_mse"].append(float(val_eval["recon_mse"]))
        history["val_recon_r2"].append(float(val_eval["recon_r2"]))
        history["val_macro_roc_auc"].append(val_metrics["macro"]["roc_auc"])
        history["val_macro_pr_auc"].append(val_metrics["macro"]["pr_auc"])

        if scheduler is not None:
            scheduler.step(val_cls_loss)

        if val_cls_loss < best_val_loss - 1e-4:
            best_val_loss = val_cls_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break

    model.load_state_dict(best_state)
    final_eval = evaluate_autoencoder_epoch(model, val_loader, cls_criterion=cls_criterion, device=device)
    final_metrics = compute_head_metrics(
        final_eval["targets"], final_eval["probs"], final_eval["masks"], target_cols=target_cols
    )

    return {
        "best_epoch": best_epoch,
        "best_val_loss": float(final_eval["cls_loss"]),
        "best_val_recon_mse": float(final_eval["recon_mse"]),
        "best_val_recon_r2": float(final_eval["recon_r2"]),
        "metrics": final_metrics,
        "history": history,
        "val_probs": final_eval["probs"],
        "val_targets": final_eval["targets"],
        "val_masks": final_eval["masks"],
        "best_state_dict": best_state,
    }