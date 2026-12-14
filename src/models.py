"""
Modular neural network architectures for multi-task breast cancer receptor
classification (ER_IHC, PR_IHC, HER2_Final) from transcriptomic profiles.
"""

import torch
import torch.nn as nn

from typing import Optional, Sequence, Tuple


def _build_activation(name: str) -> nn.Module:
    activations = {
        "relu": nn.ReLU,
        "silu": nn.SiLU,
        "gelu": nn.GELU,
    }
    key = name.lower()
    if key not in activations:
        raise ValueError(f"Unsupported activation '{name}'. Choose from {list(activations)}.")
    return activations[key]()


def _build_norm(norm_type: str, dim: int) -> nn.Module:
    key = norm_type.lower()
    if key == "layernorm":
        return nn.LayerNorm(dim)
    if key == "batchnorm":
        return nn.BatchNorm1d(dim)
    if key == "none":
        return nn.Identity()
    raise ValueError(f"Unsupported norm_type '{norm_type}'. Choose from 'layernorm', 'batchnorm', 'none'.")


def _build_mlp_blocks(
    in_dim: int,
    hidden_dims: Sequence[int],
    dropout: float,
    norm_type: str,
    activation: str,
) -> tuple[nn.Sequential, int]:
    """Build a configurable stack of Linear -> Norm -> Activation -> Dropout blocks."""
    layers = []
    current_dim = in_dim
    for h_dim in hidden_dims:
        layers.append(nn.Linear(current_dim, h_dim))
        layers.append(_build_norm(norm_type, h_dim))
        layers.append(_build_activation(activation))
        if dropout > 0.0:
            layers.append(nn.Dropout(dropout))
        current_dim = h_dim
    return nn.Sequential(*layers), current_dim


class MultiHeadMLP(nn.Module):
    """
    Baseline multi-task MLP combining a shared transcriptomic encoder with
    independent classification heads (one per clinical receptor).
    Outputs raw logits of shape (batch_size, n_heads) for numerical stability
    with BCEWithLogitsLoss.
    """

    def __init__(
        self,
        in_features: int,
        n_heads: int = 3,
        shared_dims: Sequence[int] = (256, 128),
        head_dims: Sequence[int] = (32,),
        input_dropout: float = 0.25,
        hidden_dropout: float = 0.30,
        norm_type: str = "layernorm",
        activation: str = "silu",
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.n_heads = n_heads

        self.input_drop = nn.Dropout(input_dropout) if input_dropout > 0.0 else nn.Identity()
        self.shared_encoder, shared_out_dim = _build_mlp_blocks(
            in_dim=in_features,
            hidden_dims=shared_dims,
            dropout=hidden_dropout,
            norm_type=norm_type,
            activation=activation,
        )

        # Build one independent classification branch per receptor target
        self.heads = nn.ModuleList()
        for _ in range(n_heads):
            head_trunk, head_out_dim = _build_mlp_blocks(
                in_dim=shared_out_dim,
                hidden_dims=head_dims,
                dropout=hidden_dropout,
                norm_type=norm_type,
                activation=activation,
            )
            self.heads.append(nn.Sequential(head_trunk, nn.Linear(head_out_dim, 1)))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Return the shared latent representation prior to task-specific heads."""
        return self.shared_encoder(self.input_drop(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shared_repr = self.encode(x)
        head_logits = [head(shared_repr) for head in self.heads]
        return torch.cat(head_logits, dim=1)


class MultiHeadAutoencoderMLP(nn.Module):
    """
    Denoising Autoencoder with a shared latent bottleneck feeding both a gene-expression
    decoder and independent binary classification heads (ER_IHC, PR_IHC, HER2_Final).
    Supports two-stage pretraining (frozen or fine-tuned encoder) and joint training.
    """

    def __init__(
        self,
        in_features: int,
        n_heads: int = 3,
        encoder_dims: Sequence[int] = (512, 256),
        bottleneck_dim: int = 64,
        decoder_dims: Optional[Sequence[int]] = None,
        head_dims: Sequence[int] = (32,),
        input_dropout: float = 0.30,
        noise_std: float = 0.10,
        hidden_dropout: float = 0.30,
        norm_type: str = "layernorm",
        activation: str = "silu",
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.n_heads = n_heads
        self.bottleneck_dim = bottleneck_dim
        self.noise_std = noise_std

        self.input_drop = nn.Dropout(input_dropout) if input_dropout > 0.0 else nn.Identity()

        self.encoder_trunk, enc_out_dim = _build_mlp_blocks(
            in_dim=in_features,
            hidden_dims=encoder_dims,
            dropout=hidden_dropout,
            norm_type=norm_type,
            activation=activation,
        )
        self.bottleneck = nn.Sequential(
            nn.Linear(enc_out_dim, bottleneck_dim),
            _build_norm(norm_type, bottleneck_dim),
        )

        # Mirror encoder hidden widths by default; final layer is linear for z-scored targets
        resolved_dec_dims = tuple(reversed(encoder_dims)) if decoder_dims is None else tuple(decoder_dims)
        self.decoder_trunk, dec_out_dim = _build_mlp_blocks(
            in_dim=bottleneck_dim,
            hidden_dims=resolved_dec_dims,
            dropout=hidden_dropout,
            norm_type=norm_type,
            activation=activation,
        )
        self.decoder_out = nn.Linear(dec_out_dim, in_features)

        self.heads = nn.ModuleList()
        for _ in range(n_heads):
            head_trunk, head_out_dim = _build_mlp_blocks(
                in_dim=bottleneck_dim,
                hidden_dims=head_dims,
                dropout=hidden_dropout,
                norm_type=norm_type,
                activation=activation,
            )
            self.heads.append(nn.Sequential(head_trunk, nn.Linear(head_out_dim, 1)))

    def _corrupt_input(self, x: torch.Tensor) -> torch.Tensor:
        """Apply denoising corruption during training only; reconstruction targets stay clean."""
        if not self.training:
            return x
        corrupted = self.input_drop(x)
        if self.noise_std > 0.0:
            corrupted = corrupted + torch.randn_like(corrupted) * self.noise_std
        return corrupted

    def encode(self, x: torch.Tensor, corrupt: bool = True) -> torch.Tensor:
        """Map expression input into the compact latent bottleneck representation z."""
        x_in = self._corrupt_input(x) if corrupt else x
        return self.bottleneck(self.encoder_trunk(x_in))

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Reconstruct z-scored gene expression from the latent bottleneck z."""
        return self.decoder_out(self.decoder_trunk(z))

    def classify(self, z: torch.Tensor) -> torch.Tensor:
        """Predict raw per-receptor logits from the latent bottleneck z."""
        return torch.cat([head(z) for head in self.heads], dim=1)

    def set_encoder_trainable(self, trainable: bool) -> None:
        """Freeze or unfreeze encoder and bottleneck weights for two-stage regimes."""
        for module in (self.encoder_trunk, self.bottleneck):
            for param in module.parameters():
                param.requires_grad = trainable

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x, corrupt=True)
        logits = self.classify(z)
        recon = self.decode(z)
        return logits, recon