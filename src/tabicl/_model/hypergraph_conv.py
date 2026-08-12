"""Hypergraph convolution for higher-order column correlations (paper §4.4).

Three-stage message passing over the LLM-derived consensus hypergraph:

  Stage 1 (vertex -> hyperedge):
      H̃_g = (ω_g / |G_g|) Σ_j A_jg C_j Θ1
  Stage 2 (hyperedge -> hyperedge):
      β_gg' = softmax_g'(H̃_gᵀ H̃_g' / √d);  Ĥ_g = Σ_g' β_gg' H̃_g' Θ2
  Stage 3 (hyperedge -> vertex):
      C'_j = C_j + σ(Σ_g A_jg ω_g Ĥ_g) Θ3

The hypergraph-enhanced column representation is merged with the inter-column
self-attention output (§4.4):
      R̄_j = C'_j + R^L_j

Here C_j is the intra-column (SetTransformer) representation R^0 captured before
the inter-column self-attention blocks, and R^L_j is the column representation
after those blocks. A (incidence M×G, one-hot over consensus groups) and ω
(per-hyperedge reliability) are dataset-level constants supplied by the prior
.pt. When the structure is absent (legacy prior) or `no_conv` is set, the forward
returns R^L unchanged — the convolution is skipped and the model falls back to
the struct-loss-only behaviour, so old priors/checkpoints keep working.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn, Tensor


class HypergraphConvolution(nn.Module):
    """Three-stage hypergraph convolution (§4.4 Stage 1-3) + R̄ merge.

    Parameters
    ----------
    embed_dim : int
        Column representation dimension d.
    activation : str
        Nonlinearity σ for Stage 3 ("gelu" | "relu").
    """

    def __init__(self, embed_dim: int, activation: str = "gelu") -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.theta1 = nn.Linear(embed_dim, embed_dim)
        self.theta2 = nn.Linear(embed_dim, embed_dim)
        self.theta3 = nn.Linear(embed_dim, embed_dim)
        self.act = nn.GELU() if activation == "gelu" else nn.ReLU()
        # Dataset-level structure (persistent so it round-trips through ckpt and
        # is restored at inference without re-reading the prior). Empty until
        # set_structure() is called; an empty buffer means "skip convolution".
        self.register_buffer("incidence", torch.zeros(0))
        self.register_buffer("omega", torch.zeros(0))

    def set_structure(self, incidence: Tensor, omega: Tensor) -> None:
        """Register the consensus hypergraph structure.

        Parameters
        ----------
        incidence : Tensor (M, G)
            Column→hyperedge membership. One-hot for the LLM-consensus and
            Pearson paths (each column belongs to exactly one consensus group).
        omega : Tensor (G,)
            Per-hyperedge reliability weight ω_g.
        """
        if incidence.dim() != 2 or omega.dim() != 1:
            raise ValueError(
                f"incidence must be (M,G), omega (G,); got {incidence.shape} / {omega.shape}"
            )
        if incidence.shape[1] != omega.shape[0]:
            raise ValueError(
                f"incidence cols {incidence.shape[1]} != omega len {omega.shape[0]}"
            )
        # Drop empty groups (a listed group with no assigned columns). An empty
        # group's Stage-1 output would be Θ1(0)=Θ1.bias and contaminate the
        # Stage-2 attention of non-empty groups, so remove it before registering.
        nonempty = (incidence.sum(dim=0) > 0)
        incidence = incidence[:, nonempty]
        omega = omega[nonempty]
        self.incidence = incidence.to(torch.float32)
        self.omega = omega.to(torch.float32)

    def has_structure(self) -> bool:
        return self.incidence.numel() > 0

    def forward(self, C0: Tensor, R_L: Tensor, no_conv: bool = False) -> Tensor:
        """Compute R̄_j = C'_j + R^L_j.

        Parameters
        ----------
        C0 : Tensor (..., M, d)
            Intra-column column representation (R^0), captured before the
            inter-column self-attention blocks.
        R_L : Tensor (..., M, d)
            Column representation after the inter-column self-attention blocks.
        no_conv : bool
            If True (ablation "w/o conv"), skip the convolution and return R^L.

        Returns
        -------
        Tensor (..., M, d)
            Hypergraph-enhanced + merged column representation R̄.
        """
        if no_conv or not self.has_structure():
            return R_L
        # Graceful degradation on column-count mismatch (e.g. a runtime column
        # filter changes M): skip the convolution, mirroring struct_loss's
        # silent-zero behaviour, instead of raising inside einsum.
        if C0.shape[-2] != self.incidence.shape[0]:
            return R_L

        A = self.incidence.to(device=C0.device, dtype=C0.dtype)      # (M, G)
        omega = self.omega.to(device=C0.device, dtype=C0.dtype)      # (G,)
        group_size = A.sum(dim=0).clamp(min=1.0)                      # (G,)

        # Stage 1: vertex -> hyperedge, weighted by ω_g / |G_g|, then Θ1.
        # Scale is applied AFTER Θ1 so the bias is also scaled by ω_g/|G_g|
        # (paper §4.4: (ω_g/|G_g|)·(Σ_j A_jg C_j)Θ1 scales Θ1's full output).
        agg = torch.einsum("mg,...md->...gd", A, C0)                   # (..., G, d)
        scale = (omega / group_size).unsqueeze(-1)                     # (G, 1)
        H_tilde = self.theta1(agg) * scale                            # (..., G, d)

        # Stage 2: hyperedge -> hyperedge via attention, then Θ2.
        d = H_tilde.shape[-1]
        scores = torch.matmul(H_tilde, H_tilde.transpose(-1, -2)) / (d ** 0.5)
        beta = F.softmax(scores.float(), dim=-1).to(H_tilde.dtype)    # (..., G, G)
        H_hat = self.theta2(torch.matmul(beta, H_tilde))              # (..., G, d)

        # Stage 3: hyperedge -> vertex, weighted by A_jg ω_g, residual on C_j.
        omega_hat = H_hat * omega.unsqueeze(-1)                       # (..., G, d)
        agg2 = torch.einsum("mg,...gd->...md", A, omega_hat)          # (..., M, d)
        C_prime = C0 + self.theta3(self.act(agg2))                    # (..., M, d)

        # §4.4 merge: R̄_j = C'_j + R^L_j
        return C_prime + R_L