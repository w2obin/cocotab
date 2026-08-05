"""Consensus-Gated Column-Structure Loss.

Encourages the model's learned column-column relationships (from row
interaction representations) to align with LLM-derived semantic grouping
priors, weighted by per-column consensus stability.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn, Tensor


class ConsensusGatedStructLoss(nn.Module):
    """Column-structure contrastive loss with consensus gating.

    Parameters
    ----------
    S : Tensor (C, C)
        Target affinity distribution (diagonal zeroed, row-normalized).
    g : Tensor (C,)
        Per-column consensus stability in [0, 1].
    tau : float
        Softmax temperature for the model's similarity matrix.
    learnable_trust : bool
        If True, trust weights are learnable parameters initialized from g.
    max_rows : int
        Maximum number of rows to sample for loss computation (memory control).
    """

    def __init__(
        self,
        S: Tensor,
        g: Tensor,
        tau: float = 0.5,
        learnable_trust: bool = True,
        max_rows: int = 512,
    ):
        super().__init__()
        self.register_buffer("S", S)
        self.tau = tau
        self.max_rows = max_rows

        g_logits = torch.logit(g.clamp(0.01, 0.99))
        if learnable_trust:
            self.trust_logits = nn.Parameter(g_logits)
        else:
            self.register_buffer("trust_logits", g_logits)

    def forward(self, H: Tensor) -> Tensor:
        """Compute structure loss.

        Parameters
        ----------
        H : Tensor of shape (B, T, C, E)
            Column representations from row interaction (CLS tokens removed).
            C may be smaller than S.shape[0] if some columns were filtered
            by the preprocessing pipeline; in that case the loss is skipped.

        Returns
        -------
        Tensor
            Scalar loss (or zero if column count doesn't match).
        """
        shape = H.shape
        C, E = shape[-2], shape[-1]

        if C != self.S.shape[0]:
            return H.new_zeros(())

        H_flat = H.reshape(-1, C, E)  # (N, C, E)
        N = H_flat.shape[0]

        if N > self.max_rows:
            idx = torch.randperm(N, device=H.device)[:self.max_rows]
            H_flat = H_flat[idx]

        H_norm = F.normalize(H_flat, dim=-1)
        S_hat = torch.bmm(H_norm, H_norm.transpose(-1, -2))  # (N, C, C)

        S_hat = S_hat.float()
        log_probs = F.log_softmax(S_hat / self.tau, dim=-1)  # (N, C, C)

        w = torch.sigmoid(self.trust_logits)  # (C,)

        # Cross-entropy: target distribution S vs model distribution
        ce = -(self.S * log_probs).sum(dim=-1)  # (N, C)

        # Weighted mean: first average over rows, then weight by trust per column
        loss = (w * ce.mean(dim=0)).mean()
        return loss
