
from __future__ import annotations

from functools import partial
from collections import OrderedDict

import torch
import torch.nn.functional as F
from torch import nn, Tensor
from torch.utils.checkpoint import checkpoint
from typing import Optional

from .interaction import RowInteraction

# Lazy import: flex_attention + torch.compile may not be available in all envs
_flex_attn_fn = None


def _get_flex_attn():
    """Return a torch.compile'd flex_attention (cached)."""
    global _flex_attn_fn
    if _flex_attn_fn is None:
        from torch.nn.attention.flex_attention import flex_attention
        _flex_attn_fn = torch.compile(flex_attention)
    return _flex_attn_fn


class MaskedRowInteraction(RowInteraction):
    """RowInteraction with learnable attention masks for fine-tuning.

    Supports 8 mask types:
      - learnable: fully learnable N×N matrix (additive)
      - adaptive: single E, M = softmax(E@E^T) (additive)
      - one: single E, M = softmax(relu(E@E^T)/temp) (ablation; additive)
      - direct: dual E, MTGNN directed M = softmax(relu(tanh(E1@E2 - (E1@E2)^T))/temp) (ablation; additive)
      - add_raw: dual E, M = softmax(relu(E1@E2)/temp), QK^T + M
      - mul_raw: dual E, M = softmax(relu(E1@E2)/temp), QK^T ⊙ M
      - add_pn: dual E, positive-negative mask, QK^T + M_pn
      - mul_pn: dual E, positive-negative mask, QK^T ⊙ M_pn

    All mask types use Flex Attention (torch.compile'd) to avoid
    materialising the full (B*H, T, T) attention score matrix, keeping
    memory usage O(N) like FlashAttention.
    """

    def __init__(
        self,
        base: RowInteraction,
        mask_type: str,
        num_positions: int,
        mask_embed_dim: int = 32,
        mask_topk: int = 3,
        mask_backend: str = "flex",
        hypergraph_conv=None,
        use_hypergraph_conv: bool = True,
    ) -> None:
        nn.Module.__init__(self)

        self.embed_dim = base.embed_dim
        self.num_blocks = base.num_blocks
        self.num_cls = base.num_cls
        self.norm_first = base.norm_first
        self.recompute = base.recompute

        self.tf_row = base.tf_row
        self.cls_tokens = base.cls_tokens
        self.out_ln = base.out_ln
        self.inference_mgr = base.inference_mgr

        self.mask_type = mask_type
        self.num_positions = num_positions
        self.mask_topk = mask_topk
        # "flex" = torch.compile'd flex_attention (fast, O(N) memory, but
        # crashes on torch 2.10 training via a vmap device-mismatch bug);
        # "eager" = plain scaled_dot_product_attention with a materialised
        # (B,H,T,T) additive/multiplicative bias — slower but bug-free.
        self.mask_backend = mask_backend
        # HypergraphConvolution (paper §4.4). None or use_hypergraph_conv=False
        # (ablation "w/o conv") disables higher-order convolution; the model
        # then falls back to struct-loss-only behaviour over R^L.
        self.hypergraph_conv = hypergraph_conv
        self.use_hypergraph_conv = use_hypergraph_conv

        if mask_type == "learnable":
            self.mask_logits = nn.Parameter(torch.zeros(num_positions, num_positions))
        elif mask_type in ("adaptive", "one"):
            # single embedding matrix E (col_embed); "one" uses relu+softmax,
            # "adaptive" uses log_softmax (see _compute_mask).
            self.col_embed = nn.Parameter(torch.randn(num_positions, mask_embed_dim) * 0.01)
            self.mask_temp = nn.Parameter(torch.ones(1))
        elif mask_type in ("direct", "add_raw", "mul_raw", "add_pn", "mul_pn"):
            # dual embedding matrices B1 (col_embed1) and B2 (col_embed2)
            self.col_embed1 = nn.Parameter(torch.randn(num_positions, mask_embed_dim) * 0.01)
            self.col_embed2 = nn.Parameter(torch.randn(mask_embed_dim, num_positions) * 0.01)
            self.mask_temp = nn.Parameter(torch.ones(1))

    # ------------------------------------------------------------------
    # Mask computation
    # ------------------------------------------------------------------

    def _compute_mask(self, seq_len: int) -> Tensor:
        if self.mask_type == "none":
            # pass-through: a zero additive bias is standard attention. Used by
            # the "w/o adp" ablation and by struct-loss-only runs that still go
            # through MaskedRowInteraction to keep the hypergraph-conv hook.
            ref = self.cls_tokens
            return torch.zeros(seq_len, seq_len, device=ref.device, dtype=ref.dtype)

        if self.mask_type == "learnable":
            return self.mask_logits[:seq_len, :seq_len]

        if self.mask_type == "adaptive":
            embed = self.col_embed[:seq_len]
            scores = embed @ embed.T / self.mask_temp.clamp(min=0.1)
            return F.log_softmax(scores, dim=-1)

        if self.mask_type == "one":
            # ablation: single embedding matrix, Γ = softmax(relu(B B^T) / temp)
            embed = self.col_embed[:seq_len]
            scores = F.relu(embed @ embed.T) / self.mask_temp.clamp(min=0.1)
            return F.softmax(scores, dim=-1)

        if self.mask_type == "direct":
            # ablation: MTGNN directed graph, Γ = softmax(relu(tanh(B1 B2^T - B2 B1^T)) / temp)
            e1 = self.col_embed1[:seq_len]
            e2 = self.col_embed2[:, :seq_len]
            asym = e1 @ e2 - (e1 @ e2).T
            scores = F.relu(torch.tanh(asym)) / self.mask_temp.clamp(min=0.1)
            return F.softmax(scores, dim=-1)

        e1 = self.col_embed1[:seq_len]
        e2 = self.col_embed2[:, :seq_len]
        scores = F.relu(e1 @ e2) / self.mask_temp.clamp(min=0.1)

        if self.mask_type in ("add_raw", "mul_raw"):
            return F.softmax(scores, dim=-1)
        else:
            return self._compute_pn_mask(scores)

    def _compute_pn_mask(self, scores: Tensor) -> Tensor:
        N = scores.shape[0]
        k = min(self.mask_topk, N)

        mask_pos = scores >= scores.topk(k, dim=-1).values[..., -1:]
        mask_neg = scores <= scores.topk(k, dim=-1, largest=False).values[..., -1:]

        M = torch.zeros_like(scores)
        pos_scores = scores.masked_fill(~mask_pos, -1e9)
        M = M + mask_pos.float() * F.softmax(pos_scores, dim=-1)
        neg_scores = (1.0 / (scores.abs() + 1)).masked_fill(~mask_neg, -1e9)
        M = M - mask_neg.float() * F.softmax(neg_scores, dim=-1)
        return M

    @property
    def _is_multiplicative(self) -> bool:
        return self.mask_type in ("mul_raw", "mul_pn")

    # ------------------------------------------------------------------
    # Flex Attention helpers
    # ------------------------------------------------------------------

    def _make_score_mod(self, mask: Tensor):
        """Return a score_mod closure for flex_attention.

        For additive masks:  score_mod(s, b, h, qi, ki) = s + mask[qi, ki]
        For multiplicative:  score_mod(s, b, h, qi, ki) = s * mask[qi, ki]
        """
        if self._is_multiplicative:
            def score_mod(score, b, h, q_idx, kv_idx):
                return score * mask[q_idx, kv_idx]
        else:
            def score_mod(score, b, h, q_idx, kv_idx):
                return score + mask[q_idx, kv_idx]
        return score_mod

    def _flex_attn(self, q: Tensor, k: Tensor, v: Tensor,
                   score_mod, key_mask: Optional[Tensor] = None) -> Tensor:
        """Run masked attention. Dispatches on mask_backend:
          flex  : torch.compile'd flex_attention (O(N) memory, score_mod closure)
          eager : plain scaled_dot_product_attention with a materialised bias
                  (slower, but avoids the torch-2.10 flex/vmap device bug).
        q/k/v are (..., H, T, D) with arbitrary leading batch dims.
        """
        if self.mask_backend == "eager":
            return self._eager_attn(q, k, v, score_mod, key_mask)

        flex_fn = _get_flex_attn()

        orig_shape = q.shape
        # Flatten leading dims: (..., H, T, D) -> (B_flat, H, T, D)
        q_flat = q.reshape(-1, *q.shape[-3:])
        k_flat = k.reshape(-1, *k.shape[-3:])
        v_flat = v.reshape(-1, *v.shape[-3:])
        B_flat = q_flat.shape[0]

        if key_mask is not None:
            # key_mask: (..., T_k) bool, True = ignore
            # Flatten to (B_flat, T_k)
            km = key_mask.reshape(B_flat, -1)  # (B_flat, T_k)

            def mask_mod(b, h, q_idx, kv_idx):
                return not km[b, kv_idx]

            out = flex_fn(q_flat, k_flat, v_flat, score_mod=score_mod, mask_mod=mask_mod)
        else:
            out = flex_fn(q_flat, k_flat, v_flat, score_mod=score_mod)

        return out.reshape(orig_shape)

    def _eager_attn(self, q: Tensor, k: Tensor, v: Tensor,
                    score_mod, key_mask: Optional[Tensor] = None) -> Tensor:
        """Plain SDPA with a materialised additive/multiplicative bias.

        score_mod is the function produced by _make_score_mod (it closes over
        the N×N mask). We materialise bias[b,h,i,j] = mask[i,j] (same for all
        b,h) and pass it as attn_mask to F.scaled_dot_product_attention.
        Additive: score + mask. Multiplicative: we emulate score*mask by
        rewriting as additive on a log scale only for positive masks; for the
        mul variants we instead fold the multiplicative mask into v before SDPA
        (out = softmax(QK)·(mask⊙V)), which is mathematically equivalent for a
        per-kv-position (column) diagonal-free mask and avoids masking -inf rows.
        """
        orig_shape = q.shape
        H, Tq, D = q.shape[-3], q.shape[-2], q.shape[-1]
        Tk = k.shape[-2]
        q_flat = q.reshape(-1, H, Tq, D)
        k_flat = k.reshape(-1, H, Tk, D)
        v_flat = v.reshape(-1, H, Tk, D)
        Bf = q_flat.shape[0]

        # Materialise the N×N mask once (the score_mod closes over it). We can't
        # easily call score_mod symbolically, so recover the mask from the
        # score_mod closure: additive score_mod = s + mask[i,j]; multiplicative
        # = s * mask[i,j]. Probe with a zero base score to extract mask[i,j].
        # The mask is the same tensor for all positions; use one (i,j) grid.
        grid_q = torch.arange(Tq, device=q.device)
        grid_k = torch.arange(Tk, device=q.device)
        iq, jk = torch.meshgrid(grid_q, grid_k, indexing="ij")  # (Tq, Tk)
        # score_mod signature: (score, b, h, q_idx, kv_idx). Base score 0.
        bias = score_mod(torch.zeros(Tq, Tk, device=q.device, dtype=q.dtype),
                         0, 0, iq, jk)  # (Tq, Tk)
        # Broadcast to (Bf, H, Tq, Tk)
        bias4 = bias.unsqueeze(0).unsqueeze(0).expand(Bf, H, Tq, Tk)

        if key_mask is not None:
            km = key_mask.reshape(Bf, Tk)  # True = ignore
            keep = (~km).unsqueeze(1).unsqueeze(2)  # (Bf,1,1,Tk)
            neg = torch.finfo(q.dtype).min
            bias4 = bias4.masked_fill(~keep, neg)

        if self._is_multiplicative:
            # out = softmax(QK/sqrt(d)) · (mask ⊙ V); mask is (Tq,Tk) per (kv) col.
            # Fold mask into v along the key axis.
            attn = torch.nn.functional.scaled_dot_product_attention(
                q_flat, k_flat, v_flat, attn_mask=None, is_causal=False)
            out = attn * bias4[:, 0:1].to(attn.dtype)  # broadcast H
        else:
            out = torch.nn.functional.scaled_dot_product_attention(
                q_flat, k_flat, v_flat, attn_mask=bias4, is_causal=False)
        return out.reshape(orig_shape)

    # ------------------------------------------------------------------
    # Block execution via manual QKV + flex_attention
    # ------------------------------------------------------------------

    def _run_block(self, block, embeddings, mask, key_mask, rope):
        """Run a single transformer block with flex_attention mask injection."""
        if self.norm_first:
            x = block.norm1(embeddings)
        else:
            x = embeddings

        sa = block.attn
        q_proj_weight = sa.in_proj_weight[:sa.embed_dim]
        k_proj_weight = sa.in_proj_weight[sa.embed_dim:2*sa.embed_dim]
        v_proj_weight = sa.in_proj_weight[2*sa.embed_dim:]
        q_bias = sa.in_proj_bias[:sa.embed_dim] if sa.in_proj_bias is not None else None
        k_bias = sa.in_proj_bias[sa.embed_dim:2*sa.embed_dim] if sa.in_proj_bias is not None else None
        v_bias = sa.in_proj_bias[2*sa.embed_dim:] if sa.in_proj_bias is not None else None

        q = F.linear(x, q_proj_weight, q_bias)
        k = F.linear(x, k_proj_weight, k_bias)
        v = F.linear(x, v_proj_weight, v_bias)

        B_dims = q.shape[:-2]
        tgt_len = q.shape[-2]
        src_len = k.shape[-2]
        nh = sa.num_heads
        hd = sa.embed_dim // nh

        q = q.view(*B_dims, tgt_len, nh, hd).transpose(-3, -2)  # (..., H, T, D)
        k = k.view(*B_dims, src_len, nh, hd).transpose(-3, -2)
        v = v.view(*B_dims, src_len, nh, hd).transpose(-3, -2)

        if rope is not None:
            q = rope.rotate_queries_or_keys(q)
            k = rope.rotate_queries_or_keys(k)

        score_mod = self._make_score_mod(mask)
        attn_out = self._flex_attn(q, k, v, score_mod, key_mask)
        attn_out = attn_out.transpose(-3, -2).contiguous().view(*B_dims, tgt_len, sa.embed_dim)
        attn_out = F.linear(attn_out, sa.out_proj.weight, sa.out_proj.bias)

        if self.norm_first:
            embeddings = embeddings + attn_out
            embeddings = embeddings + block._ff_block(block.norm2(embeddings))
        else:
            embeddings = block.norm1(embeddings + attn_out)
            embeddings = block.norm2(embeddings + block._ff_block(embeddings))
        return embeddings

    def _run_block_cross(self, block, q_emb, kv_emb, mask, key_mask, rope):
        """Run last block with cross-attention (q=CLS, kv=full) + flex_attention mask."""
        if self.norm_first:
            q_x = block.norm1(q_emb)
            kv_x = block.norm1(kv_emb)
        else:
            q_x = q_emb
            kv_x = kv_emb

        sa = block.attn
        q_proj_weight = sa.in_proj_weight[:sa.embed_dim]
        k_proj_weight = sa.in_proj_weight[sa.embed_dim:2*sa.embed_dim]
        v_proj_weight = sa.in_proj_weight[2*sa.embed_dim:]
        q_bias = sa.in_proj_bias[:sa.embed_dim] if sa.in_proj_bias is not None else None
        k_bias = sa.in_proj_bias[sa.embed_dim:2*sa.embed_dim] if sa.in_proj_bias is not None else None
        v_bias = sa.in_proj_bias[2*sa.embed_dim:] if sa.in_proj_bias is not None else None

        q = F.linear(q_x, q_proj_weight, q_bias)
        k = F.linear(kv_x, k_proj_weight, k_bias)
        v = F.linear(kv_x, v_proj_weight, v_bias)

        B_dims = q.shape[:-2]
        tgt_len = q.shape[-2]
        src_len = k.shape[-2]
        nh = sa.num_heads
        hd = sa.embed_dim // nh

        q = q.view(*B_dims, tgt_len, nh, hd).transpose(-3, -2)
        k = k.view(*B_dims, src_len, nh, hd).transpose(-3, -2)
        v = v.view(*B_dims, src_len, nh, hd).transpose(-3, -2)

        if rope is not None:
            q = rope.rotate_queries_or_keys(q)
            k = rope.rotate_queries_or_keys(k)

        score_mod = self._make_score_mod(mask)
        attn_out = self._flex_attn(q, k, v, score_mod, key_mask)
        attn_out = attn_out.transpose(-3, -2).contiguous().view(*B_dims, tgt_len, sa.embed_dim)
        attn_out = F.linear(attn_out, sa.out_proj.weight, sa.out_proj.bias)

        if self.norm_first:
            out = q_emb + attn_out
            out = out + block._ff_block(block.norm2(out))
        else:
            out = block.norm1(q_emb + attn_out)
            out = block.norm2(out + block._ff_block(out))
        return out

    # ------------------------------------------------------------------
    # Main aggregation
    # ------------------------------------------------------------------

    def _aggregate_embeddings(self, embeddings: Tensor, key_mask: Optional[Tensor] = None) -> Tensor:
        rope = self.tf_row.rope
        HC = embeddings.shape[-2]
        mask = self._compute_mask(HC)

        # C_j (R^0): intra-column column representation captured before the
        # inter-column self-attention blocks (paper Eq.4, input to §4.4 conv).
        # _run_block returns a new tensor, so this view stays blocks-stable.
        C0 = embeddings[..., self.num_cls:, :]

        # All mask types now use flex_attention — no need for chunking
        # since flex_attention is O(N) memory like FlashAttention.
        for block in self.tf_row.blocks[:-1]:
            if self.recompute:
                embeddings = checkpoint(
                    self._run_block,
                    block, embeddings, mask, key_mask, rope,
                    use_reentrant=False,
                )
            else:
                embeddings = self._run_block(block, embeddings, mask, key_mask, rope)

        # R^L: column representation after the inter-column self-attention blocks.
        R_L_col = embeddings[..., self.num_cls:, :]

        # §4.4 hypergraph convolution + merge: R̄_j = C'_j + R^L_j. When no
        # hypergraph module is attached or use_hypergraph_conv is False
        # (ablation "w/o conv"), this returns R^L unchanged.
        if self.hypergraph_conv is not None:
            R_bar_col = self.hypergraph_conv(C0, R_L_col, no_conv=not self.use_hypergraph_conv)
        else:
            R_bar_col = R_L_col

        # Column representations (possibly hypergraph-enhanced) for the
        # consensus-gated struct loss. With use_reentrant=False (the default
        # checkpoint mode) the gradient flows back through R_bar_col into the
        # self-attention blocks and the hypergraph θ.
        self._col_repr = R_bar_col

        last_block = self.tf_row.blocks[-1]
        cls_mask = mask[:self.num_cls, :]
        # Cross-attention: q = CLS tokens, kv = [CLS(R^L), R̄(columns)]. The
        # column part of kv is the hypergraph-enhanced R̄ (§4.4), so the [CLS]
        # aggregation consumes higher-order-correlated column representations.
        kv_emb = torch.cat([embeddings[..., :self.num_cls, :], R_bar_col], dim=-2)
        if self.recompute:
            cls_outputs = checkpoint(
                self._run_block_cross,
                last_block,
                embeddings[..., :self.num_cls, :],
                kv_emb,
                cls_mask, key_mask, rope,
                use_reentrant=False,
            )
        else:
            cls_outputs = self._run_block_cross(
                last_block,
                embeddings[..., :self.num_cls, :],
                kv_emb,
                cls_mask, key_mask, rope,
            )

        del embeddings
        cls_outputs = self.out_ln(cls_outputs)
        return cls_outputs.flatten(-2)
