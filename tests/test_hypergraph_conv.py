"""Tests for HypergraphConvolution (paper §4.4) and the alpha path of
ConsensusGatedStructLoss. Run with: python -m pytest tests/test_hypergraph_conv.py -v
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "tabicl", "_model"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

import pytest

torch = pytest.importorskip("torch")


def _round_robin(M=6, G=3):
    """Column i -> group (i % G); one-hot incidence + descending ω."""
    A = torch.zeros(M, G)
    for i in range(M):
        A[i, i % G] = 1.0
    omega = torch.tensor([0.9, 0.6, 0.3])
    return A, omega


def _row_norm_target(C):
    S = torch.rand(C, C)
    S.fill_diagonal_(0.0)
    S = S / S.sum(dim=1, keepdim=True).clamp(min=1e-8)
    return S


def test_set_structure_stores_incidence_omega():
    from hypergraph_conv import HypergraphConvolution

    hg = HypergraphConvolution(embed_dim=8)
    assert not hg.has_structure()
    A, omega = _round_robin()
    hg.set_structure(A, omega)
    assert hg.has_structure()
    assert hg.incidence.shape == (A.shape[0], A.shape[1])
    assert hg.omega.shape == (A.shape[1],)


def test_set_structure_drops_empty_groups():
    """A listed group with no columns is dropped (else Θ1.bias contaminates Stage-2)."""
    from hypergraph_conv import HypergraphConvolution

    hg = HypergraphConvolution(embed_dim=8)
    A = torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])  # group 2 empty
    omega = torch.tensor([0.9, 0.6, 0.3])
    hg.set_structure(A, omega)
    assert hg.incidence.shape == (3, 2)  # empty group 2 dropped
    assert hg.omega.shape == (2,)
    assert torch.allclose(hg.omega, torch.tensor([0.9, 0.6]))


def test_forward_preserves_shape():
    from hypergraph_conv import HypergraphConvolution

    hg = HypergraphConvolution(embed_dim=8)
    A, omega = _round_robin()
    hg.set_structure(A, omega)
    C0 = torch.randn(2, 5, A.shape[0], 8, requires_grad=True)
    R_L = torch.randn(2, 5, A.shape[0], 8, requires_grad=True)
    R_bar = hg(C0, R_L)
    assert R_bar.shape == R_L.shape
    assert torch.isfinite(R_bar).all()


def test_no_conv_flag_returns_R_L():
    from hypergraph_conv import HypergraphConvolution

    hg = HypergraphConvolution(embed_dim=8)
    A, omega = _round_robin()
    hg.set_structure(A, omega)
    C0 = torch.randn(2, 5, A.shape[0], 8)
    R_L = torch.randn(2, 5, A.shape[0], 8)
    assert torch.equal(hg(C0, R_L, no_conv=True), R_L)


def test_no_structure_returns_R_L():
    """A freshly built module with no set_structure skips convolution."""
    from hypergraph_conv import HypergraphConvolution

    hg = HypergraphConvolution(embed_dim=8)
    C0 = torch.randn(2, 5, 6, 8)
    R_L = torch.randn(2, 5, 6, 8)
    assert torch.equal(hg(C0, R_L), R_L)


def test_gradients_flow_through_all_stages():
    from hypergraph_conv import HypergraphConvolution

    hg = HypergraphConvolution(embed_dim=8)
    A, omega = _round_robin()
    hg.set_structure(A, omega)
    C0 = torch.randn(2, 5, A.shape[0], 8, requires_grad=True)
    R_L = torch.randn(2, 5, A.shape[0], 8, requires_grad=True)
    R_bar = hg(C0, R_L)
    R_bar.sum().backward()
    assert C0.grad is not None and C0.grad.abs().sum() > 0
    assert R_L.grad is not None and R_L.grad.abs().sum() > 0
    for theta in (hg.theta1, hg.theta2, hg.theta3):
        assert theta.weight.grad is not None
        assert theta.weight.grad.abs().sum() > 0


def test_same_group_columns_get_equal_enhancement():
    """With identity θ and ω=1, columns in the same group receive the same
    additive enhancement (R̄ - C0), since Stage1/2/3 are group-symmetric and
    the only per-column term is the residual C0 (cancelled by subtracting)."""
    from hypergraph_conv import HypergraphConvolution

    M, G, d = 4, 2, 3
    A = torch.zeros(M, G)
    A[0, 0] = A[1, 0] = A[2, 1] = A[3, 1] = 1.0
    omega = torch.tensor([1.0, 1.0])
    hg = HypergraphConvolution(embed_dim=d)
    for t in (hg.theta1, hg.theta2, hg.theta3):
        with torch.no_grad():
            t.weight.copy_(torch.eye(d))
            t.bias.zero_()
    hg.set_structure(A, omega)

    C0 = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0, 1.0]]])
    R_L = torch.zeros_like(C0)
    R_bar = hg(C0, R_L)

    enh = R_bar - C0  # (1, M, d)
    # same-group pairs share the enhancement
    assert torch.allclose(enh[0, 0], enh[0, 1], atol=1e-6)
    assert torch.allclose(enh[0, 2], enh[0, 3], atol=1e-6)
    # different groups differ
    assert not torch.allclose(enh[0, 0], enh[0, 2], atol=1e-4)
    # convolution actually changed the representation (R̄ != R_L)
    assert not torch.allclose(R_bar, R_L, atol=1e-6)


def test_struct_loss_alpha_path_uses_fixed_weight():
    from struct_loss import ConsensusGatedStructLoss

    C = 4
    S = _row_norm_target(C)
    alpha = torch.tensor([0.1, 0.2, 0.3, 0.4])
    loss_fn = ConsensusGatedStructLoss(S=S, alpha=alpha, tau=0.5)
    assert loss_fn._use_alpha
    assert not hasattr(loss_fn, "trust_logits")
    H = torch.randn(2, 3, C, 8, requires_grad=True)
    loss = loss_fn(H)
    assert torch.isfinite(loss)
    loss.backward()
    assert H.grad is not None and H.grad.abs().sum() > 0


def test_struct_loss_g_path_still_works():
    from struct_loss import ConsensusGatedStructLoss

    C = 4
    S = _row_norm_target(C)
    g = torch.tensor([0.5, 0.6, 0.4, 0.7])
    loss_fn = ConsensusGatedStructLoss(S=S, g=g, tau=0.5, learnable_trust=True)
    assert not loss_fn._use_alpha
    assert hasattr(loss_fn, "trust_logits")
    H = torch.randn(2, 3, C, 8)
    loss = loss_fn(H)
    loss.backward()
    assert loss_fn.trust_logits.grad is not None


def test_struct_loss_silently_zeros_on_column_mismatch():
    from struct_loss import ConsensusGatedStructLoss

    C = 6
    S = _row_norm_target(C)
    loss_fn = ConsensusGatedStructLoss(S=S, alpha=torch.ones(C) * 0.5)
    H = torch.randn(2, 3, C - 1, 8)  # one fewer column than S
    assert loss_fn(H).item() == 0.0