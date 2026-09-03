"""Tests for Experiment 4: Round-Trip vs All-Input Safety."""
import pytest
import sys
sys.path.insert(0, '/workspace/project')
import numpy as np

from src.exp4_round_trip import (
    build_compensated_schedule, compute_volume, evaluate_cost_general,
    decompose_compensated_cost, storage_quotient, convergence_study,
    G_prony, F_h_identity, h_identity, h_power, tail_norm
)


def test_compensated_schedule_zero_volume():
    """Compensated schedule has exactly zero total volume."""
    base = [(0.0, 0.5, 1.0), (0.5, 1.0, -0.5)]
    comp = build_compensated_schedule(base, R=2.0, L=1.0)
    vol = compute_volume(comp)
    assert abs(vol) < 1e-10


def test_compensated_schedule_starts_after_base():
    """Remote block starts at R, well after base schedule."""
    base = [(0.0, 1.0, 1.0)]
    R = 5.0
    comp = build_compensated_schedule(base, R=R, L=2.0)
    remote_blocks = [(a, b, r) for a, b, r in comp if a >= R - 0.01]
    assert len(remote_blocks) > 0
    assert all(a >= R - 0.01 for a, _, _ in remote_blocks)


def test_F_h_identity():
    """F_h(x) for identity readout = x^2/2."""
    for x in [-1.0, 0.0, 0.5, 1.0, 2.0]:
        expected = x ** 2 / 2
        result = F_h_identity(x)
        assert abs(result - expected) < 1e-10


def test_storage_quotient_zero_when_g_zero():
    """Storage quotient is 0 when g=0."""
    sq = storage_quotient(g=0.0, F_h_func=F_h_identity, m=1.0)
    assert sq == 0.0


def test_storage_quotient_identity():
    """For identity h, S_{g,h}(m) = g*m^2/2."""
    g = 1.0
    m = 2.0
    sq = storage_quotient(g=g, F_h_func=F_h_identity, m=m)
    expected = F_h_identity(g * m) / g
    assert abs(sq - expected) < 1e-10


def test_tail_norm_decreasing():
    """Tail norm eta_G(R) should decrease as R increases."""
    G_exp = lambda t: np.exp(-t)
    eta_vals = [tail_norm(G_exp, R) for R in [0.5, 1.0, 2.0, 3.0]]
    for i in range(len(eta_vals) - 1):
        assert eta_vals[i] >= eta_vals[i + 1] - 1e-8


def test_convergence_study_returns_data():
    """Convergence study returns a dict with 'results' and 'original_cost' keys."""
    base = [(0.0, 0.5, 1.0), (0.5, 1.0, -1.0)]
    G_exp = lambda t: np.exp(-t)
    result = convergence_study(
        base_schedule=base,
        G_func=G_exp,
        h_func=h_identity,
        F_h_func=F_h_identity,
        g_perm=0.0,
        R_vals=[2.0, 3.0, 4.0],
        L_vals=[1.0, 1.0, 1.0],
        T_total=8.0,
        n_pts=100,
    )
    assert "results" in result
    assert "original_cost" in result
    assert len(result["results"]) == 9   # 3 R_vals × 3 L_vals


def test_evaluate_cost_zero_schedule():
    """Zero schedule has zero cost."""
    blocks = [(0.0, 1.0, 0.0)]
    G_exp = lambda t: np.exp(-t)
    cost = evaluate_cost_general(blocks, G_exp, h_identity, T=1.0)
    assert abs(cost) < 1e-10


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
