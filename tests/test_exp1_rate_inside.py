"""Tests for Experiment 1: Rate-Inside Architecture."""
import math
import pytest
import sys
sys.path.insert(0, '/workspace/project')

import numpy as np
import mpmath

from src.exp1_rate_inside import (
    f_power, f_linear, K_primitive, K_self_integral, block_interaction,
    self_block_interaction, compute_volume, evaluate_cost_fractional_exact,
    evaluate_cost_fractional_power, A_q, two_block_phase_function,
    find_two_block_witness, build_sparse_comb_schedule,
    sparse_comb_cost_power, classify_rate_inside, certify_table2
)


# ---------------------------------------------------------------------------
# Impact law tests

def test_f_power_identity_at_delta_one():
    """f_delta(x) = x exactly when delta=1."""
    for x in [-2.0, -0.5, 0.0, 0.5, 2.0]:
        assert abs(f_power(x, 1.0) - x) < 1e-12


def test_f_power_sign_symmetry():
    """f_delta(-x) = -f_delta(x) (odd function)."""
    for delta in [0.5, 1.0, 1.5, 2.0]:
        for x in [0.1, 0.5, 1.0, 2.0]:
            assert abs(f_power(x, delta) + f_power(-x, delta)) < 1e-12


def test_f_power_at_zero():
    """f_delta(0) = 0."""
    for delta in [0.3, 0.5, 1.0, 2.0]:
        assert f_power(0.0, delta) == 0.0


def test_f_power_sublinear():
    """For delta<1, f is sublinear: f(2x) < 2*f(x) for x>0."""
    delta = 0.5
    x = 0.5
    assert f_power(2 * x, delta) < 2 * f_power(x, delta)


def test_f_power_superlinear():
    """For delta>1, f is superlinear: f(2x) > 2*f(x) for x>0."""
    delta = 2.0
    x = 0.5
    assert f_power(2 * x, delta) > 2 * f_power(x, delta)


# ---------------------------------------------------------------------------
# Primitive and interaction tests

def test_K_primitive_positive():
    """K(r) > 0 for r > 0."""
    for gamma in [0.3, 0.5, 0.7]:
        for r in [0.1, 0.5, 1.0, 2.0]:
            assert K_primitive(r, gamma) > 0


def test_K_self_integral_agrees_with_primitive():
    """K_self_integral(w, gamma) = integral_0^w K_primitive(u, gamma) du."""
    import scipy.integrate
    gamma = 0.5
    w = 0.3
    # numerical integral of K_primitive over [0, w]
    expected, _ = scipy.integrate.quad(lambda u: K_primitive(u, gamma), 0.0, w)
    result = float(K_self_integral(w, gamma))
    assert abs(result - expected) < 1e-8


def test_block_interaction_positivity():
    """For causal ordering (earlier block before later), interaction >= 0."""
    gamma = 0.5
    # a_j < b_j < a_i: j before i
    val = block_interaction(0.5, 1.0, 0.0, 0.3, gamma)
    assert float(val) >= 0.0


def test_self_block_nonneg():
    """Self-interaction of any block is nonneg (for linear f)."""
    gamma = 0.5
    val = self_block_interaction(0.0, 0.5, gamma)
    assert float(val) >= 0.0


# ---------------------------------------------------------------------------
# Volume test

def test_zero_volume_round_trip():
    """Two-block round trip has exactly zero volume."""
    schedule = [(0.0, 0.5, 1.0), (0.5, 1.0, -1.0)]
    vol = compute_volume(schedule)
    assert abs(vol) < 1e-12


def test_compute_volume_nonzero():
    """Single block has positive volume."""
    schedule = [(0.0, 1.0, 2.0)]
    vol = compute_volume(schedule)
    assert abs(vol - 2.0) < 1e-12


# ---------------------------------------------------------------------------
# A_q and phase function tests

def test_A_q_positive():
    """A_q(r) = (1+r)^q - 1 - r^q > 0 for q in (1,2) and r in (0,1)."""
    for gamma in [0.2, 0.5, 0.8]:
        q = 2.0 - gamma
        for r in [0.1, 0.3, 0.5, 0.8]:
            val = A_q(r, q)
            assert val > 0, f"A_q({r},{q}) = {val} should be positive"


def test_A_q_limits():
    """A_q(0)=0, A_q(1)=2^q-2 > 0 for q in (1,2)."""
    gamma = 0.5
    q = 2.0 - gamma
    assert abs(A_q(0.0, q)) < 1e-10
    assert A_q(1.0, q) == 2.0 ** q - 2.0


def test_phase_function_safe_delta_one():
    """Two-block phase function >= 0 when delta=1 for all r, gamma."""
    for gamma in [0.3, 0.5, 0.7]:
        for r in [0.2, 0.5, 0.8]:
            val = two_block_phase_function(r, gamma, 1.0)
            assert val >= -1e-10, f"S(r={r},gamma={gamma},delta=1)={val} should be >= 0"


def test_phase_function_sublinear_manipulation():
    """For delta<1-gamma (sublinear), phase function < 0 for some r in (0,1)."""
    gamma = 0.5
    delta = 0.3  # < 1-gamma = 0.5; negative region is near r=0
    found_neg = False
    # scan from very small r to capture the near-zero negative dip
    for r in np.linspace(0.001, 0.999, 2000):
        if two_block_phase_function(r, gamma, delta) < -1e-10:
            found_neg = True
            break
    assert found_neg, f"Should find negative S for (gamma={gamma}, delta={delta})"


# ---------------------------------------------------------------------------
# Witness construction tests

def test_find_two_block_witness_safe():
    """Two-block witness returns >= 0 for delta=1 (safe)."""
    r_opt, S_min = find_two_block_witness(0.5, 1.0)
    assert S_min >= -1e-6


def test_find_two_block_witness_manipulable():
    """Two-block witness returns < 0 for delta=0.3, gamma=0.5."""
    r_opt, S_min = find_two_block_witness(0.5, 0.3)
    assert S_min < 0, f"Expected negative witness, got {S_min}"


# ---------------------------------------------------------------------------
# Sparse comb tests

def test_sparse_comb_zero_volume():
    """Sparse comb schedule has exactly zero total volume."""
    schedule = build_sparse_comb_schedule(0.5, M=4, ell_param=2, s_param=0.3)
    vol = compute_volume(schedule)
    assert abs(vol) < 1e-10


# ---------------------------------------------------------------------------
# Classification tests

def test_classify_safe_delta_one():
    """delta=1 should always classify as safe."""
    for gamma in [0.2, 0.5, 0.8]:
        label = classify_rate_inside(gamma, 1.0)
        assert label == 'safe', f"Expected safe for delta=1, gamma={gamma}, got {label}"


def test_classify_manipulable_sublinear():
    """delta<1-gamma gives two-block manipulation."""
    label = classify_rate_inside(0.5, 0.3)
    assert 'manipulable' in label


# ---------------------------------------------------------------------------
# Table 2 certification

def test_table2_certification():
    """Table 2: all three cases must have certified negative cost."""
    results = certify_table2()
    for case, r in results.items():
        assert r['certified'], f"Case {case} not certified: cost={r['cost']:.6f}, bound={r['bound']}"
        assert r['cost'] < 0, f"Case {case} should have negative cost"


def test_table2_case1_bound():
    """Table 2 Case 1 must be below -0.10963."""
    results = certify_table2()
    assert results['case1']['cost'] < -0.10963


def test_table2_case2_bound():
    """Table 2 Case 2 must be below -0.17409."""
    results = certify_table2()
    assert results['case2']['cost'] < -0.17409


def test_table2_case3_bound():
    """Table 2 Case 3 must be below -0.044262."""
    results = certify_table2()
    assert results['case3']['cost'] < -0.044262


# ---------------------------------------------------------------------------
# Mathematical property tests

def test_cost_scales_with_rates():
    """Cost scales as a^(1+delta) under rate scaling for linear f."""
    gamma = 0.5
    schedule_base = [(0.0, 0.5, 1.0), (0.5, 1.0, -1.0)]
    cost_base = float(evaluate_cost_fractional_power(schedule_base, gamma, delta=1.0))

    a = 2.0
    schedule_scaled = [(0.0, 0.5, a), (0.5, 1.0, -a)]
    cost_scaled = float(evaluate_cost_fractional_power(schedule_scaled, gamma, delta=1.0))

    expected_ratio = a ** (1 + 1.0)
    actual_ratio = cost_scaled / cost_base if abs(cost_base) > 1e-14 else float('inf')
    assert abs(actual_ratio - expected_ratio) < 0.01, f"Scaling failed: expected {expected_ratio}, got {actual_ratio}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
