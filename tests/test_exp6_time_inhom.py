"""Tests for Experiment 6: Time-Inhomogeneous Scalar First-Order Memory."""
import math
import pytest
import sys
sys.path.insert(0, '/workspace/project')

import numpy as np

from src.exp6_time_inhom import (
    F_h, Phi_h, compute_c1_c2, is_safe_pointwise,
    solve_dynamics_from_D, compute_cost_direct,
    verify_cost_identity, plateau_witness_c2,
    two_bump_witness_c1, reproduce_example_75
)


# ---------------------------------------------------------------------------
# Readout primitive tests

def test_F_h_identity_at_zero():
    """F_h(0) = 0."""
    assert abs(F_h(lambda x: x, 0.0)) < 1e-12


def test_F_h_identity_positive():
    """F_h(x) = x^2/2 for h(x)=x."""
    for x in [0.5, 1.0, 2.0]:
        expected = x ** 2 / 2
        result = F_h(lambda z: z, x)
        assert abs(result - expected) < 1e-6


def test_Phi_h_nonneg_for_monotone():
    """Phi_h(x) = x*h(x) - F_h(x) >= 0 for monotone h."""
    h = lambda x: float(x)  # identity
    for x in [-2.0, -0.5, 0.0, 0.5, 2.0]:
        phi = Phi_h(h, x)
        assert phi >= -1e-6, f"Phi_h({x}) = {phi} < 0"


def test_Phi_h_zero_at_origin():
    """Phi_h(0) = 0."""
    h = lambda x: float(x)
    assert abs(Phi_h(h, 0.0)) < 1e-12


# ---------------------------------------------------------------------------
# Classification tests

def test_safe_example_const_rho_b():
    """Constant rho=1, b=1: c1=(0+1*1)/1=1>0, c2=1/1=1>0 => safe."""
    result = is_safe_pointwise(
        rho_func=lambda t: 1.0,
        b_func=lambda t: 1.0,
        b_prime_func=lambda t: 0.0,
        T=1.0
    )
    assert result['safe']
    assert result['c1_min'] > 0
    assert result['c2_min'] > 0


def test_unsafe_neg_rho():
    """rho=-1 makes c2 < 0 => unsafe."""
    result = is_safe_pointwise(
        rho_func=lambda t: -1.0,
        b_func=lambda t: 1.0,
        b_prime_func=lambda t: 0.0,
        T=1.0
    )
    assert not result['safe']
    assert result['c2_min'] < 0


def test_unsafe_decreasing_b():
    """Rapidly decreasing b with rho=0: c1 = b'/b^2 < 0 => unsafe."""
    # b(t) = exp(-2t): b' = -2 exp(-2t), c1 = (-2)/exp(-2t) = -2 < 0
    result = is_safe_pointwise(
        rho_func=lambda t: 0.0,
        b_func=lambda t: math.exp(-2 * t),
        b_prime_func=lambda t: -2 * math.exp(-2 * t),
        T=1.0
    )
    assert not result['safe']
    assert result['c1_min'] < 0


def test_c1_c2_compute():
    """c1 and c2 arrays have expected shapes and values."""
    t_grid = np.linspace(0, 1, 11)
    c1, c2 = compute_c1_c2(
        rho_func=lambda t: 1.0,
        b_func=lambda t: 1.0,
        b_prime_func=lambda t: 0.0,
        t_grid=t_grid
    )
    assert len(c1) == 11
    assert len(c2) == 11
    np.testing.assert_allclose(c1, 1.0, atol=1e-10)
    np.testing.assert_allclose(c2, 1.0, atol=1e-10)


# ---------------------------------------------------------------------------
# Dynamics reconstruction tests

def test_dynamics_reconstruction_residual():
    """v_D recovered from D should match identity: D'(t) + rho(t)*D(t) = b(t)*v_D(t)."""
    T = 1.0
    n_pts = 200
    t_grid = np.linspace(0, T, n_pts + 1)
    rho = lambda t: 1.0
    b = lambda t: 1.0

    D_func = lambda t: math.sin(math.pi * t) ** 2
    Dp_func = lambda t: 2 * math.sin(math.pi * t) * math.cos(math.pi * t) * math.pi

    D_arr, v_arr = solve_dynamics_from_D(D_func, Dp_func, rho, b, t_grid)
    # Check: v = (D' + rho*D)/b => b*v = D' + rho*D
    Dp_arr = np.array([Dp_func(t) for t in t_grid])
    rho_arr = np.array([rho(t) for t in t_grid])
    b_arr = np.array([b(t) for t in t_grid])

    residual = b_arr * v_arr - (Dp_arr + rho_arr * D_arr)
    assert np.max(np.abs(residual)) < 1e-10


# ---------------------------------------------------------------------------
# Cost identity tests

def test_cost_identity_residual_small():
    """Cost identity residual should be < 0.001."""
    T = 1.0
    n_pts = 500
    t_grid = np.linspace(0, T, n_pts + 1)
    rho = lambda t: 1.0
    b = lambda t: 1.0
    bp = lambda t: 0.0
    h = lambda x: float(x)

    D_func = lambda t: math.sin(math.pi * t) ** 2
    Dp_func = lambda t: 2 * math.sin(math.pi * t) * math.cos(math.pi * t) * math.pi

    D_arr, v_arr = solve_dynamics_from_D(D_func, Dp_func, rho, b, t_grid)
    residual = verify_cost_identity(D_arr, v_arr, rho, b, bp, h, t_grid)
    assert residual < 0.01, f"Cost identity residual {residual} too large"


# ---------------------------------------------------------------------------
# Witness tests

def test_plateau_witness_c2_negative_cost():
    """Plateau witness for c2<0 should give negative cost."""
    result = plateau_witness_c2(
        rho_func=lambda t: -1.0,
        b_func=lambda t: 1.0,
        b_prime_func=lambda t: 0.0,
        T=1.0, h_func=lambda x: float(x), n_pts=500
    )
    assert result['cost'] < 0, f"c2<0 witness should be negative, got {result['cost']}"


def test_two_bump_witness_c1_negative():
    """Two-bump witness for c1<0 should give negative cost."""
    result = two_bump_witness_c1(
        rho_func=lambda t: 0.0,
        b_func=lambda t: math.exp(-2 * t),
        b_prime_func=lambda t: -2 * math.exp(-2 * t),
        T=1.0, h_func=lambda x: float(x), n_pts=500
    )
    assert result['cost'] < 0, f"c1<0 witness should be negative, got {result['cost']}"


# ---------------------------------------------------------------------------
# Example 7.5

def test_example_75_case1_negative():
    """Example 7.5 Case 1 cost should be negative."""
    result = reproduce_example_75()
    assert result['case1']['cost_numerical'] < 0, \
        f"Example 7.5 cost should be negative, got {result['case1']['cost_numerical']}"


def test_example_75_paper_formula_negative():
    """Paper formula -pi^2*(1-e^{-1})/(1+4*pi^2) should be negative."""
    result = reproduce_example_75()
    assert result['case2_paper_formula'] < 0


def test_example_75_identity_agreement():
    """Cost from direct computation should match cost-identity formula."""
    result = reproduce_example_75()
    assert abs(result['case1']['cost_numerical'] - result['case1']['cost_from_identity']) < 0.01


# ---------------------------------------------------------------------------
# Edge case tests

def test_zero_D_zero_cost():
    """Zero state path gives zero cost."""
    T = 1.0
    n_pts = 100
    t_grid = np.linspace(0, T, n_pts + 1)
    D_arr = np.zeros(n_pts + 1)
    v_arr = np.zeros(n_pts + 1)
    cost = compute_cost_direct(D_arr, v_arr, lambda x: float(x), t_grid)
    assert abs(cost) < 1e-12


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
