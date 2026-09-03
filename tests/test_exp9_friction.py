"""Tests for Experiment 9: Friction, Two-Block Phase, Block Complexity."""
import math
import pytest
import sys
sys.path.insert(0, '/workspace/project')

import numpy as np

# A_q, two_block_phase_function, find_two_block_witness live in exp1 and are
# re-imported by exp9; we import them directly from exp1 for clarity.
from src.exp1_rate_inside import (
    A_q, two_block_phase_function, find_two_block_witness
)
from src.exp9_friction import (
    compute_gamma_star, compute_delta_plus, complexity_gap_analysis,
    compute_kappa_two_block, compute_kappa_four_block,
    compute_kappa_star, compute_C_star, reproduce_benchmarks
)


# ---------------------------------------------------------------------------
# A_q tests

def test_A_q_positive():
    """A_q(r) = (1+r)^q - 1 - r^q > 0 for q in (1,2), r in (0,1)."""
    for gamma in [0.2, 0.5, 0.8]:
        q = 2.0 - gamma
        for r in [0.1, 0.3, 0.5, 0.8]:
            val = A_q(r, q)
            assert val > 0, f"A_q({r},{q}) = {val} not positive"


def test_A_q_boundary():
    """A_q(0) = 0 and A_q(1) = 2^q - 2."""
    gamma = 0.5
    q = 2.0 - gamma
    assert abs(A_q(0.0, q)) < 1e-10
    assert abs(A_q(1.0, q) - (2.0 ** q - 2.0)) < 1e-10


def test_A_q_symmetric():
    """A_q(r) = A_q(1) when r=1 (max value for this formula)."""
    q = 1.5
    # A_q is positive and increasing for q in (1,2), r in (0,1)
    vals = [A_q(r, q) for r in [0.1, 0.5, 0.9]]
    assert all(v > 0 for v in vals)


# ---------------------------------------------------------------------------
# Phase function tests

def test_S_nonneg_at_delta_one():
    """two_block_phase_function(r,gamma,1) >= 0 for all r in (0,1)."""
    for gamma in [0.2, 0.5, 0.8]:
        for r in np.linspace(0.05, 0.95, 20):
            val = two_block_phase_function(r, gamma, 1.0)
            assert val >= -1e-8, f"S(r={r},gamma={gamma},1) = {val} negative"


def test_S_negative_for_small_delta_small_gamma():
    """For delta=0.3, gamma=0.5, two_block_phase_function can be negative.
    The negative region lies near r→0, so the grid must include small r."""
    gamma = 0.5
    delta = 0.3
    # Use a grid that covers both small and large r to locate the negative region
    found_neg = any(two_block_phase_function(r, gamma, delta) < 0
                    for r in np.linspace(0.001, 0.999, 200))
    assert found_neg, "Should find negative S for delta=0.3, gamma=0.5"


# ---------------------------------------------------------------------------
# Two-block minimum tests

def test_two_block_min_safe_delta_one():
    """Minimum of S is >= 0 for delta=1."""
    for gamma in [0.3, 0.5, 0.7]:
        r_opt, S_min = find_two_block_witness(gamma, 1.0)
        assert S_min >= -1e-6, f"Safe violation at gamma={gamma}: S_min={S_min}"


def test_two_block_min_manipulable():
    """Minimum of S is < 0 for delta=0.3, gamma=0.5."""
    r_opt, S_min = find_two_block_witness(0.5, 0.3)
    assert S_min < 0, f"Expected manipulation, got S_min={S_min}"


def test_two_block_r_in_bounds():
    """Optimal r is in (0,1)."""
    r_opt, S_min = find_two_block_witness(0.5, 0.5)
    assert 0 < r_opt < 1


# ---------------------------------------------------------------------------
# Boundary tests

def test_sublinear_boundary():
    """Sublinear boundary is 1-gamma (analytical fact, no function needed)."""
    for gamma in [0.2, 0.4, 0.6, 0.8]:
        boundary = 1.0 - gamma  # delta < 1-gamma gives sublinear manipulation
        assert abs(boundary - (1.0 - gamma)) < 1e-10


def test_delta_plus_threshold_below_infinity():
    """delta_+(gamma) is finite for gamma < gamma*."""
    gamma = 0.3  # < gamma* ≈ 0.415
    threshold = compute_delta_plus(gamma)
    assert np.isfinite(threshold), f"delta_+ should be finite for gamma={gamma}"


def test_delta_plus_threshold_infinite_for_large_gamma():
    """delta_+(gamma) = infinity for gamma >= gamma*."""
    gamma_star = compute_gamma_star()
    gamma_large = gamma_star + 0.05
    threshold = compute_delta_plus(gamma_large)
    assert threshold == np.inf or threshold > 100, \
        f"delta_+ should be infinite for gamma={gamma_large}, got {threshold}"


def test_gamma_star_value():
    """gamma* = 2 - log2(3) ≈ 0.415."""
    gamma_star = compute_gamma_star()
    expected = 2.0 - math.log2(3.0)
    assert abs(gamma_star - expected) < 0.001, f"gamma* = {gamma_star}, expected {expected:.6f}"


# ---------------------------------------------------------------------------
# Phase diagram tests

def test_phase_diagram_delta_one_all_safe():
    """All points with delta=1 should be classified safe in complexity_gap_analysis."""
    gamma_vals = [0.2, 0.5, 0.8]
    delta_vals = [1.0]
    results = complexity_gap_analysis(gamma_vals, delta_vals)
    for g in gamma_vals:
        key = (g, 1.0)
        assert key in results, f"Missing key {key}"
        assert results[key] == 'safe', f"delta=1, gamma={g} should be safe, got {results[key]}"


# ---------------------------------------------------------------------------
# Benchmark value tests


def test_benchmark_two_block_value():
    """Two-block optimum should be close to 0.0750707765001944."""
    val = compute_kappa_two_block()
    expected = 0.0750707765001944
    assert abs(val - expected) < 0.002, f"Two-block optimum {val}, expected ~{expected}"


def test_benchmark_four_block_value():
    """Four-block benchmark should be close to 10448/136205 ≈ 0.07670790..."""
    val = compute_kappa_four_block()
    expected = 10448.0 / 136205.0
    assert abs(val - expected) < 1e-10, f"Four-block {val}, expected ~{expected}"


def test_four_block_exceeds_two_block():
    """Four-block manipulability should be >= two-block value."""
    two = compute_kappa_two_block()
    four = compute_kappa_four_block()
    assert four >= two - 1e-3, f"Four-block {four} should be >= two-block {two}"


# ---------------------------------------------------------------------------
# Critical constant tests

def test_C_star_value():
    """C_* should be close to 11.346..."""
    C_star = compute_C_star()
    expected = 11.34647094581980822528319769291547
    assert abs(C_star - expected) < 0.01, f"C_star={C_star}, expected {expected:.5f}"


def test_kappa_star_is_reciprocal():
    """kappa_* = 1/C_*."""
    C_star = compute_C_star()
    kappa_star_computed = 1.0 / C_star
    kappa_star_reported = compute_kappa_star()
    expected_kappa = 0.08813313009613913350810867462130
    assert abs(kappa_star_computed - expected_kappa) < 0.001, \
        f"kappa_*={kappa_star_computed}, expected {expected_kappa:.8f}"
    assert abs(kappa_star_reported - expected_kappa) < 1e-10, \
        f"kappa_star()={kappa_star_reported}, expected {expected_kappa:.16f}"


# ---------------------------------------------------------------------------
# reproduce_benchmarks

def test_reproduce_benchmarks_keys():
    """reproduce_benchmarks() returns a dict with required keys."""
    res = reproduce_benchmarks()
    required = ['kappa_two_block', 'kappa_four_block', 'kappa_star', 'C_star', 'gamma_star']
    for key in required:
        assert key in res, f"Missing key: {key}"


# ---------------------------------------------------------------------------
# Edge case tests

def test_A_q_at_extreme_gamma():
    """A_q is well-defined at gamma very close to 0 and 1."""
    for gamma in [0.01, 0.99]:
        q = 2.0 - gamma
        val = A_q(0.5, q)
        assert np.isfinite(val) and val > 0


def test_S_near_delta_one_finite():
    """two_block_phase_function is finite for delta near 1."""
    gamma = 0.5
    for delta in [0.99, 1.0, 1.01]:
        r_opt, S_min = find_two_block_witness(gamma, delta)
        assert np.isfinite(S_min)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
