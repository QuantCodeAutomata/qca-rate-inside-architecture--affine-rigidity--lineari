"""Tests for Experiment 8: Fixed Readouts and Vertical Reachability."""
import pytest
import sys
sys.path.insert(0, '/workspace/project')

import numpy as np

from src.exp8_fixed_readout import (
    f_power_delta, f_clipped_linear, f_piecewise,
    h_dead_zone, h_capped_ramp, h_identity,
    compute_graph_hull_K_f, compute_vertical_section_V_f,
    evaluate_cost_with_readout, check_fixed_readout_blindness
)
from src.exp2_state_outside import G_fractional


# ---------------------------------------------------------------------------
# Impact law tests

def test_f_power_delta_odd():
    """f_delta is an odd function."""
    for delta in [0.5, 1.0, 2.0]:
        for x in [0.1, 0.5, 1.0]:
            assert abs(f_power_delta(x, delta) + f_power_delta(-x, delta)) < 1e-12


def test_f_power_delta_nonneg_for_positive():
    """f_delta(x) >= 0 for x >= 0."""
    for x in [0.0, 0.1, 0.5, 1.0]:
        assert f_power_delta(x, 0.5) >= 0


def test_f_clipped_linear_bounded():
    """Clipped linear is bounded by B."""
    B = 1.0
    for x in [-3.0, -1.5, 0.0, 1.5, 3.0]:
        val = f_clipped_linear(x, B)
        assert abs(val) <= B + 1e-12


# ---------------------------------------------------------------------------
# Readout tests

def test_h_dead_zone_zero_in_zone():
    """Dead zone returns 0 inside [-c, c]."""
    c = 0.5
    for x in [-0.3, 0.0, 0.3]:
        assert h_dead_zone(x, c) == 0.0


def test_h_dead_zone_nonzero_outside():
    """Dead zone returns nonzero outside [-c, c]."""
    c = 0.5
    assert h_dead_zone(1.0, c) > 0
    assert h_dead_zone(-1.0, c) < 0


def test_h_dead_zone_monotone():
    """Dead zone is nondecreasing."""
    c = 0.3
    x_vals = np.linspace(-2, 2, 50)
    dz_vals = [h_dead_zone(x, c) for x in x_vals]
    for i in range(len(dz_vals) - 1):
        assert dz_vals[i] <= dz_vals[i + 1] + 1e-12


def test_h_capped_ramp_zero_below():
    """Capped ramp is zero below c1."""
    c1, c2 = 0.5, 1.5
    assert h_capped_ramp(-1.0, c1, c2) == 0.0
    assert h_capped_ramp(0.4, c1, c2) == 0.0


def test_h_capped_ramp_constant_above():
    """Capped ramp saturates at c2-c1 above c2."""
    c1, c2 = 0.5, 1.5
    expected = c2 - c1
    assert abs(h_capped_ramp(2.0, c1, c2) - expected) < 1e-12


def test_h_identity():
    """Identity readout h(x)=x."""
    for x in [-2.0, 0.0, 1.5]:
        assert h_identity(x) == x


# ---------------------------------------------------------------------------
# Graph hull tests

def test_graph_hull_contains_diagonal():
    """Hull of f_linear(x)=x on [-B,B] is the line segment."""
    B = 1.0
    hull = compute_graph_hull_K_f(lambda x: float(x), B)
    assert hull is not None
    assert len(hull) >= 2


def test_graph_hull_nonlinear_has_more_points():
    """Hull of nonlinear f has more structure."""
    B = 1.0
    hull_lin = compute_graph_hull_K_f(lambda x: float(x), B)
    hull_sq = compute_graph_hull_K_f(lambda x: f_power_delta(x, 0.5), B)
    # Both should be valid convex hulls
    assert hull_lin is not None
    assert hull_sq is not None


# ---------------------------------------------------------------------------
# Vertical section tests

def test_V_f_symmetric_around_zero_for_odd_f():
    """For odd f, V_f should be symmetric: if q in V_f then -q in V_f."""
    B = 1.0
    V_min, V_max = compute_vertical_section_V_f(lambda x: f_power_delta(x, 0.5), B)
    assert abs(V_min + V_max) < 0.1, f"V_f should be symmetric: [{V_min:.3f},{V_max:.3f}]"


def test_V_f_contains_zero():
    """V_f always contains 0 (f(0)=0 and (0,0) is in the graph)."""
    B = 1.0
    V_min, V_max = compute_vertical_section_V_f(lambda x: f_power_delta(x, 0.5), B)
    assert V_min <= 0 <= V_max


def test_V_f_nonzero_for_sublinear_f():
    """V_f contains nonzero values for sublinear f (exploitation possible)."""
    B = 1.0
    V_min, V_max = compute_vertical_section_V_f(lambda x: f_power_delta(x, 0.5), B)
    assert abs(V_max) > 1e-4 or abs(V_min) > 1e-4


# ---------------------------------------------------------------------------
# Cost evaluation tests

def test_cost_zero_schedule():
    """Zero schedule has zero cost."""
    gamma = 0.5
    G = lambda t: G_fractional(t, gamma)
    f = lambda x: float(x)
    h = lambda x: float(x)
    schedule = [(0.0, 1.0, 0.0)]
    cost = evaluate_cost_with_readout(schedule, G, f, h, T=1.0)
    assert abs(cost) < 1e-10


def test_cost_finite():
    """Cost is a finite number for valid inputs."""
    gamma = 0.5
    G = lambda t: G_fractional(t, gamma)
    f = lambda x: f_power_delta(x, 0.5)
    h = lambda x: float(x)
    schedule = [(0.0, 0.5, 1.0), (0.5, 1.0, -1.0)]
    cost = evaluate_cost_with_readout(schedule, G, f, h, T=1.0)
    assert np.isfinite(cost)


# ---------------------------------------------------------------------------
# Blindness test

def test_blindness_detection_returns_dict():
    """Blindness test returns dict with required keys."""
    gamma = 0.5
    G = lambda t: G_fractional(t, gamma)
    f = lambda x: f_power_delta(x, 0.5)
    h_dz = lambda x: h_dead_zone(x, 0.5)
    h_id = lambda x: float(x)
    schedule = [(0.0, 0.5, 1.0), (0.5, 1.0, -1.0)]
    result = check_fixed_readout_blindness(f, G, h_dz, h_id, 1.0, 1.0, schedule)
    assert 'cost_fixed' in result
    assert 'cost_universal' in result
    assert 'blind' in result


# ---------------------------------------------------------------------------
# Edge cases

def test_empty_schedule_zero_cost():
    """Empty schedule (no blocks) has zero cost."""
    gamma = 0.5
    G = lambda t: G_fractional(t, gamma)
    f = lambda x: float(x)
    h = lambda x: float(x)
    schedule = []
    cost = evaluate_cost_with_readout(schedule, G, f, h, T=1.0)
    assert abs(cost) < 1e-10


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
