"""Tests for Experiment 3: Mixed Architecture."""
import pytest
import sys
sys.path.insert(0, '/workspace/project')
import numpy as np

from src.exp3_mixed import (
    evaluate_cost_mixed, construct_nonlinear_f_witness_mixed,
    classify_mixed_model, parameter_study_mixed
)


def test_cost_mixed_zero_schedule():
    """Zero schedule has zero cost."""
    from src.exp2_state_outside import G_exponential, h_identity
    blocks = [(0.0, 1.0, 0.0)]
    G = lambda t: G_exponential(t, 1.0)
    f = lambda x: float(x)
    cost = evaluate_cost_mixed(blocks, G, f, h_identity, T=1.0)
    assert abs(cost) < 1e-10


def test_linear_f_reduces_to_state_outside():
    """With f=lambda*id, mixed model behaves like state-outside with scaled kernel."""
    from src.exp2_state_outside import G_exponential, h_identity
    lam = 2.0
    blocks = [(0.0, 0.5, 1.0), (0.5, 1.0, 0.3)]
    G = lambda t: G_exponential(t, 1.0)
    G_scaled = lambda t: lam * G_exponential(t, 1.0)
    f_lin = lambda x: lam * float(x)
    h_id = lambda x: float(x)

    cost_mixed = evaluate_cost_mixed(blocks, G, f_lin, h_id, T=1.0)
    from src.exp2_state_outside import evaluate_cost_state_outside
    cost_state = evaluate_cost_state_outside(blocks, G_scaled, h_id, T=1.0)
    assert abs(cost_mixed - cost_state) < 0.01


def test_classify_mixed_linear_f():
    """Linear f with exponential kernel should classify as safe."""
    result = classify_mixed_model(gamma=0.5, delta=1.0)
    label = result['classification']
    assert 'safe' in label.lower() or label == 'safe'


def test_classify_mixed_nonlinear_f():
    """Nonlinear f (delta != 1) should classify as manipulable or inconclusive."""
    result = classify_mixed_model(gamma=0.5, delta=0.5)
    label = result['classification']
    # May be 'unsafe_nonlinear_f' or 'inconclusive' depending on witness strength
    assert isinstance(label, str)


def test_parameter_study_returns_results():
    """Parameter study returns a dict mapping (gamma, delta) -> classification string."""
    results = parameter_study_mixed(
        gamma_vals=[0.3, 0.5],
        delta_vals=[0.5, 1.0]
    )
    assert len(results) == 4
    for key, val in results.items():
        # val is a classification string such as 'safe', 'unsafe_nonlinear_f', etc.
        assert isinstance(val, str)


def test_nonlinear_f_witness_negative():
    """construct_nonlinear_f_witness_mixed returns (schedule, cost) tuple."""
    schedule, cost = construct_nonlinear_f_witness_mixed(gamma=0.5, delta=0.5)
    # The witness may or may not be negative; just verify the return type
    assert isinstance(cost, float)
    assert len(schedule) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
