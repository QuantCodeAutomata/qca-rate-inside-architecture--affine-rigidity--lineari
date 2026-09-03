"""Tests for Experiment 5: LICM and Prony Kernels."""
import pytest
import sys
sys.path.insert(0, '/workspace/project')
import numpy as np

from src.exp5_prony import (
    classify_two_mode, analyze_example_6_8, verify_proposition_6_10
)


def test_classify_two_mode_safe_positive():
    """Both-positive Prony coefficients should be safe."""
    g, a1, a2, lam1, lam2 = 1.0, 1.0, 1.0, 1.0, 2.0
    result = classify_two_mode(g, a1, a2, lam1, lam2)
    assert result["safe"], f"Expected safe, got {result}"


def test_classify_two_mode_identity_gate():
    """M0 < 0 => unsafe (identity gate fails)."""
    # a1*lambda2 + a2*lambda1 < 0
    g, a1, a2, lam1, lam2 = 1.0, -5.0, 1.0, 1.0, 2.0
    result = classify_two_mode(g, a1, a2, lam1, lam2)
    # With very negative a1, M0 = a1*lam2 + a2*lam1 = -10+1 = -9 < 0 => unsafe
    assert not result["safe"], f"Expected unsafe with M0<0, got {result}"


def test_example_6_8_safe():
    """Example 6.8 kernel G=1+e^{-t}-(1/8)e^{-2t} should be universally safe."""
    result = analyze_example_6_8()
    # 'classification' key holds the dict from classify_two_mode, which has 'safe'
    assert result["classification"]["safe"], f"Example 6.8 should be safe: {result}"


def test_example_6_8_nu():
    """Example 6.8 inverse zero nu should be 7/3."""
    result = analyze_example_6_8()
    assert abs(result["nu"] - 7.0/3.0) < 0.01, f"nu={result['nu']}, expected 7/3"


def test_example_6_8_M0():
    """Example 6.8 M0 should be 15/8."""
    result = analyze_example_6_8()
    assert abs(result["M0"] - 15.0/8.0) < 0.01, f"M0={result['M0']}, expected 15/8"


def test_example_6_8_M_inf():
    """Example 6.8 M_infty should be 3/4."""
    result = analyze_example_6_8()
    # Key is 'M_infty' in the source
    assert abs(result["M_infty"] - 3.0/4.0) < 0.01, f"M_infty={result['M_infty']}, expected 3/4"


def test_proposition_6_10_safe():
    """Proposition 6.10 three-mode signed tail should be safe (completely positive)."""
    result = verify_proposition_6_10()
    # Key is 'completely_positive' in the source
    assert result["completely_positive"], f"Proposition 6.10 kernel should be safe: {result}"


def test_classify_equal_lambdas():
    """Edge case: lam1 = lam2 => combine coefficients."""
    g, a1, a2, lam = 1.0, 0.5, 0.5, 1.0
    result = classify_two_mode(g, a1, a2, lam, lam)
    # a1+a2 = 1.0 >= 0, so safe
    assert result["safe"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
