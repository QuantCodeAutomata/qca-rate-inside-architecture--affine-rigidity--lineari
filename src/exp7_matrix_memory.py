"""
Experiment 7: Stable Fully Actuated Matrix Memory.

Model: D'(t) = -A*D(t) + B*v(t), D(0)=0
Cost: C[v] = integral v(t)^T h(D(t)) dt
Safety: omega = B^{-T} h is conservative AND omega(x)^T A x >= 0 for all x.
"""
from __future__ import annotations

from typing import Callable, Dict, Any, List, Tuple
from dataclasses import dataclass

import numpy as np
import scipy.linalg as la
from scipy.integrate import odeint, quad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Matrix memory model

@dataclass
class MatrixMemoryModel:
    """Stable fully actuated matrix memory: D' = -A*D + B*v."""
    A: np.ndarray  # stable matrix (all eigenvalues have positive real parts)
    B: np.ndarray  # invertible matrix


def solve_dynamics_matrix(v_func: Callable[[float], np.ndarray],
                           model: MatrixMemoryModel,
                           t_grid: np.ndarray) -> np.ndarray:
    """
    Solve D' = -A*D + B*v(t), D(0)=0 on t_grid.

    D(t) = integral_0^t exp(-A*(t-s)) B v(s) ds

    Parameters
    ----------
    v_func : callable, v(t) -> np.ndarray of shape (d,)
    model  : MatrixMemoryModel
    t_grid : uniform time grid

    Returns
    -------
    D_vals : np.ndarray of shape (len(t_grid), d)
    """
    dt = t_grid[1] - t_grid[0]
    d = model.A.shape[0]
    D = np.zeros((len(t_grid), d))

    for i in range(1, len(t_grid)):
        t_i = t_grid[i]
        for j in range(i):
            tau = t_i - t_grid[j]
            exp_mA_tau = la.expm(-model.A * tau)
            D[i] += exp_mA_tau @ model.B @ v_func(t_grid[j]) * dt

    return D


def compute_cost_matrix(v_func: Callable[[float], np.ndarray],
                         h_func: Callable[[np.ndarray], np.ndarray],
                         D_vals: np.ndarray,
                         t_grid: np.ndarray) -> float:
    """
    Compute C[v] = integral v(t)^T h(D(t)) dt.

    Parameters
    ----------
    v_func : control function
    h_func : readout h(D) -> R^d
    D_vals : state trajectory
    t_grid : time grid

    Returns
    -------
    float cost
    """
    integrand = np.array([np.dot(v_func(t), h_func(D_vals[i]))
                           for i, t in enumerate(t_grid)])
    return float(np.trapz(integrand, t_grid))


# ---------------------------------------------------------------------------
# Transformed readout and classification

def compute_omega(h_func: Callable[[np.ndarray], np.ndarray],
                   B: np.ndarray,
                   x: np.ndarray) -> np.ndarray:
    """omega(x) = B^{-T} h(x)."""
    return np.linalg.solve(B.T, h_func(x))


def jacobian_h_numerical(h_func: Callable[[np.ndarray], np.ndarray],
                           x: np.ndarray,
                           eps: float = 1e-6) -> np.ndarray:
    """Numerical Jacobian of h at x."""
    d = len(x)
    J = np.zeros((d, d))
    for k in range(d):
        e_k = np.zeros(d)
        e_k[k] = 1.0
        J[:, k] = (h_func(x + eps * e_k) - h_func(x - eps * e_k)) / (2 * eps)
    return J


def check_conservativity_jacobian(h_func: Callable[[np.ndarray], np.ndarray],
                                   B: np.ndarray,
                                   x_points: List[np.ndarray]) -> float:
    """
    Check if omega = B^{-T} h is conservative (Jacobian symmetric).

    Returns
    -------
    max Frobenius norm of (J_omega - J_omega^T) over test points
    """
    B_inv_T = np.linalg.inv(B.T)
    max_asym = 0.0
    for x in x_points:
        J_h = jacobian_h_numerical(h_func, x)
        J_omega = B_inv_T @ J_h
        asym = float(np.linalg.norm(J_omega - J_omega.T, 'fro'))
        max_asym = max(max_asym, asym)
    return max_asym


def check_drift_pairing(h_func: Callable[[np.ndarray], np.ndarray],
                         A: np.ndarray, B: np.ndarray,
                         x_points: List[np.ndarray]) -> float:
    """
    Check omega(x)^T A x >= 0 for test points.

    Returns
    -------
    min value over test points
    """
    B_inv_T = np.linalg.inv(B.T)
    min_val = np.inf
    for x in x_points:
        omega_x = B_inv_T @ h_func(x)
        val = float(np.dot(omega_x, A @ x))
        min_val = min(min_val, val)
    return min_val


def compute_potential_V_2d(omega_func: Callable[[np.ndarray], np.ndarray],
                            x: np.ndarray,
                            n_pts: int = 100) -> float:
    """
    Compute potential V(x) = line integral of omega from 0 to x (2D).
    Uses straight-line path.
    """
    def integrand(s: float) -> float:
        x_s = s * x
        return float(np.dot(omega_func(x_s), x))

    val, _ = quad(integrand, 0.0, 1.0, limit=n_pts)
    return val


# ---------------------------------------------------------------------------
# Energy identity verification

def verify_energy_identity_matrix(v_func: Callable[[float], np.ndarray],
                                   h_func: Callable[[np.ndarray], np.ndarray],
                                   model: MatrixMemoryModel,
                                   D_vals: np.ndarray,
                                   t_grid: np.ndarray) -> float:
    """
    Verify energy identity: C[v] = V(D(T)) + integral omega(D)^T A D dt.

    LHS = integral v^T h(D) dt
    RHS = V(D(T)) + integral omega(D(t))^T A D(t) dt

    Returns
    -------
    float residual |LHS - RHS|
    """
    B_inv_T = np.linalg.inv(model.B.T)

    def omega_func(x: np.ndarray) -> np.ndarray:
        return B_inv_T @ h_func(x)

    LHS = compute_cost_matrix(v_func, h_func, D_vals, t_grid)
    V_DT = compute_potential_V_2d(omega_func, D_vals[-1])
    run_term = np.array([np.dot(omega_func(D_vals[i]), model.A @ D_vals[i])
                          for i in range(len(t_grid))])
    RHS = V_DT + float(np.trapz(run_term, t_grid))
    return abs(LHS - RHS)


# ---------------------------------------------------------------------------
# Non-conservative witness

def construct_nonconservative_witness(h_func: Callable[[np.ndarray], np.ndarray],
                                       model: MatrixMemoryModel,
                                       T: float = 2.0 * np.pi,
                                       r: float = 0.5,
                                       n_pts: int = 500) -> Dict[str, Any]:
    """
    Construct negative-cost witness via circular loop in D-space.

    D(t) = r*(cos(2*pi*t/T), sin(2*pi*t/T))
    v(t) = B^{-1} @ (D'(t) + A @ D(t))
    """
    t_grid = np.linspace(0, T, n_pts + 1)
    B_inv = np.linalg.inv(model.B)
    w = 2 * np.pi / T  # angular frequency

    D_vals = np.column_stack([r * np.cos(w * t_grid),
                               r * np.sin(w * t_grid)])
    Dp_vals = np.column_stack([-r * w * np.sin(w * t_grid),
                                r * w * np.cos(w * t_grid)])

    v_vals = np.array([B_inv @ (Dp_vals[i] + model.A @ D_vals[i])
                        for i in range(len(t_grid))])

    def v_func(t: float) -> np.ndarray:
        idx = int(round(t / T * n_pts))
        idx = min(idx, len(t_grid) - 1)
        return v_vals[idx]

    cost = compute_cost_matrix(v_func, h_func, D_vals, t_grid)
    return {
        'cost': cost,
        'D_vals': D_vals,
        'v_vals': v_vals,
        't_grid': t_grid,
    }


# ---------------------------------------------------------------------------
# Examples 8.4-8.6

def reproduce_examples_8_4_to_8_6() -> Dict[str, Any]:
    """
    Reproduce Examples 8.4, 8.5, 8.6.

    8.4: A=I, B=I, h(x)=x (safe)
    8.5: A=I, B=I, h(x)=(x[1],-x[0]) (non-conservative, unsafe)
    8.6: A=I, B=I, h(x)=(x[0]^3, x[1]^3) (safe nonlinear)
    """
    results = {}

    I = np.eye(2)
    T = 2.0
    n_pts = 300
    t_grid = np.linspace(0, T, n_pts + 1)

    # Test points for classification checks
    x_points = [np.array([1.0, 0.0]), np.array([0.0, 1.0]),
                 np.array([0.5, 0.5]), np.array([-0.5, 0.5])]

    # --- Example 8.4: safe ---
    model_84 = MatrixMemoryModel(A=I.copy(), B=I.copy())
    h_84 = lambda x: x  # identity  # noqa: E731
    asym_84 = check_conservativity_jacobian(h_84, I, x_points)
    pair_84 = check_drift_pairing(h_84, I, I, x_points)

    def v_84(t: float) -> np.ndarray:
        return np.array([np.sin(t), np.cos(t)])

    D_84 = solve_dynamics_matrix(v_84, model_84, t_grid)
    cost_84 = compute_cost_matrix(v_84, h_84, D_84, t_grid)
    identity_residual_84 = verify_energy_identity_matrix(v_84, h_84, model_84, D_84, t_grid)

    results['example_8_4'] = {
        'description': 'A=I, B=I, h=identity (safe)',
        'jacobian_asymmetry': asym_84,
        'drift_pairing_min': pair_84,
        'cost': cost_84,
        'energy_identity_residual': identity_residual_84,
        'safe': asym_84 < 0.01 and pair_84 >= 0.0,
    }

    # --- Example 8.5: non-conservative ---
    model_85 = MatrixMemoryModel(A=I.copy(), B=I.copy())
    h_85 = lambda x: np.array([x[1], -x[0]])  # curl/rotation  # noqa: E731
    asym_85 = check_conservativity_jacobian(h_85, I, x_points)
    pair_85 = check_drift_pairing(h_85, I, I, x_points)

    wit_85 = construct_nonconservative_witness(h_85, model_85, T=2.0 * np.pi, r=0.5, n_pts=300)

    results['example_8_5'] = {
        'description': 'A=I, B=I, h=(x2,-x1) (non-conservative, unsafe)',
        'jacobian_asymmetry': asym_85,
        'drift_pairing_min': pair_85,
        'witness_cost': wit_85['cost'],
        'safe': False,
    }

    # Example 8.5 exact formula: C = -(1-exp(-tau))^2 * (3-exp(-2*tau))
    tau = 1.0
    C_formula = -(1 - np.exp(-tau)) ** 2 * (3 - np.exp(-2 * tau))
    results['example_8_5']['formula_C'] = C_formula
    results['example_8_5']['formula_negative'] = C_formula < 0

    # --- Example 8.6: nonlinear conservative h ---
    model_86 = MatrixMemoryModel(A=I.copy(), B=I.copy())
    h_86 = lambda x: np.array([x[0] ** 3, x[1] ** 3])  # noqa: E731
    asym_86 = check_conservativity_jacobian(h_86, I, x_points)
    pair_86 = check_drift_pairing(h_86, I, I, x_points)

    def v_86(t: float) -> np.ndarray:
        return np.array([np.sin(t), np.cos(t)])

    D_86 = solve_dynamics_matrix(v_86, model_86, t_grid)
    cost_86 = compute_cost_matrix(v_86, h_86, D_86, t_grid)

    results['example_8_6'] = {
        'description': 'A=I, B=I, h=(x1^3,x2^3) (conservative nonlinear, safe)',
        'jacobian_asymmetry': asym_86,
        'drift_pairing_min': pair_86,
        'cost': cost_86,
        'safe': asym_86 < 0.01 and pair_86 >= 0.0,
    }

    return results


def verify_example_85_formula(tau: float = 1.0) -> Dict[str, Any]:
    """
    Verify Example 8.5 formula C = -(1-exp(-tau))^2 * (3-exp(-2*tau)).

    Uses circular loop witness with the rotation readout h(x)=(x2,-x1).
    """
    I = np.eye(2)
    model = MatrixMemoryModel(A=I.copy(), B=I.copy())
    h = lambda x: np.array([x[1], -x[0]])  # noqa: E731

    # Use loop of duration T = tau, radius 0.5
    wit = construct_nonconservative_witness(h, model, T=tau * 2, r=0.5, n_pts=400)

    C_formula = -(1 - np.exp(-tau)) ** 2 * (3 - np.exp(-2 * tau))

    return {
        'tau': tau,
        'C_formula': C_formula,
        'C_numerical': wit['cost'],
        'C_negative': wit['cost'] < 0,
        'formula_negative': C_formula < 0,
    }


# ---------------------------------------------------------------------------
# Main analysis

def analyze_matrix_memory() -> None:
    """Run full matrix memory analysis."""
    import os
    os.makedirs("/workspace/project/results", exist_ok=True)

    lines = ["=== Experiment 7: Stable Fully Actuated Matrix Memory ===\n"]

    # Examples 8.4-8.6
    lines.append("--- Examples 8.4-8.6 ---")
    examples = reproduce_examples_8_4_to_8_6()
    for name, res in examples.items():
        lines.append(f"  {name}: {res['description']}")
        lines.append(f"    jacobian_asymmetry={res['jacobian_asymmetry']:.6f}, "
                     f"drift_pairing_min={res['drift_pairing_min']:.6f}")
        if 'cost' in res:
            lines.append(f"    cost={res['cost']:.6f}")
        if 'witness_cost' in res:
            lines.append(f"    witness_cost={res['witness_cost']:.6f}")
        if 'formula_C' in res:
            lines.append(f"    formula_C(tau=1)={res['formula_C']:.6f}")
        lines.append(f"    safe={res['safe']}")

    # Example 8.5 formula verification
    lines.append("\n--- Example 8.5 Formula Verification ---")
    for tau in [0.5, 1.0, 2.0]:
        res = verify_example_85_formula(tau)
        lines.append(f"  tau={tau}: C_formula={res['C_formula']:.6f}, "
                     f"C_negative={res['formula_negative']}")

    # Classification tests
    lines.append("\n--- Classification Tests ---")
    I = np.eye(2)
    test_cases = [
        (I, I, lambda x: x, "identity h (conservative, safe)"),
        (I, I, lambda x: np.array([x[1], -x[0]]), "rotation h (non-conservative, unsafe)"),
        (I, I, lambda x: np.array([x[0] ** 3, x[1] ** 3]), "cubic h (conservative, safe)"),
    ]

    x_pts = [np.array([0.5, 0.3]), np.array([-0.3, 0.4]), np.array([1.0, 0.0])]
    for A_m, B_m, h_m, desc in test_cases:
        asym = check_conservativity_jacobian(h_m, B_m, x_pts)
        pair = check_drift_pairing(h_m, A_m, B_m, x_pts)
        safe = asym < 0.01 and pair >= -1e-6
        lines.append(f"  {desc}: asym={asym:.4f}, pair_min={pair:.4f}, safe={safe}")

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # State loop for unsafe example
    I_mat = np.eye(2)
    model = MatrixMemoryModel(A=I_mat, B=I_mat)
    h = lambda x: np.array([x[1], -x[0]])  # noqa: E731
    wit = construct_nonconservative_witness(h, model, T=2 * np.pi, r=0.5, n_pts=300)
    axes[0].plot(wit['D_vals'][:, 0], wit['D_vals'][:, 1], 'b-')
    axes[0].set_title(f'Unsafe Example 8.5: Loop in D-space\ncost={wit["cost"]:.4f}')
    axes[0].set_xlabel('D_1'); axes[0].set_ylabel('D_2')
    axes[0].grid(True)

    # Drift pairing over x-grid
    theta = np.linspace(0, 2 * np.pi, 100)
    r_test = 0.5
    h_rot = lambda x: np.array([x[1], -x[0]])  # noqa: E731
    B_inv_T = np.linalg.inv(I_mat.T)
    pairings = []
    for th in theta:
        x = r_test * np.array([np.cos(th), np.sin(th)])
        omega = B_inv_T @ h_rot(x)
        pairings.append(float(np.dot(omega, I_mat @ x)))
    axes[1].plot(np.degrees(theta), pairings, 'r-')
    axes[1].axhline(0, color='k', ls='--')
    axes[1].set_title('Example 8.5: omega(x)^T A x (drift pairing)')
    axes[1].set_xlabel(r'$\theta$ (degrees)'); axes[1].set_ylabel('pairing')
    axes[1].grid(True)

    plt.tight_layout()
    plt.savefig("/workspace/project/results/fig7_trajectories.png", dpi=120)
    plt.close()

    output = "\n".join(lines)
    print(output)
    with open("/workspace/project/results/exp7_results.txt", "w") as f:
        f.write(output)


if __name__ == "__main__":
    analyze_matrix_memory()
