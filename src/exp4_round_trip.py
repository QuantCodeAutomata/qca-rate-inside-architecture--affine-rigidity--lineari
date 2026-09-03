"""
Experiment 4: Round-Trip Safety versus All-Input Safety.

Implements remote compensation theorem and storage quotient.
"""
from __future__ import annotations

import math
from typing import Callable, List, Tuple, Dict, Any

import numpy as np
from scipy.integrate import quad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.exp2_state_outside import G_exponential, G_signed

Schedule = List[Tuple[float, float, float]]


# ---------------------------------------------------------------------------
# Kernel families

def G_prony(t: float, g: float, coeffs: List[float],
             rates: List[float]) -> float:
    """
    Prony kernel: G(t) = g + sum_j a_j * exp(-lambda_j * t).
    """
    if t < 0:
        return 0.0
    val = g
    for a, lam in zip(coeffs, rates):
        val += a * math.exp(-lam * t)
    return val


def G_fractional_truncated(t: float, gamma: float, T_max: float = 20.0) -> float:
    """Fractional kernel truncated to [0, T_max]."""
    if t <= 0 or t > T_max:
        return 0.0
    return t ** (-gamma)


def tail_norm(G_func: Callable[[float], float], R: float,
               T_max: float = 30.0, n_pts: int = 500) -> float:
    """
    eta_G(R) = ess sup_{t>=R} |G(t)| estimated numerically.
    """
    t_vals = np.linspace(R, T_max, n_pts)
    return float(np.max(np.abs([G_func(t) for t in t_vals])))


# ---------------------------------------------------------------------------
# Readout functions and primitives

def h_identity(x: float) -> float:
    return float(x)


def h_power(x: float, p: float) -> float:
    """h(x) = sgn(x)*|x|^p."""
    if x == 0:
        return 0.0
    return float(np.sign(x) * abs(x) ** p)


def F_h_identity(x: float) -> float:
    """F_h(x) = x^2/2 for identity readout."""
    return x ** 2 / 2.0


def F_h_power(x: float, p: float) -> float:
    """F_h(x) = integral_0^x sgn(z)|z|^p dz = |x|^(p+1)/(p+1)."""
    return abs(x) ** (p + 1) / (p + 1)


def F_h_generic(h_func: Callable[[float], float], x: float) -> float:
    """Numerical primitive F_h(x) = integral_0^x h(z) dz."""
    if abs(x) < 1e-14:
        return 0.0
    val, _ = quad(h_func, 0.0, x, limit=200)
    return val


# ---------------------------------------------------------------------------
# Schedule utilities

def compute_volume(schedule: Schedule) -> float:
    """Compute total signed volume of schedule."""
    return sum(r * (b - a) for a, b, r in schedule)


def build_compensated_schedule(base_schedule: Schedule, R: float, L: float) -> Schedule:
    """
    Append a compensating block w_{R,L}(t) = -(m/L)*1_{[R,R+L]}
    so that the total volume of the combined schedule is zero.
    """
    m = compute_volume(base_schedule)
    comp_rate = -m / L
    return list(base_schedule) + [(R, R + L, comp_rate)]


# ---------------------------------------------------------------------------
# Cost evaluation

def evaluate_cost_general(schedule: Schedule, G_func: Callable[[float], float],
                           h_func: Callable[[float], float],
                           T: float, n_pts: int = 600) -> float:
    """
    C[v] = integral_0^T v(t) h((G*v)(t)) dt.
    """
    t_grid = np.linspace(0, T, n_pts + 1)
    dt = T / n_pts

    def v_func(t: float) -> float:
        for a, b, r in schedule:
            if a <= t < b:
                return float(r)
        return 0.0

    v_arr = np.array([v_func(t) for t in t_grid])

    # Causal convolution D(t) = integral_0^t G(t-s) v(s) ds
    D = np.zeros(n_pts + 1)
    for i in range(1, n_pts + 1):
        t_i = t_grid[i]
        for j in range(i):
            tau = t_i - t_grid[j]
            if tau > 1e-12:
                D[i] += G_func(tau) * v_arr[j] * dt

    cost = float(np.trapz(v_arr * np.array([float(h_func(d)) for d in D]), t_grid))
    return cost


# ---------------------------------------------------------------------------
# Cost decomposition

def decompose_compensated_cost(base_schedule: Schedule,
                                G_func: Callable[[float], float],
                                h_func: Callable[[float], float],
                                R: float, L: float,
                                T_max: float, n_pts: int = 600) -> Dict[str, float]:
    """
    Decompose the cost of compensated schedule into components.

    Returns dict with:
    - 'original_cost': C[u]
    - 'remote_block_cost': C[w_{R,L}]
    - 'total_compensated_cost': C[u + w_{R,L}]
    - 'extra_cost': total - original (cross and remote terms)
    """
    T0 = max(b for _, b, _ in base_schedule)
    original = evaluate_cost_general(base_schedule, G_func, h_func, T0, n_pts // 2)

    m = compute_volume(base_schedule)
    comp_rate = -m / L
    remote_schedule = [(R, R + L, comp_rate)]
    remote = evaluate_cost_general(remote_schedule, G_func, h_func, R + L, n_pts // 2)

    full_schedule = build_compensated_schedule(base_schedule, R, L)
    total = evaluate_cost_general(full_schedule, G_func, h_func, R + L, n_pts)

    return {
        'original_cost': original,
        'remote_block_cost': remote,
        'total_compensated_cost': total,
        'extra_cost': total - original,
    }


# ---------------------------------------------------------------------------
# Storage quotient

def storage_quotient(g: float, F_h_func: Callable[[float], float], m: float) -> float:
    """Storage quotient S_{g,h}(m) = F_h(g*m) / g (define 0 when g=0)."""
    if abs(g) < 1e-14:
        return 0.0
    return F_h_func(g * m) / g


# ---------------------------------------------------------------------------
# Convergence study

def convergence_study(base_schedule: Schedule,
                       G_func: Callable[[float], float],
                       h_func: Callable[[float], float],
                       F_h_func: Callable[[float], float],
                       g_perm: float,
                       R_vals: List[float],
                       L_vals: List[float],
                       T_total: float,
                       n_pts: int = 400) -> Dict[str, Any]:
    """
    Study convergence of compensated cost as R, L grow.

    Returns
    -------
    dict with deviations for each (R, L) pair
    """
    m = compute_volume(base_schedule)
    sq = storage_quotient(g_perm, F_h_func, m)
    T0 = max(b for _, b, _ in base_schedule)
    orig = evaluate_cost_general(base_schedule, G_func, h_func, T0, n_pts // 2)

    results = []
    for R in R_vals:
        for L in L_vals:
            T_end = R + L
            full = build_compensated_schedule(base_schedule, R, L)
            total = evaluate_cost_general(full, G_func, h_func, T_end, n_pts)
            theoretical_limit = orig + sq
            deviation = total - theoretical_limit
            results.append({
                'R': R, 'L': L, 'total': total,
                'original': orig, 'storage_quotient': sq,
                'theoretical_limit': theoretical_limit,
                'deviation': deviation,
            })

    return {
        'results': results,
        'original_cost': orig,
        'storage_quotient': sq,
        'mass': m,
    }


# ---------------------------------------------------------------------------
# Main analysis

def analyze_round_trip_safety() -> None:
    """Run round-trip safety analysis."""
    import os
    os.makedirs("/workspace/project/results", exist_ok=True)

    lines = ["=== Experiment 4: Round-Trip vs All-Input Safety ===\n"]

    # --- Vanishing-tail kernel: exponential ---
    lines.append("--- Exponential Kernel (vanishing tail): G(t)=exp(-t) ---")
    G_exp = lambda t: G_exponential(t, 1.0)  # noqa: E731
    base_sched = [(0.0, 0.3, 2.0), (0.3, 0.6, -1.0)]  # m = 2*0.3 - 1*0.3 = 0.3
    m = compute_volume(base_sched)

    R_vals = [2.0, 5.0, 10.0, 20.0]
    L_vals = [2.0, 5.0]
    res_exp = convergence_study(base_sched, G_exp, h_identity, F_h_identity,
                                 g_perm=0.0, R_vals=R_vals, L_vals=L_vals,
                                 T_total=30.0, n_pts=300)

    lines.append(f"  mass m = {m:.4f}, original_cost = {res_exp['original_cost']:.6f}")
    lines.append(f"  storage_quotient = {res_exp['storage_quotient']:.6f} (should be 0)")
    for r in res_exp['results']:
        lines.append(f"  R={r['R']:.1f}, L={r['L']:.1f}: total={r['total']:.6f}, "
                     f"deviation={r['deviation']:.6f}")

    # --- Permanent-shifted Prony: G(t)=1+exp(-t) ---
    lines.append("\n--- Permanent Kernel: G(t)=1+exp(-t) ---")
    G_perm = lambda t: G_prony(t, 1.0, [1.0], [1.0])  # noqa: E731
    base_sched2 = [(0.0, 0.5, 1.0), (0.5, 1.0, -1.0)]  # m = 0
    m2 = compute_volume(base_sched2)
    lines.append(f"  mass m = {m2:.4f}")

    # Non-round-trip base schedule for demonstration
    base_sched3 = [(0.0, 1.0, 1.0)]  # m = 1.0
    m3 = compute_volume(base_sched3)
    sq_perm = storage_quotient(1.0, F_h_identity, m3)
    res_perm = convergence_study(base_sched3, G_perm, h_identity, F_h_identity,
                                  g_perm=1.0, R_vals=[5.0, 10.0, 20.0],
                                  L_vals=[5.0, 10.0], T_total=40.0, n_pts=300)

    lines.append(f"  mass m = {m3:.4f}, original_cost = {res_perm['original_cost']:.6f}")
    lines.append(f"  storage_quotient = F_h(g*m)/g = {sq_perm:.6f} (expected {m3**2/2:.6f})")
    for r in res_perm['results']:
        lines.append(f"  R={r['R']:.1f}, L={r['L']:.1f}: total={r['total']:.6f}, "
                     f"deviation from (orig+sq)={r['deviation']:.6f}")

    # Plot convergence
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Exponential
    R_plot = [r['R'] for r in res_exp['results'] if r['L'] == 5.0]
    dev_plot = [abs(r['deviation']) for r in res_exp['results'] if r['L'] == 5.0]
    if R_plot:
        axes[0].semilogy(R_plot, [max(d, 1e-12) for d in dev_plot], 'bo-')
        axes[0].set_title("Exp Kernel: |deviation| vs R (L=5)")
        axes[0].set_xlabel("R"); axes[0].set_ylabel("|deviation|")
        axes[0].grid(True)

    # Permanent
    R_plot2 = [r['R'] for r in res_perm['results'] if r['L'] == 10.0]
    dev_plot2 = [abs(r['deviation']) for r in res_perm['results'] if r['L'] == 10.0]
    if R_plot2:
        axes[1].semilogy(R_plot2, [max(d, 1e-12) for d in dev_plot2], 'rs-')
        axes[1].set_title("Permanent Kernel: |deviation from (orig+sq)| vs R (L=10)")
        axes[1].set_xlabel("R"); axes[1].set_ylabel("|deviation|")
        axes[1].grid(True)

    plt.tight_layout()
    plt.savefig("/workspace/project/results/fig4_convergence.png", dpi=120)
    plt.close()
    lines.append("\nConvergence plot saved to results/fig4_convergence.png")

    output = "\n".join(lines)
    print(output)
    with open("/workspace/project/results/exp4_results.txt", "w") as f:
        f.write(output)


if __name__ == "__main__":
    analyze_round_trip_safety()
