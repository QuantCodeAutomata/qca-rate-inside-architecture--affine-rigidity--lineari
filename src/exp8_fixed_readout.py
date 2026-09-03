"""
Experiment 8: Fixed Readouts and Vertical Reachability - Blindness and Graph Hull Tests.

Analyzes when a fixed readout h is blind to manipulations that universal readout detects.
"""
from __future__ import annotations

from typing import Callable, Dict, Any, List, Tuple

import numpy as np
from scipy.spatial import ConvexHull
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.exp2_state_outside import G_fractional, convolve_piecewise_constant

Schedule = List[Tuple[float, float, float]]


# ---------------------------------------------------------------------------
# Impact laws

def f_power_delta(x: float, delta: float) -> float:
    """f_delta(x) = sgn(x)*|x|^delta."""
    if x == 0:
        return 0.0
    return float(np.sign(x) * abs(x) ** delta)


def f_clipped_linear(x: float, B: float) -> float:
    """Clipped linear: min(max(x,-B), B)."""
    return float(np.clip(x, -B, B))


def f_piecewise(x: float) -> float:
    """Custom nonlinear: x^2*sgn(x) for |x|<=1, sgn(x) otherwise."""
    if abs(x) <= 1.0:
        return float(x ** 2 * np.sign(x))
    return float(np.sign(x))


# ---------------------------------------------------------------------------
# Readout functions

def h_dead_zone(x: float, c: float) -> float:
    """Dead zone readout: 0 if |x|<=c, else x-c*sgn(x)."""
    if abs(x) <= c:
        return 0.0
    return float(x - c * np.sign(x))


def h_capped_ramp(x: float, c1: float, c2: float) -> float:
    """Capped ramp: 0 if x<=c1, (x-c1) if c1<x<c2, (c2-c1) if x>=c2."""
    if x <= c1:
        return 0.0
    if x >= c2:
        return float(c2 - c1)
    return float(x - c1)


def h_identity(x: float) -> float:
    """Identity readout."""
    return float(x)


# ---------------------------------------------------------------------------
# Graph hull computation

def compute_graph_hull_K_f(f_func: Callable[[float], float],
                            B: float, n_pts: int = 500) -> np.ndarray:
    """
    Compute the convex hull of the graph of f over [-B, B].

    K_f = closure(conv{(x, f(x)) : -B <= x <= B})

    Parameters
    ----------
    f_func : impact law f(x)
    B      : cap value
    n_pts  : number of sample points

    Returns
    -------
    np.ndarray of hull vertices, shape (n_hull, 2)
    """
    x_vals = np.linspace(-B, B, n_pts)
    y_vals = np.array([f_func(x) for x in x_vals])
    points = np.column_stack([x_vals, y_vals])

    if len(points) < 3:
        return points

    try:
        hull = ConvexHull(points)
        return points[hull.vertices]
    except Exception:
        return points


def compute_vertical_section_V_f(f_func: Callable[[float], float],
                                   B: float, n_pts: int = 500,
                                   tol: float = 1e-6) -> Tuple[float, float]:
    """
    Compute V_f = {q : (0, q) in K_f}.

    For a convex hull, find the range of y-values at x=0 by checking which
    y values can be expressed as convex combinations of graph points.

    Parameters
    ----------
    f_func : impact law
    B      : cap
    n_pts  : sample resolution
    tol    : tolerance for x=0 check

    Returns
    -------
    (q_min, q_max) range of vertical section
    """
    x_vals = np.linspace(-B, B, n_pts)
    y_vals = np.array([f_func(x) for x in x_vals])
    points = np.column_stack([x_vals, y_vals])

    # Find points near x=0: these have f(0) directly
    # For mixed-sign zero-volume rates, the achievable mean f value
    # is in the convex hull vertical section at x=0

    # Strategy: find lambda in [0,1] and x1, x2 with lambda*x1+(1-lambda)*x2=0
    # => x2 = -lambda*x1/(1-lambda)
    # Mean f = lambda*f(x1) + (1-lambda)*f(x2)

    # Sample theta in (0,1): x1=B, x2=-theta/(1-theta)*B
    q_vals = []
    for theta in np.linspace(0.001, 0.999, 500):
        x1 = B
        x2 = -theta * B / (1 - theta)
        if abs(x2) <= B:
            q = theta * f_func(x1) + (1 - theta) * f_func(x2)
            q_vals.append(q)

    for theta in np.linspace(0.001, 0.999, 500):
        x1 = -B
        x2 = theta * B / (1 - theta)
        if abs(x2) <= B:
            q = theta * f_func(x1) + (1 - theta) * f_func(x2)
            q_vals.append(q)

    if not q_vals:
        return (0.0, 0.0)

    q_arr = np.array(q_vals)
    return (float(np.min(q_arr)), float(np.max(q_arr)))


# ---------------------------------------------------------------------------
# Cost engine with readout (mixed model)

def evaluate_cost_with_readout(schedule: Schedule,
                                G_func: Callable[[float], float],
                                f_func: Callable[[float], float],
                                h_func: Callable[[float], float],
                                T: float, n_pts: int = 400) -> float:
    """
    C[v] = integral v(t) * h(D(t)) dt
    where D(t) = (G * f(v))(t) (rate-inside with readout on state).
    """
    t_grid = np.linspace(0, T, n_pts + 1)
    dt = T / n_pts

    def v_func(t: float) -> float:
        for a, b, r in schedule:
            if a <= t < b:
                return float(r)
        return 0.0

    v_arr = np.array([v_func(t) for t in t_grid])
    fv_arr = np.array([f_func(v) for v in v_arr])

    # D(t) = integral_0^t G(t-s) * f(v(s)) ds
    D = np.zeros(n_pts + 1)
    for i in range(1, n_pts + 1):
        t_i = t_grid[i]
        for j in range(i):
            tau = t_i - t_grid[j]
            if tau > 1e-12:
                D[i] += G_func(tau) * fv_arr[j] * dt

    cost = float(np.trapz(v_arr * np.array([float(h_func(d)) for d in D]), t_grid))
    return cost


# ---------------------------------------------------------------------------
# Blindness detection

def check_fixed_readout_blindness(f_func: Callable[[float], float],
                                   G_func: Callable[[float], float],
                                   h_fixed: Callable[[float], float],
                                   h_universal: Callable[[float], float],
                                   B: float, T: float,
                                   schedule: Schedule) -> Dict[str, Any]:
    """
    Compare fixed vs universal readout on the same schedule.

    Returns
    -------
    dict with cost_fixed, cost_universal, blind flag
    """
    cost_fixed = evaluate_cost_with_readout(schedule, G_func, f_func, h_fixed, T)
    cost_universal = evaluate_cost_with_readout(schedule, G_func, f_func, h_universal, T)

    blind = (cost_fixed >= 0.0) and (cost_universal < -1e-6)
    return {
        'cost_fixed': cost_fixed,
        'cost_universal': cost_universal,
        'blind': blind,
        'B': B,
    }


# ---------------------------------------------------------------------------
# Reachability analysis

def estimate_reachable_states(G_func: Callable[[float], float],
                               f_func: Callable[[float], float],
                               B: float, T: float = 1.0,
                               n_schedules: int = 50,
                               n_pts: int = 300) -> Tuple[float, float]:
    """
    Estimate the range of D values achievable by zero-volume schedules with rates in [-B, B].

    Returns
    -------
    (D_min, D_max) over sampled schedules
    """
    rng = np.random.default_rng(42)
    D_vals_all = []
    t_grid = np.linspace(0, T, n_pts + 1)
    dt = T / n_pts

    for _ in range(n_schedules):
        # Random 4-block zero-volume schedule
        split1 = rng.uniform(0.2, 0.4)
        split2 = rng.uniform(0.5, 0.7)
        split3 = rng.uniform(0.75, 0.85)
        r1 = rng.uniform(0.1, B)
        r2 = rng.uniform(0.1, B)
        # Make zero volume: r1*split1 + r2*(split2-split1) + r3*(split3-split2) + r4*(1-split3) = 0
        total_so_far = r1 * split1 + r2 * (split2 - split1)
        r3 = rng.uniform(-B, -0.1)
        remaining_vol = -(total_so_far + r3 * (split3 - split2))
        r4 = remaining_vol / (1 - split3) if (1 - split3) > 0.01 else 0.0
        r4 = np.clip(r4, -B, B)

        schedule = [(0.0, split1, r1), (split1, split2, r2),
                    (split2, split3, r3), (split3, 1.0, r4)]

        def v_func(t: float) -> float:
            for a, b, r in schedule:
                if a <= t < b:
                    return float(r)
            return 0.0

        v_arr = np.array([v_func(t) for t in t_grid])
        fv_arr = np.array([f_func(v) for v in v_arr])

        D = np.zeros(n_pts + 1)
        for i in range(1, n_pts + 1):
            t_i = t_grid[i]
            for j in range(i):
                tau = t_i - t_grid[j]
                if tau > 1e-12:
                    D[i] += G_func(tau) * fv_arr[j] * dt

        D_vals_all.extend(D.tolist())

    return (float(np.min(D_vals_all)), float(np.max(D_vals_all)))


# ---------------------------------------------------------------------------
# Main demonstration

def analyze_fixed_readout() -> None:
    """Run fixed readout blindness analysis."""
    import os
    os.makedirs("/workspace/project/results", exist_ok=True)

    lines = ["=== Experiment 8: Fixed Readouts and Vertical Reachability ===\n"]

    B = 1.0
    gamma = 0.5
    G_frac = lambda t: G_fractional(t, gamma)  # noqa: E731
    f_sq = lambda x: f_power_delta(x, 0.5)  # f_delta with delta=0.5  # noqa: E731
    f_lin = lambda x: float(x)  # linear f (for comparison)  # noqa: E731

    # --- Graph hull analysis ---
    lines.append("--- Graph Hull K_f and Vertical Section V_f ---")

    hull_sq = compute_graph_hull_K_f(f_sq, B)
    V_sq = compute_vertical_section_V_f(f_sq, B)
    lines.append(f"  f_delta=0.5, B=1: V_f range = [{V_sq[0]:.4f}, {V_sq[1]:.4f}]")
    lines.append(f"  (V_f contains nonzero values: {max(abs(V_sq[0]), abs(V_sq[1])) > 1e-4})")

    hull_lin = compute_graph_hull_K_f(f_lin, B)
    V_lin = compute_vertical_section_V_f(f_lin, B)
    lines.append(f"  f_linear, B=1: V_f range = [{V_lin[0]:.4f}, {V_lin[1]:.4f}]")
    lines.append(f"  (V_f ≈ {{0}}: {max(abs(V_lin[0]), abs(V_lin[1])) < 0.1})")

    # --- Blindness demonstration ---
    lines.append("\n--- Blindness: Dead-Zone vs Identity Readout ---")

    # Zero-volume schedule with rates designed to exploit nonlinearity
    # v = 1 on [0, 0.5], v = -1 on [0.5, 1.0] (zero volume)
    schedule_test = [(0.0, 0.5, B), (0.5, 1.0, -B)]

    dead_c = 0.3  # dead-zone threshold
    h_dz = lambda x: h_dead_zone(x, dead_c)  # noqa: E731
    h_id = lambda x: h_identity(x)  # noqa: E731

    blind_sq = check_fixed_readout_blindness(f_sq, G_frac, h_dz, h_id, B, 1.0, schedule_test)
    lines.append(f"  f_delta=0.5, h_dead_zone(c={dead_c}) vs h_identity:")
    lines.append(f"    cost_fixed = {blind_sq['cost_fixed']:.6f}")
    lines.append(f"    cost_universal = {blind_sq['cost_universal']:.6f}")
    lines.append(f"    blind = {blind_sq['blind']}")

    # Additional schedule for stronger witness
    schedule_test2 = [(0.0, 0.3, B), (0.3, 0.6, B), (0.6, 0.8, -B), (0.8, 1.0, -B)]
    blind_sq2 = check_fixed_readout_blindness(f_sq, G_frac, h_dz, h_id, B, 1.0, schedule_test2)
    lines.append(f"\n  Four-block schedule:")
    lines.append(f"    cost_fixed = {blind_sq2['cost_fixed']:.6f}")
    lines.append(f"    cost_universal = {blind_sq2['cost_universal']:.6f}")
    lines.append(f"    blind = {blind_sq2['blind']}")

    # --- Varying B ---
    lines.append("\n--- Effect of Cap B on V_f ---")
    for B_test in [0.5, 1.0, 2.0]:
        V = compute_vertical_section_V_f(f_sq, B_test)
        lines.append(f"  B={B_test}: V_f = [{V[0]:.4f}, {V[1]:.4f}]")

    # Reachability estimate
    lines.append("\n--- Reachable State Estimate ---")
    D_min, D_max = estimate_reachable_states(G_frac, f_sq, B=1.0, T=1.0,
                                              n_schedules=30, n_pts=200)
    lines.append(f"  D reachable range: [{D_min:.4f}, {D_max:.4f}]")

    # --- Figure ---
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Hull of f_delta=0.5
    x_plot = np.linspace(-B, B, 300)
    y_sq = np.array([f_sq(x) for x in x_plot])
    y_lin = np.array([f_lin(x) for x in x_plot])

    axes[0].plot(x_plot, y_sq, 'b-', label=r'$f_{\delta=0.5}(x)$', lw=2)
    axes[0].plot(x_plot, y_lin, 'k--', label='f_linear(x)', lw=1)
    if len(hull_sq) >= 3:
        hull_pts = hull_sq[np.argsort(hull_sq[:, 0])]
        axes[0].fill(hull_pts[:, 0], hull_pts[:, 1], alpha=0.2, color='blue',
                     label='K_f hull')
    axes[0].axvline(0, color='k', ls=':', lw=0.5)
    axes[0].axhline(V_sq[0], color='r', ls='--', alpha=0.7, label=f'V_f=[{V_sq[0]:.2f},{V_sq[1]:.2f}]')
    axes[0].axhline(V_sq[1], color='r', ls='--', alpha=0.7)
    axes[0].set_title(r'Graph Hull $K_f$ for $f_{\delta=0.5}$')
    axes[0].set_xlabel('x'); axes[0].set_ylabel('f(x)')
    axes[0].legend(fontsize=8)
    axes[0].grid(True)

    # V_f vs B
    B_vals = np.linspace(0.1, 3.0, 20)
    V_maxs = []
    for Bv in B_vals:
        V = compute_vertical_section_V_f(f_sq, Bv)
        V_maxs.append(V[1])
    axes[1].plot(B_vals, V_maxs, 'ro-')
    axes[1].set_title('Max V_f value vs cap B')
    axes[1].set_xlabel('B'); axes[1].set_ylabel('max V_f')
    axes[1].grid(True)

    # Dead-zone blindness illustration
    x_plot2 = np.linspace(-1, 1, 300)
    dz_vals = [h_dead_zone(x, dead_c) for x in x_plot2]
    id_vals = [h_identity(x) for x in x_plot2]
    axes[2].plot(x_plot2, id_vals, 'b-', label='h_identity', lw=2)
    axes[2].plot(x_plot2, dz_vals, 'r--', label=f'h_dead_zone(c={dead_c})', lw=2)
    axes[2].set_title('Fixed vs Universal Readout')
    axes[2].set_xlabel('D'); axes[2].set_ylabel('h(D)')
    axes[2].legend()
    axes[2].grid(True)

    plt.tight_layout()
    plt.savefig("/workspace/project/results/fig8_graph_hull.png", dpi=120)
    plt.close()

    output = "\n".join(lines)
    print(output)
    with open("/workspace/project/results/exp8_results.txt", "w") as f:
        f.write(output)


if __name__ == "__main__":
    analyze_fixed_readout()
