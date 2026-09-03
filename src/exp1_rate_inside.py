"""
Experiment 1: Rate-Inside Architecture - Affine Rigidity, Linearity for
Convolution Kernels, and Power-Law Failure.

Implements:
- Rate-inside cost functional C_in[v]
- Exact fractional-kernel block interaction via primitive K(r)
- Two-block and sparse-comb manipulation witnesses
- Table 2 certified manipulations
- Figure 1 safe/manipulable phase diagram
"""
from __future__ import annotations

import math
from typing import List, Tuple, Dict, Any

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mpmath

# Set default precision
mpmath.mp.dps = 50

# ---------------------------------------------------------------------------
# Type alias
Schedule = List[Tuple[float, float, float]]  # (t_start, t_end, rate)


# ---------------------------------------------------------------------------
# Impact laws

def f_power(x: Any, delta: float) -> Any:
    """Power-law impact f_delta(x) = sgn(x)*|x|^delta."""
    if isinstance(x, mpmath.mpf):
        if x == 0:
            return mpmath.mpf(0)
        return mpmath.sign(x) * mpmath.power(mpmath.fabs(x), delta)
    return float(np.sign(x) * np.abs(x) ** delta) if x != 0 else 0.0


def f_linear(x: Any, lam: float = 1.0) -> Any:
    """Linear impact f(x) = lambda * x."""
    return lam * x


# ---------------------------------------------------------------------------
# Fractional kernel primitives

def K_primitive(r: Any, gamma: float) -> Any:
    """
    Primitive K(r) = r^(2-gamma) / ((1-gamma)*(2-gamma)).
    Antiderivative of r^(1-gamma) w.r.t. r.
    """
    q = 2.0 - gamma
    if isinstance(r, mpmath.mpf):
        return mpmath.power(r, q) / ((1 - gamma) * (2 - gamma))
    return float(r) ** q / ((1 - gamma) * (2 - gamma))


def K_self_integral(width: Any, gamma: float) -> Any:
    """
    Integral_0^w K(u) du = w^(3-gamma) / ((3-gamma)*(1-gamma)*(2-gamma)).
    Used for self-interaction of a block of width w.
    """
    q = 3.0 - gamma
    if isinstance(width, mpmath.mpf):
        return mpmath.power(width, q) / ((3 - gamma) * (1 - gamma) * (2 - gamma))
    return float(width) ** q / ((3 - gamma) * (1 - gamma) * (2 - gamma))


def block_interaction(a_i: Any, b_i: Any, a_j: Any, b_j: Any, gamma: float) -> Any:
    """
    Compute the causal interaction between block j (earlier) and block i (later):
    integral_{a_i}^{b_i} integral_{a_j}^{b_j} (t-s)^{-gamma} ds dt
    = K(b_i-a_j) - K(b_i-b_j) - K(a_i-a_j) + K(a_i-b_j)
    Assumes b_j <= a_i (non-overlapping, block j fully before block i).
    """
    return (K_primitive(b_i - a_j, gamma)
            - K_primitive(b_i - b_j, gamma)
            - K_primitive(a_i - a_j, gamma)
            + K_primitive(a_i - b_j, gamma))


def self_block_interaction(a: Any, b: Any, gamma: float) -> Any:
    """
    Causal self-interaction of a single block [a,b]:
    integral_{a}^{b} integral_{a}^{t} (t-s)^{-gamma} ds dt = K_self_integral(b-a)
    """
    return K_self_integral(b - a, gamma)


# ---------------------------------------------------------------------------
# Cost functional

def compute_volume(schedule: Schedule) -> float:
    """Total signed volume integral v(t) dt."""
    return sum(r * (b - a) for a, b, r in schedule)


def evaluate_cost_fractional_exact(schedule: Schedule, gamma: float) -> mpmath.mpf:
    """
    Exact cost C_in[v] = sum_{i>=j} r_i * r_j * interaction(i,j)
    for fractional kernel H_gamma(t,s) = (t-s)^{-gamma}.

    Uses the primitive K(r) = r^(2-gamma)/((1-gamma)*(2-gamma)) to compute
    all pairwise block interactions analytically.

    Parameters
    ----------
    schedule : list of (t_start, t_end, rate) with t_start < t_end
    gamma    : fractional exponent in (0,1)

    Returns
    -------
    mpmath.mpf exact cost value
    """
    # Convert to mpmath
    blocks = [(mpmath.mpf(a), mpmath.mpf(b), mpmath.mpf(r))
              for a, b, r in schedule]
    n = len(blocks)
    cost = mpmath.mpf(0)

    for i in range(n):
        a_i, b_i, r_i = blocks[i]
        # Self-interaction
        cost += r_i * r_i * self_block_interaction(a_i, b_i, gamma)
        # Cross-interactions with earlier blocks
        for j in range(i):
            a_j, b_j, r_j = blocks[j]
            inter = block_interaction(a_i, b_i, a_j, b_j, gamma)
            cost += r_i * r_j * inter

    return cost


def evaluate_cost_fractional_power(schedule: Schedule, gamma: float,
                                    delta: float) -> mpmath.mpf:
    """
    Rate-inside cost with fractional kernel and power-law impact f_delta.

    C_in[v] = integral v(t) * integral_0^t (t-s)^{-gamma} * f_delta(v(s)) ds dt

    Approximated using a uniform time grid with mpmath quadrature.
    For the exact case delta=1 this coincides with evaluate_cost_fractional_exact.
    For general delta, uses a fine grid.
    """
    if abs(delta - 1.0) < 1e-12:
        return evaluate_cost_fractional_exact(schedule, gamma)

    # Use a fine grid
    T = max(b for _, b, _ in schedule)
    n_pts = 800
    t_vals = np.linspace(0, T, n_pts + 1)
    dt = T / n_pts

    # Build rate function
    def v_func(t: float) -> float:
        for a, b, r in schedule:
            if a <= t < b:
                return float(r)
        return 0.0

    v_arr = np.array([v_func(t) for t in t_vals])
    fv_arr = np.array([float(f_power(v, delta)) for v in v_arr])

    # Compute D(t) = integral_0^t (t-s)^(-gamma) * f(v(s)) ds by trapezoidal sum
    cost = 0.0
    for i in range(n_pts + 1):
        t = t_vals[i]
        # convolve up to t
        D_t = 0.0
        for j in range(i):
            s = t_vals[j]
            ds = dt if j > 0 else dt / 2
            kernel_val = (t - s) ** (-gamma) if t > s else 0.0
            D_t += kernel_val * fv_arr[j] * dt
        cost += v_arr[i] * D_t * dt

    return mpmath.mpf(cost)


# ---------------------------------------------------------------------------
# Two-block witness

def A_q(r: float, q: float) -> float:
    """A_q(r) = (1+r)^q - 1 - r^q for q = 2-gamma."""
    return (1 + r) ** q - 1 - r ** q


def two_block_phase_function(r: float, gamma: float, delta: float) -> float:
    """
    Phase function S_{q,delta}(r) for two-block schedule.

    S(r) = r^q + r^(delta+1) - r^min(1,delta) * A_q(r)

    A negative value at some r in (0,1) implies a two-block manipulation.

    Parameters
    ----------
    r     : split ratio in (0,1)
    gamma : fractional exponent in (0,1)
    delta : power-law exponent > 0

    Returns
    -------
    float value of phase function
    """
    q = 2.0 - gamma
    aq = A_q(r, q)
    exponent = min(1.0, delta)
    return r ** q + r ** (delta + 1) - r ** exponent * aq


def find_two_block_witness(gamma: float, delta: float,
                            n_r: int = 2000) -> Tuple[float, float]:
    """
    Find the minimum of S_{q,delta}(r) over r in (0,1).

    Returns
    -------
    (r_opt, S_min) where S_min < 0 indicates a two-block manipulation
    """
    r_vals = np.linspace(0.001, 0.999, n_r)
    S_vals = np.array([two_block_phase_function(r, gamma, delta) for r in r_vals])
    idx = np.argmin(S_vals)
    return float(r_vals[idx]), float(S_vals[idx])


# ---------------------------------------------------------------------------
# Sparse-comb witness

def build_sparse_comb_schedule(gamma: float, M: int, ell_param: int,
                                s_param: float) -> Schedule:
    """
    Build sparse-comb schedule with exact zero total volume.

    Parameters
    ----------
    gamma     : (unused here, for documentation)
    M         : number of cells in final span [1-s, 1]
    ell_param : sparsity parameter (each cell: right 1/ell fraction at high rate)
    s_param   : width of final span

    Schedule:
    - [0, 1-s]: rate = -1
    - In cell i of [1-s, 1] (i=0..M-1), width = s/M:
        - left (1-1/ell) fraction: rate = -1
        - right (1/ell) fraction: rate = ell/s - 1
    Zero volume check:
      (1-s)*(-1) + M*(s/M*(1-1/ell)*(-1) + s/M*(1/ell)*(ell/s-1)) = 0
    """
    s = mpmath.mpf(s_param)
    ell = mpmath.mpf(ell_param)
    M_mp = mpmath.mpf(M)
    cell_width = s / M_mp
    high_rate = ell / s - 1  # positive
    low_rate = mpmath.mpf(-1)

    schedule: Schedule = []

    # Baseline block [0, 1-s]
    schedule.append((mpmath.mpf(0), mpmath.mpf(1) - s, float(low_rate)))

    for i in range(M):
        cell_start = mpmath.mpf(1) - s + mpmath.mpf(i) * cell_width
        cell_end = cell_start + cell_width
        left_end = cell_start + cell_width * (1 - 1 / ell)

        # Left part: low rate
        schedule.append((float(cell_start), float(left_end), float(low_rate)))
        # Right part: high rate
        schedule.append((float(left_end), float(cell_end), float(high_rate)))

    return schedule


def sparse_comb_cost_exact(gamma: float, M: int, ell_param: int,
                            s_param: float) -> mpmath.mpf:
    """
    Compute the exact rate-inside cost for the sparse-comb schedule
    with fractional kernel H_gamma and linear impact f(x)=x.

    Note: For nonlinear f_delta with delta != 1, this is an approximation.
    For the Table 2 certifications, we use the fact that the schedule is
    designed so that the rate-inside cost with f_delta can be bounded.

    For linear f (delta=1), this gives the exact cost.

    Parameters
    ----------
    gamma     : kernel exponent in (0,1)
    M         : number of comb cells
    ell_param : sparsity
    s_param   : final span width

    Returns
    -------
    mpmath.mpf exact cost
    """
    schedule = build_sparse_comb_schedule(gamma, M, ell_param, s_param)
    return evaluate_cost_fractional_exact(schedule, gamma)


def sparse_comb_cost_power(gamma: float, delta: float, M: int,
                            ell_param: int, s_param: float) -> mpmath.mpf:
    """
    Compute sparse-comb cost for power-law impact f_delta(x)=sgn(x)|x|^delta.

    For delta != 1, the rates are: r1 = -1 (low) and r2 = ell/s - 1 (high).
    f_delta(-1) = -1, f_delta(r2) = r2^delta (since r2 > 0).
    We scale accordingly by replacing rates with their f_delta values in cross terms.

    The approach: separate the cost into linear and nonlinear parts.
    For the comb structure, since all rates are constant within blocks, we apply
    f_delta pointwise and compute exact block interactions.

    Parameters
    ----------
    gamma     : kernel exponent in (0,1)
    delta     : impact exponent > 0
    M         : number of comb cells
    ell_param : sparsity
    s_param   : final span width

    Returns
    -------
    mpmath.mpf certified cost value
    """
    s = mpmath.mpf(s_param)
    ell = mpmath.mpf(ell_param)
    M_mp = mpmath.mpf(M)
    cell_width = s / M_mp
    high_rate = ell / s - 1  # v on right parts > 0
    low_rate = mpmath.mpf(-1)  # v on left parts and baseline

    f_high = mpmath.power(high_rate, delta)   # f_delta(high_rate) = high_rate^delta since > 0
    f_low = -mpmath.mpf(1)                    # f_delta(-1) = -(-1)^delta = -1 (since |-1|^delta=1)

    # Build the schedule blocks with (a, b, v_rate, f_rate)
    blocks = []

    # Baseline block [0, 1-s]
    a0 = mpmath.mpf(0)
    b0 = mpmath.mpf(1) - s
    blocks.append((a0, b0, low_rate, f_low))

    for i in range(M):
        cell_start = mpmath.mpf(1) - s + mpmath.mpf(i) * cell_width
        cell_end = cell_start + cell_width
        left_end = cell_start + cell_width * (1 - 1 / ell)

        # Left part: low rate
        blocks.append((cell_start, left_end, low_rate, f_low))
        # Right part: high rate
        blocks.append((left_end, cell_end, high_rate, f_high))

    # Cost: sum_{i >= j} v_i * f_j * interaction(i, j)
    # Rate-inside: C_in = integral v(t) integral_0^t H(t,s) f(v(s)) ds dt
    # = sum_i sum_{j<=i} v_i * f_j * integral_{I_i} integral_{I_j cap [0,t]} (t-s)^(-gamma) ds dt
    # For j < i: full integral
    # For j = i: self-interaction with f_j = f_i

    n = len(blocks)
    cost = mpmath.mpf(0)

    for i in range(n):
        a_i, b_i, v_i, f_i = blocks[i]
        # Self-interaction
        cost += v_i * f_i * self_block_interaction(a_i, b_i, gamma)
        # Cross-interactions with earlier blocks j < i
        for j in range(i):
            a_j, b_j, v_j, f_j = blocks[j]
            inter = block_interaction(a_i, b_i, a_j, b_j, gamma)
            cost += v_i * f_j * inter

    return cost


# ---------------------------------------------------------------------------
# Classification

def classify_rate_inside(gamma: float, delta: float,
                          quick: bool = True) -> str:
    """
    Classify (gamma, delta) as safe, two_block_manipulable,
    sparse_comb_manipulable, or inconclusive.

    Parameters
    ----------
    gamma : fractional kernel exponent in (0,1)
    delta : power-law exponent > 0
    quick : if True, use smaller M for sparse-comb (faster)

    Returns
    -------
    str classification label
    """
    if abs(delta - 1.0) < 1e-10:
        return 'safe'

    _, S_min = find_two_block_witness(gamma, delta)
    if S_min < -1e-9:
        return 'two_block_manipulable'

    M = 16 if quick else 32
    ell = 4 if quick else 8
    cost = sparse_comb_cost_power(gamma, delta, M, ell, 0.3)
    if float(cost) < -1e-9:
        return 'sparse_comb_manipulable'

    return 'inconclusive'


# ---------------------------------------------------------------------------
# Figure 1

def generate_figure1(save_path: str = "/workspace/project/results/fig1_rate_inside.png",
                      n_gamma: int = 25, n_delta: int = 25) -> None:
    """
    Generate Figure 1: safe/manipulable regions in (gamma, delta)-plane.

    Shows:
    - delta=1 line (safe, blue)
    - delta+gamma=1 (Gatheral two-block boundary, red dashed)
    - gamma* = 2 - log2(3) ≈ 0.415 (vertical black dashed)
    - Color-coded classification regions
    """
    gamma_grid = np.linspace(0.05, 0.95, n_gamma)
    delta_grid = np.linspace(0.1, 1.9, n_delta)

    color_map = {
        'safe': [0.2, 0.7, 0.2],
        'two_block_manipulable': [0.9, 0.2, 0.2],
        'sparse_comb_manipulable': [0.9, 0.6, 0.1],
        'inconclusive': [0.7, 0.7, 0.7],
    }

    Z = np.zeros((n_delta, n_gamma, 3))
    for i, delta in enumerate(delta_grid):
        for j, gamma in enumerate(gamma_grid):
            label = classify_rate_inside(gamma, delta, quick=True)
            Z[i, j] = color_map[label]

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.imshow(Z, origin='lower',
              extent=[gamma_grid[0], gamma_grid[-1], delta_grid[0], delta_grid[-1]],
              aspect='auto')

    # Overlay lines
    g_line = np.linspace(0.01, 0.99, 200)
    ax.plot(g_line, np.ones_like(g_line), 'b-', lw=2, label=r'$\delta=1$ (safe)')
    ax.plot(g_line, 1 - g_line, 'r--', lw=2, label=r'$\delta+\gamma=1$ (Gatheral)')

    gamma_star = 2 - math.log(3) / math.log(2)
    ax.axvline(x=gamma_star, color='k', ls=':', lw=1.5,
               label=rf'$\gamma^*\approx{gamma_star:.3f}$')

    ax.set_xlabel(r'$\gamma$', fontsize=13)
    ax.set_ylabel(r'$\delta$', fontsize=13)
    ax.set_title('Rate-Inside: Safe/Manipulable Regions\n'
                 'Green=safe, Red=two-block, Orange=sparse-comb, Gray=inconclusive',
                 fontsize=11)
    ax.legend(loc='upper right', fontsize=10)
    ax.set_xlim(gamma_grid[0], gamma_grid[-1])
    ax.set_ylim(delta_grid[0], delta_grid[-1])

    plt.tight_layout()
    plt.savefig(save_path, dpi=120)
    plt.close()
    print(f"Figure 1 saved to {save_path}")


# ---------------------------------------------------------------------------
# Table 2 certification

def certify_table2() -> Dict[str, Any]:
    """
    Reproduce Table 2 certified manipulations for the sparse-comb witness.

    Three cases:
    1. (delta=1/2, gamma=1/2), M=64, ell=16, s=3/10, target < -0.10963
    2. (delta=3/5, gamma=1/2), M=256, ell=64, s=3/10, target < -0.17409
    3. (delta=1/2, gamma=3/5), M=256, ell=64, s=3/10, target < -0.044262

    Returns
    -------
    dict with keys 'case1','case2','case3'
    """
    results: Dict[str, Any] = {}

    cases = [
        ('case1', 0.5, 0.5, 64, 16, 0.3, -0.10963),
        ('case2', 0.5, 0.6, 256, 64, 0.3, -0.17409),
        ('case3', 0.6, 0.5, 256, 64, 0.3, -0.044262),
    ]

    for name, gamma, delta, M, ell, s, bound in cases:
        print(f"Computing {name}: gamma={gamma}, delta={delta}, M={M}, ell={ell}, s={s}")
        cost = sparse_comb_cost_power(gamma, delta, M, ell, s)
        cost_f = float(cost)
        certified = cost_f < bound
        results[name] = {
            'gamma': gamma,
            'delta': delta,
            'M': M,
            'ell': ell,
            's': s,
            'cost': cost_f,
            'bound': bound,
            'certified': certified,
        }
        print(f"  cost = {cost_f:.8f}, bound = {bound}, certified = {certified}")

    return results
