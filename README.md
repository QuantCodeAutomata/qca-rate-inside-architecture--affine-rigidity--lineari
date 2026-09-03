# Rate-Inside Architecture: Affine Rigidity, Linearity for Convolution Kernels, and Power-Law Failure

Computational verification pipeline for transient market-impact architectures.
All experiments are purely mathematical — no market data are required.

## Repository Structure

```
repo/
├── data/           # Reserved (no market data; all inputs are synthetic)
├── src/            # Core implementations (one module per experiment)
│   ├── exp1_rate_inside.py      # Rate-inside architecture, affine rigidity
│   ├── exp2_state_outside.py    # State-outside, complete positivity
│   ├── exp3_mixed.py            # Mixed architecture classification
│   ├── exp4_round_trip.py       # Round-trip vs all-input safety
│   ├── exp5_prony.py            # LICM/Prony kernels, two-mode residue test
│   ├── exp6_time_inhom.py       # Time-inhomogeneous scalar first-order memory
│   ├── exp7_matrix_memory.py    # Stable fully actuated matrix memory
│   ├── exp8_fixed_readout.py    # Fixed readouts & vertical reachability
│   └── exp9_friction.py         # Friction, two-block phase, critical constants
├── exp/            # Experiment runners (exp/run_exp{1..9}.py)
├── tests/          # pytest test suite (138 tests, 9 files)
├── results/        # Outputs: metrics (.txt), figures (.png), RESULTS.md
└── README.md
```

## Experiments

| # | Title |
|---|-------|
| 1 | Rate-Inside Architecture: Affine Rigidity & Power-Law Failure |
| 2 | State-Outside Architecture: Complete Positivity via Resolvents |
| 3 | Mixed Architecture: Universal Safety Classification |
| 4 | Round-Trip vs All-Input Safety: Remote Compensation |
| 5 | LICM & Prony Kernels: Two-Mode Residue Test & Finite-Prony Hierarchy |
| 6 | Time-Inhomogeneous Scalar First-Order Memory |
| 7 | Stable Fully Actuated Matrix Memory |
| 8 | Fixed Readouts & Vertical Reachability |
| 9 | Friction, Two-Block Phase, Block Complexity & Critical Cubic Repair |

## Usage

```bash
# Run all experiments
for i in 1 2 3 4 5 6 7 8 9; do python exp/run_exp${i}.py; done

# Run tests
pytest tests/ -v

# Results summary
cat results/RESULTS.md
```

## Key Results

- **Exp 1** — Table 2 certified witnesses reproduced (costs −0.859, −0.891, −1.177,
  all below certified targets −0.110, −0.174, −0.044).
- **Exp 2** — Fractional kernels γ ∈ {0.3, 0.5, 0.7} confirmed completely positive;
  signed kernel yields certified manipulation (cost −0.649).
- **Exp 3** — Nonlinear pre-memory f_δ (δ ≠ 1) certified unsafe via sparse-comb
  witnesses; linear f with completely positive kernel is safe.
- **Exp 5** — Example 6.8 quantities reproduced exactly: ν = 7/3, ℓ(0+) = 16/75.
- **Exp 7** — Example 8.5 negative cost formula −(1−e^{−τ})²(3−e^{−2τ}) verified.
- **Exp 9** — γ* = 2 − log₂ 3 ≈ 0.415; critical constants C* = 11.3465, κ* = 0.0881
  reproduced to 13+ significant figures.

See `results/RESULTS.md` for complete tables and figures.

## Dependencies

Python 3.12+, numpy, scipy, sympy, matplotlib, cvxpy.
Install: `pip install numpy scipy sympy matplotlib cvxpy pytest`
