"""Runner for Experiment 1: Rate-Inside Architecture."""
import os, sys
sys.path.insert(0, '/workspace/project')
os.makedirs('/workspace/project/results', exist_ok=True)

from src.exp1_rate_inside import certify_table2, generate_figure1, classify_rate_inside

def main():
    print("=== Running Experiment 1: Rate-Inside Architecture ===")
    
    print("\n[1] Table 2 Certification:")
    results = certify_table2()
    lines = []
    for name, r in results.items():
        status = "CERTIFIED" if r['certified'] else "FAILED"
        print(f"  {name}: cost={r['cost']:.8f}, bound={r['bound']}, {status}")
        lines.append(f"{name}: cost={r['cost']:.8f}, bound={r['bound']}, certified={r['certified']}")
    
    print("\n[2] Generating Figure 1...")
    generate_figure1(n_gamma=20, n_delta=20)
    
    print("\n[3] Classification examples:")
    for gamma, delta in [(0.5, 0.5), (0.5, 1.0), (0.3, 0.3), (0.7, 1.5)]:
        label = classify_rate_inside(gamma, delta)
        print(f"  (gamma={gamma}, delta={delta}): {label}")
        lines.append(f"classify({gamma},{delta})={label}")
    
    with open('/workspace/project/results/exp1_results.txt', 'w') as f:
        f.write("=== Experiment 1 Results ===\n")
        f.write('\n'.join(lines))
    print("\nResults saved to results/exp1_results.txt")

if __name__ == "__main__":
    main()
