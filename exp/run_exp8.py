"""Runner for Experiment 8."""
import os, sys
sys.path.insert(0, '/workspace/project')
os.makedirs('/workspace/project/results', exist_ok=True)

from src.exp8_fixed_readout import analyze_fixed_readout

def main():
    print("=== Running Experiment 8 ===")
    analyze_fixed_readout()
    print("Done.")

if __name__ == "__main__":
    main()
