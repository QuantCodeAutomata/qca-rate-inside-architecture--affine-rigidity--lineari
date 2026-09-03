"""Runner for Experiment 5."""
import os, sys
sys.path.insert(0, '/workspace/project')
os.makedirs('/workspace/project/results', exist_ok=True)

from src.exp5_prony import analyze_prony_kernels

def main():
    print("=== Running Experiment 5 ===")
    analyze_prony_kernels()
    print("Done.")

if __name__ == "__main__":
    main()
