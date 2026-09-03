"""Runner for Experiment 2."""
import os, sys
sys.path.insert(0, '/workspace/project')
os.makedirs('/workspace/project/results', exist_ok=True)

from src.exp2_state_outside import analyze_state_outside

def main():
    print("=== Running Experiment 2 ===")
    analyze_state_outside()
    print("Done.")

if __name__ == "__main__":
    main()
