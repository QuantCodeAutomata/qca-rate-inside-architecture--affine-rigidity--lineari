"""Runner for Experiment 9."""
import os, sys
sys.path.insert(0, '/workspace/project')
os.makedirs('/workspace/project/results', exist_ok=True)

from src.exp9_friction import analyze_friction_complexity

def main():
    print("=== Running Experiment 9 ===")
    analyze_friction_complexity()
    print("Done.")

if __name__ == "__main__":
    main()
