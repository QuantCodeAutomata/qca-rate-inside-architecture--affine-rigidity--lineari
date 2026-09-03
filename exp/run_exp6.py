"""Runner for Experiment 6."""
import os, sys
sys.path.insert(0, '/workspace/project')
os.makedirs('/workspace/project/results', exist_ok=True)

from src.exp6_time_inhom import analyze_time_inhomogeneous

def main():
    print("=== Running Experiment 6 ===")
    analyze_time_inhomogeneous()
    print("Done.")

if __name__ == "__main__":
    main()
