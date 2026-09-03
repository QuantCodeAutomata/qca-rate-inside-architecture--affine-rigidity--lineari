"""Runner for Experiment 4."""
import os, sys
sys.path.insert(0, '/workspace/project')
os.makedirs('/workspace/project/results', exist_ok=True)

from src.exp4_round_trip import analyze_round_trip_safety

def main():
    print("=== Running Experiment 4 ===")
    analyze_round_trip_safety()
    print("Done.")

if __name__ == "__main__":
    main()
