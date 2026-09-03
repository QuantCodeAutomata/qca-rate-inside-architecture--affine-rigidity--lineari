"""Runner for Experiment 3."""
import os, sys
sys.path.insert(0, '/workspace/project')
os.makedirs('/workspace/project/results', exist_ok=True)

from src.exp3_mixed import analyze_mixed_architecture

def main():
    print("=== Running Experiment 3 ===")
    analyze_mixed_architecture()
    print("Done.")

if __name__ == "__main__":
    main()
