"""Runner for Experiment 7."""
import os, sys
sys.path.insert(0, '/workspace/project')
os.makedirs('/workspace/project/results', exist_ok=True)

from src.exp7_matrix_memory import analyze_matrix_memory

def main():
    print("=== Running Experiment 7 ===")
    analyze_matrix_memory()
    print("Done.")

if __name__ == "__main__":
    main()
