"""Run the whole study end to end:  python run_all.py

Pass --skip-download to reuse data/raw/raw_monthly.csv instead of re-downloading.
Takes roughly 60-90 minutes on a laptop (the robustness step re-runs many models).
"""
import sys

from src import evaluate, explain, fetch_data, figures, prepare, robustness

if __name__ == "__main__":
    if "--skip-download" not in sys.argv:
        print("=== 1. Download data ===")
        fetch_data.main()
    print("\n=== 2. Prepare dataset, ADF/KPSS tests ===")
    prepare.main()
    print("\n=== 3. Pseudo-out-of-sample evaluation, tests, MCS, intervals ===")
    evaluate.main()
    print("\n=== 4. Robustness checks and diagnostics ===")
    robustness.main()
    print("\n=== 5. SHAP ===")
    explain.main()
    print("\n=== 6. Figures ===")
    figures.main()
    print("\nDone. See the results/ folder.")
