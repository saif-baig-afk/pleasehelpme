"""Phase 2: feature selection, Ridge/LASSO, Random Forest, Gradient Boosting, comparison, final model."""
import _bootstrap  # noqa: F401
from src.machine_learning.phase2 import run_phase2

if __name__ == "__main__":
    r = run_phase2(); print("Final model:", r["final_model"])
