"""Phase 1: EDA, simple + multiple regression, assumptions, estimator validation."""
import _bootstrap  # noqa: F401
from src.statistical_models.phase1 import run_phase1

if __name__ == "__main__":
    r = run_phase1(); print({k: r[k] for k in ("n_rows", "simple_predictor")})
