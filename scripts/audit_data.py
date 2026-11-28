"""Step 3-4: data-quality audit + decisions (also builds the processed tables; see preprocess_data.py)."""
import _bootstrap  # noqa: F401
from src.preprocessing.pipeline import run_audit_and_build

if __name__ == "__main__":
    print(run_audit_and_build()[["dataset", "rows", "decision"]].to_string(index=False))
