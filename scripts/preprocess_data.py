"""Step 5-6: build analytical tables A-D into data/processed/ (runs the audit as part of loading)."""
import _bootstrap  # noqa: F401
from src.preprocessing.pipeline import run_audit_and_build

if __name__ == "__main__":
    run_audit_and_build()
    print("Processed tables written to data/processed/")
