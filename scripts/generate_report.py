"""Step 11: build the report + PPT from saved outputs (refuses to run if analysis outputs are missing)."""
import _bootstrap  # noqa: F401
from src.evaluation.report import build_report

if __name__ == "__main__":
    print("Report written to", build_report())
