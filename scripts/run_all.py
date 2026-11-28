"""Run the whole pipeline after raw data is in place."""
import _bootstrap  # noqa: F401
from src.preprocessing.pipeline import run_audit_and_build
from src.statistical_models.phase1 import run_phase1
from src.machine_learning.phase2 import run_phase2
from src.evaluation.report import build_report

if __name__ == "__main__":
    run_audit_and_build(); run_phase1(); run_phase2(); print(build_report())
