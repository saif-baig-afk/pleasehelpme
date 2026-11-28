"""Step 1-2: download automated sources (airport reference, schedules, weather)."""
import _bootstrap  # noqa: F401
from src.data_collection.download import run_all

if __name__ == "__main__":
    run_all()
