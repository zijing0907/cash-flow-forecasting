"""Run the whole analysis: python run_pipeline.py"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from cashflow.pipeline import main  # noqa: E402

if __name__ == "__main__":
    main()
