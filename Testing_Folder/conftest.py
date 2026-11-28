import os
import sys
from pathlib import Path

# Let tests import viewer, input_output and snr_analysis from "GUI Application"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "GUI Application"))
# ...and the shared test helpers (synthetic_recordings.py) from this folder
sys.path.insert(0, str(Path(__file__).resolve().parent))

# Run Qt without opening any windows
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

# The `qapp` and `qtbot` fixtures come from pytest-qt (pip install pytest-qt).
# Only the integration and E2E tests use them; unit tests must not touch Qt.
