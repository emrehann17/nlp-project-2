"""Run only archive-independent tests; do not imply the full archive suite passed."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
NAMES = ["test_metrics.MetricTests", "test_metrics.PilotIntegrityTests",
         "test_analysis.AnalysisFunctionsTests", "test_safe_cli.SafeCLITests"]

if __name__ == "__main__":
    with patch("requests.sessions.Session.request", side_effect=AssertionError("Offline suite attempted HTTP")), \
            patch("socket.socket.connect", side_effect=AssertionError("Offline suite attempted a connection")):
        suite = unittest.defaultTestLoader.loadTestsFromNames(NAMES)
        result = unittest.TextTestRunner(verbosity=2).run(suite)
    raise SystemExit(0 if result.wasSuccessful() else 1)
