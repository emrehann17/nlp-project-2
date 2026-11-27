"""Offline CLI guards; synthetic outcomes never become experiment evidence."""

import contextlib
import io
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import patch

from src import pilot_test, run_experiment


class SafeCLITests(unittest.TestCase):
    def check_exit(self, module, argument, expected, entrypoint=False):
        with contextlib.ExitStack() as stack:
            guards = [stack.enter_context(patch(target, side_effect=AssertionError(target)))
                      for target in (
                          "requests.sessions.Session.request", "socket.socket.connect",
                          "datasets.load_dataset", "datasets.load_dataset_builder",
                          "src.prepare_dataset.validate_saved_dataset", "pathlib.Path.mkdir",
                          "src.ollama_client.inspect_server", "src.ollama_client.translate",
                          "src.pilot_test.inspect_server", "src.pilot_test.validate_saved_dataset",
                          "src.run_experiment.run_experiment", "signal.signal")]
            output, errors = io.StringIO(), io.StringIO()
            stack.enter_context(contextlib.redirect_stdout(output))
            stack.enter_context(contextlib.redirect_stderr(errors))
            with self.assertRaises(SystemExit) as caught:
                if entrypoint:
                    stack.enter_context(patch.object(sys, "argv", [module.__name__, argument]))
                    runpy.run_module(module.__name__, run_name="__main__")
                else:
                    module.main([argument])
            self.assertEqual(caught.exception.code, expected)
            self.assertIn("usage:", output.getvalue() if expected == 0 else errors.getvalue())
            for guard in guards:
                guard.assert_not_called()

    def test_pilot_help_has_no_side_effects(self):
        self.check_exit(pilot_test, "--help", 0)

    def test_pilot_unknown_argument_has_no_side_effects(self):
        self.check_exit(pilot_test, "--invalid-option", 2)

    def test_main_help_has_no_side_effects(self):
        self.check_exit(run_experiment, "--help", 0)

    def test_main_unknown_argument_has_no_side_effects(self):
        self.check_exit(run_experiment, "--invalid-option", 2)

    def test_module_entrypoints_help_has_no_side_effects(self):
        for module in (pilot_test, run_experiment):
            with self.subTest(module=module.__name__):
                self.check_exit(module, "--help", 0, entrypoint=True)

    def test_module_entrypoints_unknown_argument_has_no_side_effects(self):
        for module in (pilot_test, run_experiment):
            with self.subTest(module=module.__name__):
                self.check_exit(module, "unexpected-positional-argument", 2, entrypoint=True)

    def test_main_no_arguments_preserves_runner_and_exit_status(self):
        with patch("requests.sessions.Session.request") as http, patch("signal.signal"), \
                patch.object(run_experiment, "run_experiment") as runner:
            for status, code in (("completed", 0), ("failed", 1), ("interrupted", 130)):
                runner.reset_mock()
                runner.return_value = (None, {"status": status})
                self.assertEqual(run_experiment.main([]), code)
                runner.assert_called_once_with()
            http.assert_not_called()

    def test_pilot_no_arguments_preserves_preflight_path(self):
        with tempfile.TemporaryDirectory() as folder, \
                patch.object(pilot_test.config, "PILOT_DIR", Path(folder)), \
                patch.object(pilot_test, "inspect_server", return_value={"errors": ["Synthetic blocked preflight"], "warnings": []}) as preflight, \
                patch.object(pilot_test, "validate_saved_dataset", return_value=[]) as dataset, \
                patch.object(pilot_test, "translate") as translate, \
                patch("requests.sessions.Session.request") as http, \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(pilot_test.main([]), 1)
            self.assertEqual(len(list(Path(folder).glob("*/summary.json"))), 1)
            preflight.assert_called_once_with()
            dataset.assert_called_once_with()
            translate.assert_not_called()
            http.assert_not_called()


if __name__ == "__main__":
    unittest.main()
