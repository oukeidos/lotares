import io
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch

from lotares import cli
from lotares.audio import get_duration
from lotares.pipeline import RunResult


class DurationMetricsTests(unittest.TestCase):
    def test_get_duration_returns_none_on_probe_failure(self):
        with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as fp:
            bad_path = fp.name
            fp.write(b"not media")
        try:
            self.assertIsNone(get_duration(bad_path))
        finally:
            os.remove(bad_path)

    def test_cli_prints_unknown_and_na_for_missing_duration(self):
        with tempfile.NamedTemporaryFile(suffix=".srt", delete=False) as fp:
            output_path = fp.name
            fp.write(b"1\n00:00:00,000 --> 00:00:01,000\nhello\n")

        try:
            stdout_buf = io.StringIO()
            stderr_buf = io.StringIO()
            config = SimpleNamespace(assume_yes=True, llm="none")
            with patch("lotares.cli.parse_run_config", return_value=config), \
                 patch("lotares.cli._ensure_runtime_binaries_ready"), \
                 patch("lotares.cli._ensure_ollama_cli_ready"), \
                 patch("lotares.cli.collect_output_targets", return_value=[]), \
                 patch("lotares.cli.validate_output_targets_preflight"), \
                 patch("lotares.cli.validate_output_targets"), \
                 patch(
                     "lotares.cli.run_pipeline",
                     return_value=RunResult(output_path=output_path, input_duration=None, total_time=2.0),
                 ), \
                 redirect_stdout(stdout_buf), \
                 redirect_stderr(stderr_buf):
                code = cli.main([])

            self.assertEqual(code, 0)
            out = stdout_buf.getvalue()
            self.assertIn("[CLI] Input duration: unknown", out)
            self.assertIn("[CLI] Real-time factor (RTF): N/A", out)
        finally:
            os.remove(output_path)


if __name__ == "__main__":
    unittest.main()
