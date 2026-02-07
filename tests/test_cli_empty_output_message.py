import io
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch

from lotares import cli
from lotares.pipeline import RunResult


class CliEmptyOutputMessageTests(unittest.TestCase):
    def test_empty_output_prints_done_warning_to_stderr(self):
        with tempfile.NamedTemporaryFile(suffix=".srt", delete=False) as fp:
            output_path = fp.name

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
                     return_value=RunResult(output_path=output_path, input_duration=1.0, total_time=2.0),
                 ), \
                 redirect_stdout(stdout_buf), \
                 redirect_stderr(stderr_buf):
                code = cli.main([])

            self.assertEqual(code, 0)
            self.assertIn("[CLI] Completed with empty subtitle output.", stderr_buf.getvalue())
            self.assertNotIn("[CLI] Completed. SRT saved", stdout_buf.getvalue())
        finally:
            os.remove(output_path)

    def test_non_empty_output_prints_done_to_stdout(self):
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
                     return_value=RunResult(output_path=output_path, input_duration=1.0, total_time=2.0),
                 ), \
                 redirect_stdout(stdout_buf), \
                 redirect_stderr(stderr_buf):
                code = cli.main([])

            self.assertEqual(code, 0)
            self.assertIn("[CLI] Completed. SRT saved:", stdout_buf.getvalue())
            self.assertNotIn("empty subtitle output", stderr_buf.getvalue())
        finally:
            os.remove(output_path)


if __name__ == "__main__":
    unittest.main()
