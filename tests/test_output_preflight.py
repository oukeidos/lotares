import os
import tempfile
import unittest
from unittest.mock import patch

from lotares import cli
from lotares.path_preflight import validate_output_targets_preflight


class OutputPreflightTests(unittest.TestCase):
    def test_rejects_missing_parent_directory(self):
        with self.assertRaises(ValueError) as ctx:
            validate_output_targets_preflight([("srt", "/no/such/dir/out.srt")])
        self.assertIn("parent directory does not exist", str(ctx.exception))

    def test_rejects_directory_as_file_target(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            with self.assertRaises(ValueError) as ctx:
                validate_output_targets_preflight([("srt", temp_dir)])
        self.assertIn("points to a directory", str(ctx.exception))

    def test_accepts_valid_file_targets(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = os.path.join(temp_dir, "out.srt")
            validate_output_targets_preflight([("srt", output_path), ("asr_raw", None)])

    def test_cli_fails_before_pipeline_on_invalid_output(self):
        fake_config = object()
        with patch("lotares.cli.parse_run_config", return_value=fake_config), \
             patch("lotares.cli._ensure_runtime_binaries_ready"), \
             patch("lotares.cli._ensure_ollama_cli_ready"), \
             patch("lotares.cli.collect_output_targets", return_value=[("srt", "/no/such/dir/out.srt")]), \
             patch("lotares.cli.validate_output_targets") as validate_targets, \
             patch("lotares.cli.run_pipeline") as run_pipeline:
            exit_code = cli.main([])

        self.assertEqual(exit_code, 1)
        validate_targets.assert_not_called()
        run_pipeline.assert_not_called()


if __name__ == "__main__":
    unittest.main()
