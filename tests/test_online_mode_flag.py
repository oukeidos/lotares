import os
import tempfile
import unittest

from lotares.cli_args import build_parser, parse_run_config


class RuntimeFlagPolicyTests(unittest.TestCase):
    def test_online_flag_is_not_available_in_run_mode(self):
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as fp:
            input_path = fp.name
        try:
            with self.assertRaises(SystemExit):
                parse_run_config([input_path, "--online"])
        finally:
            os.remove(input_path)

    def test_trust_remote_code_flag_is_not_available_in_run_mode(self):
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as fp:
            input_path = fp.name
        try:
            with self.assertRaises(SystemExit):
                parse_run_config([input_path, "--trust-remote-code"])
        finally:
            os.remove(input_path)

    def test_help_includes_setup_details(self):
        help_text = build_parser().format_help()
        self.assertIn("lotares --setup", help_text)
        self.assertIn("--setup-asr", help_text)
        self.assertIn("--setup-llm", help_text)
        self.assertIn("--all-models", help_text)


if __name__ == "__main__":
    unittest.main()
