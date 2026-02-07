import os
import tempfile
import unittest
from unittest.mock import patch

from lotares.output_manager import validate_output_targets


class OutputConfirmationPolicyTests(unittest.TestCase):
    def test_non_interactive_mode_requires_yes_for_existing_outputs(self):
        with tempfile.NamedTemporaryFile(suffix=".srt", delete=False) as fp:
            output_path = fp.name
        try:
            with patch("lotares.output_manager._is_interactive_stdin", return_value=False):
                with self.assertRaises(ValueError) as ctx:
                    validate_output_targets([("srt", output_path)], assume_yes=False)
            self.assertIn("Non-interactive mode detected", str(ctx.exception))
        finally:
            os.remove(output_path)

    def test_non_interactive_mode_allows_yes_for_existing_outputs(self):
        with tempfile.NamedTemporaryFile(suffix=".srt", delete=False) as fp:
            output_path = fp.name
        try:
            with patch("lotares.output_manager._is_interactive_stdin", return_value=False):
                validate_output_targets([("srt", output_path)], assume_yes=True)
        finally:
            os.remove(output_path)


if __name__ == "__main__":
    unittest.main()
