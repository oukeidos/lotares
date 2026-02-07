import os
import tempfile
import unittest

from lotares.cli_args import parse_run_config


class LlmOptionDependencyTests(unittest.TestCase):
    def test_rejects_save_llm_input_when_llm_none(self):
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as fp:
            input_path = fp.name
        try:
            with self.assertRaises(ValueError):
                parse_run_config([input_path, "--llm", "none", "--save-llm-input", "/tmp/in.txt"])
        finally:
            os.remove(input_path)

    def test_rejects_save_llm_raw_when_llm_none(self):
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as fp:
            input_path = fp.name
        try:
            with self.assertRaises(ValueError):
                parse_run_config([input_path, "--llm", "none", "--save-llm-raw", "/tmp/out.json"])
        finally:
            os.remove(input_path)


if __name__ == "__main__":
    unittest.main()
