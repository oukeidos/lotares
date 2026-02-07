import unittest
from types import SimpleNamespace
from unittest.mock import patch

from lotares.cli import main


class CliSetupDispatchTests(unittest.TestCase):
    def test_setup_mode_dispatches_without_run_pipeline(self):
        setup_cfg = SimpleNamespace(asr_models=("1.7B",), llm_models=("12B",), ollama_url="http://localhost:11434")
        with patch("lotares.cli.parse_setup_config", return_value=setup_cfg) as parse_setup, \
             patch("lotares.cli.run_setup") as run_setup, \
             patch("lotares.cli.parse_run_config", side_effect=AssertionError("run parser must not be called")):
            exit_code = main(["--setup"])

        self.assertEqual(exit_code, 0)
        parse_setup.assert_called_once_with(["--setup"])
        run_setup.assert_called_once_with(setup_cfg)


if __name__ == "__main__":
    unittest.main()
