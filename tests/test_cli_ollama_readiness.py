import unittest
from types import SimpleNamespace
from unittest.mock import patch

from lotares import cli


class CliOllamaReadinessTests(unittest.TestCase):
    def test_skip_check_when_llm_none(self):
        config = SimpleNamespace(llm="none")
        with patch("lotares.cli.shutil.which") as which_mock, \
             patch("lotares.cli.subprocess.run") as run_mock:
            cli._ensure_ollama_cli_ready(config)
        which_mock.assert_not_called()
        run_mock.assert_not_called()

    def test_missing_ollama_binary_raises(self):
        config = SimpleNamespace(llm="12B")
        with patch("lotares.cli.shutil.which", return_value=None):
            with self.assertRaises(RuntimeError):
                cli._ensure_ollama_cli_ready(config)

    def test_nonzero_ollama_version_raises(self):
        config = SimpleNamespace(llm="12B")
        fake_result = SimpleNamespace(returncode=1, stderr="boom")
        with patch("lotares.cli.shutil.which", return_value="/usr/bin/ollama"), \
             patch("lotares.cli.subprocess.run", return_value=fake_result):
            with self.assertRaises(RuntimeError):
                cli._ensure_ollama_cli_ready(config)

    def test_main_fails_before_pipeline_when_ollama_not_ready(self):
        config = SimpleNamespace(llm="12B", separate_vocals=False, assume_yes=True)
        with patch("lotares.cli.parse_run_config", return_value=config), \
             patch("lotares.cli._ensure_runtime_binaries_ready"), \
             patch("lotares.cli._ensure_ollama_cli_ready", side_effect=RuntimeError("no ollama")), \
             patch("lotares.cli.run_pipeline") as run_pipeline:
            code = cli.main([])
        self.assertEqual(code, 1)
        run_pipeline.assert_not_called()

    def test_missing_ffmpeg_binary_raises(self):
        config = SimpleNamespace(llm="none", separate_vocals=False)
        with patch("lotares.cli.shutil.which", side_effect=lambda name: None if name == "ffmpeg" else "/usr/bin/tool"):
            with self.assertRaises(RuntimeError):
                cli._ensure_runtime_binaries_ready(config)

    def test_missing_demucs_raises_only_when_vocal_separation_enabled(self):
        config = SimpleNamespace(llm="none", separate_vocals=True)
        with patch("lotares.cli.shutil.which", side_effect=lambda name: "/usr/bin/ffmpeg" if name == "ffmpeg" else None), \
             patch("lotares.cli.subprocess.run", return_value=SimpleNamespace(returncode=0, stderr="")), \
             patch("lotares.cli.importlib.import_module", side_effect=ModuleNotFoundError("demucs")):
            with self.assertRaises(RuntimeError):
                cli._ensure_runtime_binaries_ready(config)

    def test_main_fails_fast_when_ffmpeg_missing(self):
        config = SimpleNamespace(llm="none", separate_vocals=False, assume_yes=True)
        with patch("lotares.cli.parse_run_config", return_value=config), \
             patch("lotares.cli._ensure_runtime_binaries_ready", side_effect=RuntimeError("no ffmpeg")), \
             patch("lotares.cli.run_pipeline") as run_pipeline:
            code = cli.main([])
        self.assertEqual(code, 1)
        run_pipeline.assert_not_called()


if __name__ == "__main__":
    unittest.main()
