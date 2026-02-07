import unittest
from unittest.mock import patch

from lotares.pipeline import _ensure_ollama_model_available, _is_local_ollama_url


class OllamaLocalUrlTests(unittest.TestCase):
    def test_loopback_urls_are_local(self):
        self.assertTrue(_is_local_ollama_url("http://localhost:11434"))
        self.assertTrue(_is_local_ollama_url("http://127.0.0.1:11434"))
        self.assertTrue(_is_local_ollama_url("http://127.2.3.4:11434"))
        self.assertTrue(_is_local_ollama_url("http://[::1]:11434"))

    def test_non_loopback_urls_are_not_local(self):
        self.assertFalse(_is_local_ollama_url("http://0.0.0.0:11434"))
        self.assertFalse(_is_local_ollama_url("http://192.168.0.10:11434"))
        self.assertFalse(_is_local_ollama_url("http://example.com:11434"))

    def test_auto_pull_allows_ipv6_loopback(self):
        with patch("lotares.pipeline._fetch_ollama_models", side_effect=[set(), {"gemma3:12b-it-qat"}]), \
             patch("lotares.pipeline.subprocess.run") as mock_run:
            _ensure_ollama_model_available(
                "http://[::1]:11434",
                "gemma3:12b-it-qat",
                allow_online=True,
            )
        mock_run.assert_called_once()

    def test_auto_pull_remote_error_lists_allowed_hosts(self):
        with patch("lotares.pipeline._fetch_ollama_models", return_value=set()):
            with self.assertRaises(RuntimeError) as ctx:
                _ensure_ollama_model_available(
                    "http://192.168.0.10:11434",
                    "gemma3:12b-it-qat",
                    allow_online=True,
                )
        msg = str(ctx.exception)
        self.assertIn("allowed: localhost, 127.0.0.0/8, ::1", msg)


if __name__ == "__main__":
    unittest.main()
