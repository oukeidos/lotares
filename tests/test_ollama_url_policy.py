import os
import tempfile
import unittest

from lotares.cli_args import parse_run_config, parse_setup_config


class OllamaUrlPolicyTests(unittest.TestCase):
    def test_run_blocks_insecure_remote_http_by_default(self):
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as fp:
            input_path = fp.name
        try:
            with self.assertRaises(ValueError):
                parse_run_config([input_path, "--ollama-url", "http://192.168.0.10:11434"])
        finally:
            os.remove(input_path)

    def test_run_allows_insecure_remote_http_with_explicit_override(self):
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as fp:
            input_path = fp.name
        try:
            cfg = parse_run_config(
                [
                    input_path,
                    "--ollama-url",
                    "http://192.168.0.10:11434",
                    "--allow-insecure-ollama-url",
                ]
            )
            self.assertEqual(cfg.ollama_url, "http://192.168.0.10:11434")
        finally:
            os.remove(input_path)

    def test_run_allows_remote_https_by_default(self):
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as fp:
            input_path = fp.name
        try:
            cfg = parse_run_config([input_path, "--ollama-url", "https://example.com:11434"])
            self.assertEqual(cfg.ollama_url, "https://example.com:11434")
        finally:
            os.remove(input_path)

    def test_setup_blocks_insecure_remote_http_by_default(self):
        with self.assertRaises(ValueError):
            parse_setup_config(["--setup", "--ollama-url", "http://192.168.0.10:11434"])

    def test_setup_allows_insecure_remote_http_with_override(self):
        cfg = parse_setup_config(
            [
                "--setup",
                "--ollama-url",
                "http://192.168.0.10:11434",
                "--allow-insecure-ollama-url",
            ]
        )
        self.assertEqual(cfg.ollama_url, "http://192.168.0.10:11434")


if __name__ == "__main__":
    unittest.main()
