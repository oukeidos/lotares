import unittest
from unittest.mock import patch

from lotares.pipeline import _resolve_device_choice, _resolve_llm_device_choice


class DeviceAutoResolutionTests(unittest.TestCase):
    def test_auto_resolves_gpu_when_cuda_available(self):
        self.assertEqual(_resolve_device_choice("auto", cuda_available=True), "gpu")

    def test_auto_resolves_cpu_when_cuda_unavailable(self):
        self.assertEqual(_resolve_device_choice("auto", cuda_available=False), "cpu")

    def test_llm_auto_local_uses_cuda_availability(self):
        with patch("lotares.pipeline._is_local_ollama_url", return_value=True):
            device, note = _resolve_llm_device_choice(
                "auto",
                "http://localhost:11434",
                cuda_available=True,
            )
        self.assertEqual(device, "gpu")
        self.assertIn("auto-local", note)

    def test_llm_auto_remote_avoids_forcing_cpu(self):
        with patch("lotares.pipeline._is_local_ollama_url", return_value=False):
            device, note = _resolve_llm_device_choice(
                "auto",
                "http://remote:11434",
                cuda_available=False,
            )
        self.assertEqual(device, "gpu")
        self.assertIn("auto-remote", note)


if __name__ == "__main__":
    unittest.main()
