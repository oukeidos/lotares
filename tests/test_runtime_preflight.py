import unittest
from types import SimpleNamespace
from unittest.mock import patch

from lotares.runtime_preflight import check_torchaudio_audio_io_stack, run_cuda_canary


class RuntimePreflightTests(unittest.TestCase):
    def test_torchaudio_2_10_requires_torchcodec(self):
        def _fake_import(name):
            if name == "torchaudio":
                return SimpleNamespace(__version__="2.10.0+cu128")
            if name == "torchcodec":
                raise ModuleNotFoundError("torchcodec")
            raise AssertionError(f"unexpected module import: {name}")

        with patch("lotares.runtime_preflight.importlib.import_module", side_effect=_fake_import):
            ok, message = check_torchaudio_audio_io_stack()

        self.assertFalse(ok)
        self.assertIn("torchcodec", message)

    def test_torchaudio_2_8_does_not_require_torchcodec(self):
        calls = []

        def _fake_import(name):
            calls.append(name)
            if name == "torchaudio":
                return SimpleNamespace(__version__="2.8.1")
            raise AssertionError(f"unexpected module import: {name}")

        with patch("lotares.runtime_preflight.importlib.import_module", side_effect=_fake_import):
            ok, message = check_torchaudio_audio_io_stack()

        self.assertTrue(ok)
        self.assertIsNone(message)
        self.assertEqual(calls, ["torchaudio"])

    def test_cuda_canary_reports_false_when_cuda_unavailable(self):
        with patch("lotares.runtime_preflight.torch.cuda.is_available", return_value=False):
            ok, message = run_cuda_canary()

        self.assertFalse(ok)
        self.assertIn("is_available", message)


if __name__ == "__main__":
    unittest.main()
