import unittest
from types import SimpleNamespace
from unittest.mock import patch

from lotares.pipeline import RuntimeDevices, _resolve_stage_runtime_preferences


class PipelineStagePreflightTests(unittest.TestCase):
    def test_demucs_gpu_canary_failure_falls_back_to_cpu(self):
        config = SimpleNamespace(separate_vocals=True, use_vad=False)
        devices = RuntimeDevices(
            vad="cpu",
            demucs="gpu",
            asr="cpu",
            aligner="cpu",
            llm="cpu",
            llm_note=None,
        )
        with patch("lotares.pipeline.run_cuda_canary", return_value=(False, "cuda init failed")):
            use_vad, vad_device, demucs_device = _resolve_stage_runtime_preferences(config, devices)

        self.assertFalse(use_vad)
        self.assertEqual(vad_device, "cpu")
        self.assertEqual(demucs_device, "cpu")

    def test_vad_stack_failure_disables_vad(self):
        config = SimpleNamespace(separate_vocals=False, use_vad=True)
        devices = RuntimeDevices(
            vad="gpu",
            demucs="cpu",
            asr="cpu",
            aligner="cpu",
            llm="cpu",
            llm_note=None,
        )
        with patch(
            "lotares.pipeline.check_torchaudio_audio_io_stack",
            return_value=(False, "torchcodec missing"),
        ), patch("lotares.pipeline.run_cuda_canary") as canary:
            use_vad, vad_device, demucs_device = _resolve_stage_runtime_preferences(config, devices)

        self.assertFalse(use_vad)
        self.assertEqual(vad_device, "gpu")
        self.assertEqual(demucs_device, "cpu")
        canary.assert_not_called()

    def test_vad_gpu_canary_failure_falls_back_to_cpu(self):
        config = SimpleNamespace(separate_vocals=False, use_vad=True)
        devices = RuntimeDevices(
            vad="gpu",
            demucs="cpu",
            asr="cpu",
            aligner="cpu",
            llm="cpu",
            llm_note=None,
        )
        with patch(
            "lotares.pipeline.check_torchaudio_audio_io_stack",
            return_value=(True, None),
        ), patch("lotares.pipeline.run_cuda_canary", return_value=(False, "cuda error")):
            use_vad, vad_device, demucs_device = _resolve_stage_runtime_preferences(config, devices)

        self.assertTrue(use_vad)
        self.assertEqual(vad_device, "cpu")
        self.assertEqual(demucs_device, "cpu")


if __name__ == "__main__":
    unittest.main()
