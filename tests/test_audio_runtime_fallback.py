import os
import tempfile
import unittest
from unittest.mock import patch

from lotares.audio import run_separate_vocals, split_audio_into_chunks


class AudioRuntimeFallbackTests(unittest.TestCase):
    def test_vad_gpu_failure_retries_cpu_before_fixed_chunking(self):
        with tempfile.TemporaryDirectory(prefix="lotares_test_chunks_") as temp_dir:
            with patch("lotares.audio.get_duration", return_value=120.0), \
                 patch(
                     "lotares.vad.find_chunk_boundaries_with_vad",
                     side_effect=[RuntimeError("gpu failure"), [(0.0, 60.0), (60.0, 60.0)]],
                 ) as vad_mock, \
                 patch("lotares.vad.release_vad_model"), \
                 patch("lotares.audio._run_ffmpeg_command"):
                chunks = split_audio_into_chunks(
                    "dummy.wav",
                    chunk_duration=60,
                    use_vad=True,
                    temp_dir=temp_dir,
                    vad_device="gpu",
                )

        self.assertEqual(len(chunks), 2)
        self.assertEqual(vad_mock.call_count, 2)
        self.assertEqual(vad_mock.call_args_list[0].kwargs["device"], "gpu")
        self.assertEqual(vad_mock.call_args_list[1].kwargs["device"], "cpu")

    def test_demucs_gpu_failure_retries_cpu(self):
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as in_fp, \
             tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as vocals_fp:
            input_path = in_fp.name
            vocals_src = vocals_fp.name

        output_path = input_path + ".vocals.wav"
        try:
            with patch(
                "lotares.audio._run_demucs_inprocess",
                side_effect=[RuntimeError("cuda init"), None],
            ) as demucs_mock, patch(
                "lotares.audio._find_demucs_vocals_path",
                return_value=vocals_src,
            ):
                out = run_separate_vocals(
                    input_path=input_path,
                    model_name="htdemucs",
                    output_path=output_path,
                    device="gpu",
                )

            self.assertEqual(out, output_path)
            self.assertTrue(os.path.exists(output_path))
            self.assertEqual(demucs_mock.call_count, 2)
            self.assertEqual(demucs_mock.call_args_list[0].kwargs["device"], "gpu")
            self.assertEqual(demucs_mock.call_args_list[1].kwargs["device"], "cpu")
        finally:
            if os.path.exists(input_path):
                os.remove(input_path)
            if os.path.exists(vocals_src):
                os.remove(vocals_src)
            if os.path.exists(output_path):
                os.remove(output_path)


if __name__ == "__main__":
    unittest.main()
