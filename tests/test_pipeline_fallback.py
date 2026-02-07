import unittest
from types import SimpleNamespace
from unittest.mock import patch

from lotares.cli_args import RunConfig
from lotares.normalizers import fallback_segment_for_chunk
from lotares.pipeline import _run_llm_segmentation, run_pipeline
from lotares.segments import Segment


def _asr_result(text, start, end):
    item = SimpleNamespace(text=text, start_time=start, end_time=end)
    return SimpleNamespace(text=text, time_stamps=SimpleNamespace(items=[item]))


def _asr_result_without_timestamps(text):
    return SimpleNamespace(text=text, time_stamps=SimpleNamespace(items=[]))


def _make_config(llm="none"):
    return RunConfig(
        input_path="input.wav",
        output_path="output.srt",
        model="0.6B",
        lang="Japanese",
        llm=llm,
        ollama_url="http://localhost:11434",
        prompt="medium",
        separate_vocals=False,
        vocal_model=None,
        use_vad=False,
        chunk_duration=60,
        hpf=None,
        loudnorm=False,
        save_asr_raw=None,
        save_align_raw=None,
        save_llm_input=None,
        save_llm_raw=None,
        max_batch_size=1,
        max_new_tokens=1024,
        device_default="cpu",
        vad_device="cpu",
        demucs_device="cpu",
        asr_device="cpu",
        aligner_device="cpu",
        llm_device="cpu",
        assume_yes=True,
    )


class FakeASR:
    def __init__(self, *args, **kwargs):
        self._by_chunk = {
            "chunk_1.wav": [_asr_result("A", 0.0, 1.0)],
            "chunk_2.wav": [_asr_result("B", 0.0, 1.0)],
        }

    def transcribe(self, chunk_path, language=None):
        return self._by_chunk[chunk_path]

    def release_memory(self):
        return None


class PipelineFallbackTests(unittest.TestCase):
    def test_fallback_segment_for_chunk_uses_whole_chunk_text(self):
        segment = fallback_segment_for_chunk(
            3.0,
            [_asr_result("hello", 0.2, 0.7), _asr_result("world", 0.7, 1.2)],
            source="test",
        )

        self.assertIsNotNone(segment)
        self.assertEqual(segment.text, "hello world")
        self.assertAlmostEqual(segment.start, 3.2)
        self.assertAlmostEqual(segment.end, 4.2)
        self.assertEqual(segment.source, "test")

    def test_run_llm_segmentation_falls_back_per_failed_chunk(self):
        config = _make_config(llm="12B")
        results_by_chunk = [
            (0.0, [_asr_result("first", 0.0, 1.0)]),
            (2.0, [_asr_result("second", 0.0, 1.0)]),
        ]

        with patch("lotares.llm.call_ollama_segmentation", side_effect=[None, ["second"]]), \
             patch("lotares.llm.unload_model"), \
             patch(
                 "lotares.pipeline.map_segments_to_timestamps_with_stats",
                 return_value={
                     "segments": [{"start": 2.0, "end": 3.0, "text": "second"}],
                     "total_lines": 1,
                     "matched_lines": 1,
                     "failed_lines": 0,
                     "consecutive_fail_max": 0,
                 },
             ):
            segments = _run_llm_segmentation(results_by_chunk, config, "gemma3:12b-it-qat")

        self.assertEqual(len(segments), 2)
        self.assertEqual(segments[0].text, "first")
        self.assertEqual(segments[1].text, "second")

    def test_run_llm_segmentation_falls_back_when_word_pool_is_empty(self):
        config = _make_config(llm="12B")
        results_by_chunk = [
            (5.0, [_asr_result_without_timestamps("no timestamps here")]),
        ]

        with patch("lotares.llm.call_ollama_segmentation", return_value=["no timestamps here"]), \
             patch("lotares.llm.unload_model"):
            segments = _run_llm_segmentation(results_by_chunk, config, "gemma3:12b-it-qat")

        self.assertEqual(len(segments), 1)
        self.assertEqual(segments[0].text, "no timestamps here")
        self.assertEqual(segments[0].start, 5.0)
        self.assertEqual(segments[0].end, 5.0)

    def test_run_pipeline_llm_none_uses_dict_segments(self):
        config = _make_config(llm="none")
        captured = {}

        def fake_generate_srt(segments):
            captured["segments"] = segments
            return "SRT"

        with patch("lotares.pipeline._validate_local_gpu_requirements"), \
             patch("lotares.pipeline.get_duration", return_value=2.0), \
             patch("lotares.pipeline.extract_audio", return_value="work.wav"), \
             patch("lotares.pipeline.ensure_asr_format", return_value="asr.wav"), \
             patch("lotares.pipeline.split_audio_into_chunks", return_value=[(0.0, "chunk_1.wav"), (1.0, "chunk_2.wav")]), \
             patch("lotares.pipeline.Qwen3ASR", return_value=FakeASR()), \
             patch("lotares.pipeline.write_asr_raw"), \
             patch("lotares.pipeline.write_align_raw"), \
             patch("lotares.pipeline.write_srt"), \
             patch("lotares.pipeline.generate_srt", side_effect=fake_generate_srt):
            run_pipeline(config)

        self.assertEqual([s.text for s in captured["segments"]], ["A", "B"])
        self.assertTrue(all(isinstance(s, Segment) for s in captured["segments"]))

    def test_run_pipeline_global_fallback_uses_chunk_segments(self):
        config = _make_config(llm="12B")
        captured = {}

        def fake_generate_srt(segments):
            captured["segments"] = segments
            return "SRT"

        with patch("lotares.pipeline._validate_local_gpu_requirements"), \
             patch("lotares.pipeline.get_duration", return_value=2.0), \
             patch("lotares.pipeline.extract_audio", return_value="work.wav"), \
             patch("lotares.pipeline.ensure_asr_format", return_value="asr.wav"), \
             patch("lotares.pipeline.split_audio_into_chunks", return_value=[(0.0, "chunk_1.wav"), (1.0, "chunk_2.wav")]), \
             patch("lotares.pipeline.Qwen3ASR", return_value=FakeASR()), \
             patch("lotares.pipeline.write_asr_raw"), \
             patch("lotares.pipeline.write_align_raw"), \
             patch("lotares.pipeline.write_srt"), \
             patch("lotares.pipeline._ensure_ollama_model_available"), \
             patch("lotares.pipeline._run_llm_segmentation", return_value=[]), \
             patch("lotares.pipeline.generate_srt", side_effect=fake_generate_srt):
            run_pipeline(config)

        self.assertEqual([s.text for s in captured["segments"]], ["A", "B"])
        self.assertTrue(all(isinstance(s, Segment) for s in captured["segments"]))

    def test_run_pipeline_llm_precheck_failure_falls_back_to_asr_segments(self):
        config = _make_config(llm="12B")
        captured = {}

        def fake_generate_srt(segments):
            captured["segments"] = segments
            return "SRT"

        with patch("lotares.pipeline._validate_local_gpu_requirements"), \
             patch("lotares.pipeline.get_duration", return_value=2.0), \
             patch("lotares.pipeline.extract_audio", return_value="work.wav"), \
             patch("lotares.pipeline.ensure_asr_format", return_value="asr.wav"), \
             patch("lotares.pipeline.split_audio_into_chunks", return_value=[(0.0, "chunk_1.wav"), (1.0, "chunk_2.wav")]), \
             patch("lotares.pipeline.Qwen3ASR", return_value=FakeASR()), \
             patch("lotares.pipeline.write_asr_raw"), \
             patch("lotares.pipeline.write_align_raw"), \
             patch("lotares.pipeline.write_srt"), \
             patch("lotares.pipeline._ensure_ollama_model_available", side_effect=RuntimeError("ollama down")), \
             patch("lotares.pipeline.generate_srt", side_effect=fake_generate_srt):
            run_pipeline(config)

        self.assertEqual([s.text for s in captured["segments"]], ["A", "B"])
        self.assertTrue(all(isinstance(s, Segment) for s in captured["segments"]))

    def test_run_pipeline_llm_non_runtime_error_falls_back_to_asr_segments(self):
        config = _make_config(llm="12B")
        captured = {}

        def fake_generate_srt(segments):
            captured["segments"] = segments
            return "SRT"

        with patch("lotares.pipeline._validate_local_gpu_requirements"), \
             patch("lotares.pipeline.get_duration", return_value=2.0), \
             patch("lotares.pipeline.extract_audio", return_value="work.wav"), \
             patch("lotares.pipeline.ensure_asr_format", return_value="asr.wav"), \
             patch("lotares.pipeline.split_audio_into_chunks", return_value=[(0.0, "chunk_1.wav"), (1.0, "chunk_2.wav")]), \
             patch("lotares.pipeline.Qwen3ASR", return_value=FakeASR()), \
             patch("lotares.pipeline.write_asr_raw"), \
             patch("lotares.pipeline.write_align_raw"), \
             patch("lotares.pipeline.write_srt"), \
             patch("lotares.pipeline._ensure_ollama_model_available"), \
             patch("lotares.pipeline._run_llm_segmentation", side_effect=ValueError("bad llm output")), \
             patch("lotares.pipeline.generate_srt", side_effect=fake_generate_srt):
            run_pipeline(config)

        self.assertEqual([s.text for s in captured["segments"]], ["A", "B"])
        self.assertTrue(all(isinstance(s, Segment) for s in captured["segments"]))


if __name__ == "__main__":
    unittest.main()
