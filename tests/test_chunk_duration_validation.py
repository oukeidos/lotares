import os
import tempfile
import unittest
from unittest.mock import patch

from lotares.audio import apply_eq_filter, split_audio_into_chunks
from lotares.cli_args import parse_run_config


class ChunkDurationValidationTests(unittest.TestCase):
    def test_parse_rejects_directory_input(self):
        with self.assertRaises(ValueError):
            parse_run_config(["/tmp", "out.srt"])

    def test_parse_rejects_chunk_duration_below_five(self):
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as fp:
            input_path = fp.name
        try:
            with self.assertRaises(SystemExit):
                parse_run_config([input_path, "--chunk-duration", "4"])
        finally:
            os.remove(input_path)

    def test_parse_rejects_hpf_below_20(self):
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as fp:
            input_path = fp.name
        try:
            with self.assertRaises(SystemExit):
                parse_run_config([input_path, "--hpf", "19"])
        finally:
            os.remove(input_path)

    def test_parse_rejects_non_positive_batch_and_tokens(self):
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as fp:
            input_path = fp.name
        try:
            with self.assertRaises(SystemExit):
                parse_run_config([input_path, "--max-batch-size", "0"])
            with self.assertRaises(SystemExit):
                parse_run_config([input_path, "--max-new-tokens", "0"])
        finally:
            os.remove(input_path)

    def test_runtime_guard_rejects_invalid_numeric_values(self):
        with self.assertRaises(ValueError):
            split_audio_into_chunks("dummy.wav", chunk_duration=4)
        with self.assertRaises(ValueError):
            split_audio_into_chunks("dummy.wav", chunk_duration=10, vad_threshold=1.0)
        with self.assertRaises(ValueError):
            split_audio_into_chunks("dummy.wav", chunk_duration=10, speech_pad_ms=-1)
        with self.assertRaises(ValueError):
            split_audio_into_chunks(
                "dummy.wav",
                chunk_duration=10,
                vad_chunking_mode="silence_search",
                vad_search_window=11.0,
            )
        with self.assertRaises(ValueError):
            split_audio_into_chunks(
                "dummy.wav",
                chunk_duration=10,
                vad_chunking_mode="invalid_mode",
            )
        with self.assertRaises(ValueError):
            apply_eq_filter("dummy.wav", hpf_freq=19)

    def test_split_falls_back_to_single_chunk_when_duration_probe_fails(self):
        with patch("lotares.audio.get_duration", return_value=None):
            chunks = split_audio_into_chunks("dummy.wav", chunk_duration=60)
        self.assertEqual(chunks, [(0.0, "dummy.wav")])

    def test_parse_accepts_boundary_values(self):
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as fp:
            input_path = fp.name
        try:
            cfg = parse_run_config(
                [
                    input_path,
                    "--chunk-duration",
                    "5",
                    "--vad-search-window",
                    "5",
                    "--hpf",
                    "20",
                    "--max-batch-size",
                    "1",
                    "--max-new-tokens",
                    "1",
                ]
            )
            self.assertEqual(cfg.chunk_duration, 5)
            self.assertEqual(cfg.hpf, 20)
            self.assertEqual(cfg.max_batch_size, 1)
            self.assertEqual(cfg.max_new_tokens, 1)
        finally:
            os.remove(input_path)

    def test_parse_defaults_to_silence_search_chunking_mode(self):
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as fp:
            input_path = fp.name
        try:
            cfg = parse_run_config(
                [
                    input_path,
                ]
            )
            self.assertEqual(cfg.vad_chunking_mode, "silence_search")
            self.assertIsNone(cfg.lang)
        finally:
            os.remove(input_path)

    def test_parse_accepts_explicit_language_value(self):
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as fp:
            input_path = fp.name
        try:
            cfg = parse_run_config(
                [
                    input_path,
                    "--lang",
                    "Japanese",
                ]
            )
            self.assertEqual(cfg.lang, "Japanese")
        finally:
            os.remove(input_path)

    def test_parse_rejects_invalid_vad_threshold(self):
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as fp:
            input_path = fp.name
        try:
            with self.assertRaises(ValueError):
                parse_run_config([input_path, "--vad-threshold", "1.0"])
        finally:
            os.remove(input_path)

    def test_parse_rejects_negative_speech_pad(self):
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as fp:
            input_path = fp.name
        try:
            with self.assertRaises(SystemExit):
                parse_run_config([input_path, "--speech-pad-ms", "-1"])
        finally:
            os.remove(input_path)

    def test_parse_rejects_silence_search_window_over_chunk_duration(self):
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as fp:
            input_path = fp.name
        try:
            with self.assertRaises(ValueError):
                parse_run_config(
                    [
                        input_path,
                        "--chunk-duration",
                        "10",
                        "--vad-chunking-mode",
                        "silence_search",
                        "--vad-search-window",
                        "11",
                    ]
                )
        finally:
            os.remove(input_path)

    def test_parse_accepts_large_search_window_in_speech_merge_mode(self):
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as fp:
            input_path = fp.name
        try:
            cfg = parse_run_config(
                [
                    input_path,
                    "--chunk-duration",
                    "10",
                    "--vad-chunking-mode",
                    "speech_merge",
                    "--vad-search-window",
                    "99",
                ]
            )
            self.assertEqual(cfg.vad_chunking_mode, "speech_merge")
            self.assertEqual(cfg.vad_search_window, 99.0)
        finally:
            os.remove(input_path)

    def test_parse_uses_legacy_defaults_for_silence_search(self):
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as fp:
            input_path = fp.name
        try:
            cfg = parse_run_config(
                [
                    input_path,
                    "--vad-chunking-mode",
                    "silence_search",
                ]
            )
            self.assertEqual(cfg.vad_threshold, 0.5)
            self.assertEqual(cfg.speech_pad_ms, 30)
        finally:
            os.remove(input_path)

    def test_parse_keeps_explicit_threshold_and_pad_for_silence_search(self):
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as fp:
            input_path = fp.name
        try:
            cfg = parse_run_config(
                [
                    input_path,
                    "--vad-chunking-mode",
                    "silence_search",
                    "--vad-threshold",
                    "0.4",
                    "--speech-pad-ms",
                    "120",
                ]
            )
            self.assertEqual(cfg.vad_threshold, 0.4)
            self.assertEqual(cfg.speech_pad_ms, 120)
        finally:
            os.remove(input_path)


if __name__ == "__main__":
    unittest.main()
