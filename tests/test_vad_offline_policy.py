import unittest
from unittest.mock import patch

import torch

from lotares.vad import (
    compute_force_split_max_duration,
    find_chunk_boundaries_with_vad,
    force_split_long_chunks,
    get_vad_model,
    merge_speech_segments,
    release_vad_model,
)


class VadOfflinePolicyTests(unittest.TestCase):
    def tearDown(self):
        release_vad_model()

    def test_offline_without_cache_fails_fast(self):
        with patch("lotares.vad._find_cached_silero_repo", return_value=None), \
             patch("lotares.vad.torch.hub.load") as load_mock:
            with self.assertRaises(RuntimeError):
                get_vad_model(device="cpu", allow_online=False)
        load_mock.assert_not_called()

    def test_vad_chunk_boundary_returns_none_when_duration_probe_fails(self):
        with patch("lotares.vad.get_duration", return_value=None), \
             patch("lotares.vad.detect_speech_segments") as detect_mock:
            result = find_chunk_boundaries_with_vad("dummy.wav", allow_online=False)
        self.assertIsNone(result)
        detect_mock.assert_not_called()

    def test_merge_speech_segments_follows_speech_merge_chunking(self):
        segments = [(0.0, 5.0), (6.0, 11.0), (12.0, 17.0), (18.0, 23.0)]
        merged = merge_speech_segments(segments, chunk_size=12.0)
        self.assertEqual(merged, [(0.0, 11.0), (12.0, 11.0)])

    def test_find_chunk_boundaries_with_vad_merges_short_tail(self):
        with patch("lotares.vad.get_duration", return_value=42.0), \
             patch(
                 "lotares.vad.detect_speech_segments",
                 return_value=[(0.0, 8.0), (9.0, 18.0), (31.0, 34.0)],
             ):
            boundaries = find_chunk_boundaries_with_vad(
                "dummy.wav",
                target_chunk_duration=40.0,
                min_chunk_duration=5.0,
            )
        self.assertEqual(boundaries, [(0.0, 34.0)])

    def test_compute_force_split_max_duration_uses_scaled_cap_formula(self):
        self.assertEqual(compute_force_split_max_duration(60.0), 75.0)
        self.assertEqual(compute_force_split_max_duration(10.0), 20.0)
        self.assertEqual(compute_force_split_max_duration(500.0), 300.0)

    def test_force_split_long_chunks_splits_evenly_under_cap(self):
        split = force_split_long_chunks([(0.0, 200.0)], max_duration=75.0)
        self.assertEqual(len(split), 3)
        self.assertTrue(all(dur <= 75.0 for _, dur in split))
        self.assertAlmostEqual(sum(dur for _, dur in split), 200.0, places=6)

    def test_find_chunk_boundaries_with_vad_force_splits_overlong_chunk(self):
        with patch("lotares.vad.get_duration", return_value=220.0), \
             patch(
                 "lotares.vad.detect_speech_segments",
                 return_value=[(0.0, 200.0)],
             ):
            boundaries = find_chunk_boundaries_with_vad(
                "dummy.wav",
                target_chunk_duration=60.0,
                min_chunk_duration=5.0,
            )

        self.assertIsNotNone(boundaries)
        self.assertEqual(len(boundaries), 3)
        self.assertTrue(all(dur <= 75.0 for _, dur in boundaries))
        self.assertAlmostEqual(sum(dur for _, dur in boundaries), 200.0, places=6)

    def test_find_chunk_boundaries_with_vad_supports_silence_search_mode(self):
        with patch("lotares.vad.get_duration", return_value=180.0), \
             patch(
                 "lotares.vad.detect_speech_segments",
                 return_value=[(0.0, 40.0), (80.0, 120.0), (140.0, 160.0)],
             ):
            boundaries = find_chunk_boundaries_with_vad(
                "dummy.wav",
                target_chunk_duration=60.0,
                min_chunk_duration=5.0,
                chunking_mode="silence_search",
                vad_search_window=10.0,
            )

        self.assertEqual(boundaries, [(0.0, 60.0), (60.0, 70.0), (130.0, 50.0)])

    def test_silence_search_mode_does_not_apply_force_split_cap(self):
        with patch("lotares.vad.get_duration", return_value=180.0), \
             patch(
                 "lotares.vad.detect_speech_segments",
                 return_value=[(0.0, 40.0), (80.0, 120.0), (140.0, 160.0)],
             ), \
             patch("lotares.vad._apply_force_split_cap") as force_cap_mock:
            boundaries = find_chunk_boundaries_with_vad(
                "dummy.wav",
                target_chunk_duration=60.0,
                min_chunk_duration=5.0,
                chunking_mode="silence_search",
                vad_search_window=10.0,
            )

        force_cap_mock.assert_not_called()
        self.assertEqual(boundaries, [(0.0, 60.0), (60.0, 70.0), (130.0, 50.0)])

    def test_silence_search_mode_uses_legacy_default_vad_parameters(self):
        with patch("lotares.vad.get_duration", return_value=120.0), \
             patch("lotares.vad.detect_speech_segments", return_value=[(0.0, 10.0)]) as detect_mock:
            find_chunk_boundaries_with_vad(
                "dummy.wav",
                target_chunk_duration=60.0,
                min_chunk_duration=5.0,
                chunking_mode="silence_search",
                vad_search_window=10.0,
            )

        _, kwargs = detect_mock.call_args
        self.assertEqual(kwargs["threshold"], 0.5)
        self.assertEqual(kwargs["speech_pad_ms"], 30)

    def test_find_chunk_boundaries_with_vad_rejects_unknown_mode(self):
        with self.assertRaises(ValueError):
            find_chunk_boundaries_with_vad("dummy.wav", chunking_mode="unknown")

    def test_gpu_vad_uses_float32_model_dtype(self):
        class FakeModel:
            def __init__(self):
                self.device = None
                self.is_eval = False
                self.float_called = False

            def to(self, device):
                self.device = device
                return self

            def eval(self):
                self.is_eval = True
                return self

            def float(self):
                self.float_called = True
                return self

        fake_model = FakeModel()
        fake_utils = (None, None, None, None, None)

        with patch("lotares.vad.torch.hub.load", return_value=(fake_model, fake_utils)):
            model, _, runtime_device, dtype = get_vad_model(device="gpu", allow_online=True)

        self.assertIs(model, fake_model)
        self.assertEqual(runtime_device, "cuda")
        self.assertEqual(fake_model.device, "cuda")
        self.assertTrue(fake_model.is_eval)
        self.assertTrue(fake_model.float_called)
        self.assertEqual(dtype, torch.float32)


if __name__ == "__main__":
    unittest.main()
