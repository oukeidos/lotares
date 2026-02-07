import unittest

from lotares.mapping import map_segments_to_timestamps_with_stats
from lotares.pipeline import _should_failover_mapping


class MappingQualityTests(unittest.TestCase):
    def test_empty_word_pool_returns_consistent_result_shape(self):
        result = map_segments_to_timestamps_with_stats(["hello"], [])
        self.assertEqual(result["segments"], [])
        self.assertEqual(result["total_lines"], 0)
        self.assertEqual(result["matched_lines"], 0)
        self.assertEqual(result["failed_lines"], 0)
        self.assertEqual(result["consecutive_fail_max"], 0)

    def test_partial_unmatched_lines_are_preserved(self):
        word_pool = [
            {"word": "hello", "start": 0.0, "end": 1.0},
            {"word": "world", "start": 1.0, "end": 2.0},
        ]
        result = map_segments_to_timestamps_with_stats(["hello", "ZZZ", "world"], word_pool)
        texts = [seg["text"] for seg in result["segments"]]

        self.assertEqual(texts, ["hello", "ZZZ", "world"])
        self.assertEqual(result["failed_lines"], 1)
        self.assertEqual(result["consecutive_fail_max"], 1)

    def test_small_chunk_failover_rule(self):
        self.assertFalse(
            _should_failover_mapping(
                {
                    "total_lines": 2,
                    "failed_lines": 1,
                    "consecutive_fail_max": 1,
                }
            )
        )
        self.assertTrue(
            _should_failover_mapping(
                {
                    "total_lines": 2,
                    "failed_lines": 2,
                    "consecutive_fail_max": 2,
                }
            )
        )

    def test_large_chunk_failover_rule(self):
        self.assertTrue(
            _should_failover_mapping(
                {
                    "total_lines": 4,
                    "failed_lines": 1,
                    "consecutive_fail_max": 2,
                }
            )
        )
        self.assertTrue(
            _should_failover_mapping(
                {
                    "total_lines": 4,
                    "failed_lines": 2,
                    "consecutive_fail_max": 1,
                }
            )
        )
        self.assertFalse(
            _should_failover_mapping(
                {
                    "total_lines": 4,
                    "failed_lines": 1,
                    "consecutive_fail_max": 1,
                }
            )
        )


if __name__ == "__main__":
    unittest.main()
