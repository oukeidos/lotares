import unittest

from lotares.aligner import generate_srt
from lotares.normalizers import segments_from_llm_mapped_dicts
from lotares.segments import Segment


class SegmentAndAlignerTests(unittest.TestCase):
    def test_segment_rejects_reverse_time(self):
        with self.assertRaises(ValueError):
            Segment(start=3.0, end=2.0, text="bad")

    def test_generate_srt_from_segments(self):
        srt = generate_srt(
            [
                Segment(start=0.0, end=1.0, text="A"),
                Segment(start=1.0, end=2.0, text="B"),
            ]
        )
        self.assertIn("A", srt)
        self.assertIn("B", srt)
        self.assertIn("00:00:01,000 --> 00:00:02,000", srt)

    def test_llm_mapped_dicts_are_sorted_segments(self):
        segments = segments_from_llm_mapped_dicts(
            [
                {"start": 2.0, "end": 3.0, "text": "later"},
                {"start": 0.0, "end": 1.0, "text": "first"},
            ]
        )
        self.assertEqual([s.text for s in segments], ["first", "later"])
        self.assertTrue(all(isinstance(s, Segment) for s in segments))


if __name__ == "__main__":
    unittest.main()
