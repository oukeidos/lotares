import unittest
from types import SimpleNamespace

from lotares.output_manager import (
    reset_llm_debug_files,
    write_align_raw,
    write_asr_raw,
    write_srt,
)


class OutputManagerGuardTests(unittest.TestCase):
    def test_write_asr_raw_rejects_directory_path(self):
        with self.assertRaises(ValueError):
            write_asr_raw("/tmp", [SimpleNamespace(text="x")])

    def test_write_align_raw_rejects_directory_path(self):
        with self.assertRaises(ValueError):
            write_align_raw("/tmp", [])

    def test_write_srt_rejects_directory_path(self):
        with self.assertRaises(ValueError):
            write_srt("/tmp", "1\n00:00:00,000 --> 00:00:01,000\nx\n")

    def test_reset_llm_debug_files_rejects_directory_path(self):
        with self.assertRaises(ValueError):
            reset_llm_debug_files("/tmp", None)


if __name__ == "__main__":
    unittest.main()
