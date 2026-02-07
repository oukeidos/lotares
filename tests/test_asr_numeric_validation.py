import unittest

from lotares.asr import Qwen3ASR


class AsrNumericValidationTests(unittest.TestCase):
    def test_constructor_rejects_non_positive_batch_size(self):
        with self.assertRaises(ValueError):
            Qwen3ASR(max_inference_batch_size=0, max_new_tokens=10)

    def test_constructor_rejects_non_positive_max_new_tokens(self):
        with self.assertRaises(ValueError):
            Qwen3ASR(max_inference_batch_size=1, max_new_tokens=0)


if __name__ == "__main__":
    unittest.main()
