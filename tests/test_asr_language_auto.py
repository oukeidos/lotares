import unittest

from lotares.asr import Qwen3ASR, normalize_language


class _FakeModel:
    def __init__(self):
        self.calls = []

    def transcribe(self, audio_path, language=None, return_time_stamps=True):
        self.calls.append(
            {
                "audio_path": audio_path,
                "language": language,
                "return_time_stamps": return_time_stamps,
            }
        )
        if return_time_stamps:
            raise RuntimeError("forced aligner unsupported language")
        return ["fallback-ok"]


class _FailingModel:
    def transcribe(self, audio_path, language=None, return_time_stamps=True):
        raise RuntimeError("always fail")


class AsrLanguageAutoTests(unittest.TestCase):
    def test_normalize_language_auto_returns_none(self):
        self.assertIsNone(normalize_language("auto"))
        self.assertIsNone(normalize_language("AUTO"))

    def test_normalize_language_none_returns_none(self):
        self.assertIsNone(normalize_language(None))

    def test_normalize_language_explicit_value_is_preserved(self):
        self.assertEqual(normalize_language("ja"), "Japanese")
        self.assertEqual(normalize_language("Japanese"), "Japanese")

    def test_transcribe_auto_retries_without_timestamps_when_alignment_fails(self):
        asr = object.__new__(Qwen3ASR)
        fake_model = _FakeModel()
        asr.model = fake_model

        results = asr.transcribe("dummy.wav", language="auto")

        self.assertEqual(results, ["fallback-ok"])
        self.assertEqual(len(fake_model.calls), 2)
        self.assertEqual(fake_model.calls[0]["language"], None)
        self.assertTrue(fake_model.calls[0]["return_time_stamps"])
        self.assertEqual(fake_model.calls[1]["language"], None)
        self.assertFalse(fake_model.calls[1]["return_time_stamps"])

    def test_transcribe_explicit_language_does_not_fallback(self):
        asr = object.__new__(Qwen3ASR)
        asr.model = _FakeModel()

        with self.assertRaises(RuntimeError):
            asr.transcribe("dummy.wav", language="Japanese")

    def test_transcribe_auto_raises_runtime_error_when_both_paths_fail(self):
        asr = object.__new__(Qwen3ASR)
        asr.model = _FailingModel()

        with self.assertRaises(RuntimeError) as ctx:
            asr.transcribe("dummy.wav", language="auto")
        self.assertIn("with and without forced alignment", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
