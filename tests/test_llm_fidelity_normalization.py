import unittest

from lotares.llm import _assess_fidelity
from lotares.asr import SUPPORTED_LANGUAGES


class LlmFidelityNormalizationTests(unittest.TestCase):
    def test_supported_languages_punctuation_and_newlines_are_accepted(self):
        samples = {
            "zh": (
                "今天我很开心明天继续努力",
                "今天我很开心。\n明天继续努力。",
            ),
            "en": (
                "Thank you for joining today we will start now",
                "Thank you for joining today,\nwe will start now.",
            ),
            "yue": (
                "今日真係好多謝你哋我哋而家開始",
                "今日真係好多謝你哋，\n我哋而家開始。",
            ),
            "fr": (
                "Merci d etre venu aujourd hui nous commencons maintenant",
                "Merci d etre venu aujourd hui,\nnous commencons maintenant.",
            ),
            "de": (
                "Danke dass du heute gekommen bist wir beginnen jetzt",
                "Danke dass du heute gekommen bist,\nwir beginnen jetzt.",
            ),
            "it": (
                "Grazie per essere venuto oggi iniziamo adesso",
                "Grazie per essere venuto oggi,\niniziamo adesso.",
            ),
            "ja": (
                "今日は来てくれてありがとうございますそれでは始めます",
                "今日は来てくれてありがとうございます。\nそれでは始めます。",
            ),
            "ko": (
                "오늘 와줘서 고마워요 이제 시작하겠습니다",
                "오늘 와줘서 고마워요.\n이제 시작하겠습니다.",
            ),
            "pt": (
                "Obrigado por vir hoje vamos comecar agora",
                "Obrigado por vir hoje,\nvamos comecar agora.",
            ),
            "ru": (
                "Спасибо что пришли сегодня мы начинаем сейчас",
                "Спасибо что пришли сегодня,\nмы начинаем сейчас.",
            ),
            "es": (
                "Gracias por venir hoy empezamos ahora",
                "Gracias por venir hoy,\nempezamos ahora.",
            ),
        }
        self.assertEqual(set(samples.keys()), set(SUPPORTED_LANGUAGES.keys()))

        for code, (input_text, output_text) in samples.items():
            with self.subTest(language=code):
                status, reason, _ = _assess_fidelity(input_text, output_text)
                self.assertEqual(status, "pass")
                self.assertIsNone(reason)

    def test_newline_only_changes_are_accepted(self):
        input_text = (
            "这是一个虚构示例文本 used for testing newline normalization behavior only."
        )
        output_text = (
            "这是一个虚构示例文本\n"
            "used for testing newline normalization\n"
            "behavior only."
        )
        status, reason, _ = _assess_fidelity(input_text, output_text)
        self.assertEqual(status, "pass")
        self.assertIsNone(reason)

    def test_nfc_equivalent_forms_are_accepted(self):
        input_text = "cafe\u0301 was here"
        output_text = "café was here"
        status, reason, _ = _assess_fidelity(input_text, output_text)
        self.assertEqual(status, "pass")
        self.assertIsNone(reason)

    def test_real_text_change_is_rejected(self):
        input_text = "The king visited the city."
        output_text = "The queen visited the city."
        status, reason, _ = _assess_fidelity(input_text, output_text)
        self.assertEqual(status, "fail")
        self.assertIn("low_fidelity", reason)

    def test_single_small_edit_on_long_text_is_pass(self):
        input_text = "a" * 274
        output_text = ("a" * 273) + "b"
        status, reason, _ = _assess_fidelity(input_text, output_text)
        self.assertEqual(status, "pass")
        self.assertIsNone(reason)

    def test_medium_edit_on_long_text_is_warn(self):
        input_text = "a" * 300
        output_text = ("a" * 292) + ("b" * 8)
        status, reason, _ = _assess_fidelity(input_text, output_text)
        self.assertEqual(status, "warn")
        self.assertIn("low_fidelity_warn", reason)


if __name__ == "__main__":
    unittest.main()
