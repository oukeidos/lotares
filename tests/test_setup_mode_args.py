import unittest

from lotares.cli_args import parse_setup_config


class SetupModeArgTests(unittest.TestCase):
    def test_setup_defaults_to_asr_17b_and_llm_12b(self):
        cfg = parse_setup_config(["--setup"])
        self.assertEqual(cfg.asr_models, ("1.7B",))
        self.assertEqual(cfg.llm_models, ("12B",))

    def test_setup_all_models_expands_both_families(self):
        cfg = parse_setup_config(["--setup", "--all-models"])
        self.assertEqual(cfg.asr_models, ("0.6B", "1.7B"))
        self.assertEqual(cfg.llm_models, ("4B", "12B"))

    def test_setup_can_select_specific_models(self):
        cfg = parse_setup_config(
            ["--setup", "--setup-asr", "0.6B,1.7B", "--setup-llm", "4B"]
        )
        self.assertEqual(cfg.asr_models, ("0.6B", "1.7B"))
        self.assertEqual(cfg.llm_models, ("4B",))

    def test_setup_llm_none_is_supported(self):
        cfg = parse_setup_config(["--setup", "--setup-llm", "none"])
        self.assertEqual(cfg.llm_models, ())

    def test_setup_rejects_input_paths(self):
        with self.assertRaises(ValueError):
            parse_setup_config(["--setup", "input.mp4"])


if __name__ == "__main__":
    unittest.main()
