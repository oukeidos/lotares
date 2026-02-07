import unittest
from unittest.mock import patch

from lotares.asr import Qwen3ASR
from lotares.model_config import DEFAULT_ASR_MODEL_BUNDLE


class AsrSecurityDefaultsTests(unittest.TestCase):
    @patch("lotares.asr.Qwen3ASRModel.from_pretrained")
    def test_secure_loading_defaults_are_enforced(self, mock_from_pretrained):
        mock_from_pretrained.return_value = object()

        Qwen3ASR(
            model_id=DEFAULT_ASR_MODEL_BUNDLE.asr_model_id,
            model_revision=DEFAULT_ASR_MODEL_BUNDLE.asr_revision,
            forced_aligner_model_id=DEFAULT_ASR_MODEL_BUNDLE.forced_aligner_model_id,
            forced_aligner_revision=DEFAULT_ASR_MODEL_BUNDLE.forced_aligner_revision,
            allow_online=False,
        )

        _, kwargs = mock_from_pretrained.call_args
        self.assertFalse(kwargs["trust_remote_code"])
        self.assertTrue(kwargs["use_safetensors"])
        self.assertEqual(kwargs["revision"], DEFAULT_ASR_MODEL_BUNDLE.asr_revision)
        self.assertEqual(kwargs["forced_aligner"], DEFAULT_ASR_MODEL_BUNDLE.forced_aligner_model_id)
        self.assertEqual(
            kwargs["forced_aligner_kwargs"]["revision"],
            DEFAULT_ASR_MODEL_BUNDLE.forced_aligner_revision,
        )
        self.assertTrue(kwargs["forced_aligner_kwargs"]["use_safetensors"])

    def test_remote_code_allowlist_blocks_untrusted_owner(self):
        with self.assertRaises(ValueError):
            Qwen3ASR(
                model_id="unknown-owner/qwen-asr-copy",
                model_revision=DEFAULT_ASR_MODEL_BUNDLE.asr_revision,
                forced_aligner_model_id=DEFAULT_ASR_MODEL_BUNDLE.forced_aligner_model_id,
                forced_aligner_revision=DEFAULT_ASR_MODEL_BUNDLE.forced_aligner_revision,
                trust_remote_code=True,
                allow_online=False,
            )


if __name__ == "__main__":
    unittest.main()
