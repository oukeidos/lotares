import unittest
from unittest.mock import patch

from lotares.cli_args import SetupConfig
from lotares.setup_models import run_setup


class SetupPrefetchRuntimeModelsTests(unittest.TestCase):
    def test_setup_prefetches_vad_and_demucs_always(self):
        cfg = SetupConfig(
            asr_models=("1.7B",),
            llm_models=(),
            ollama_url="http://localhost:11434",
        )
        with patch("lotares.setup_models._prefetch_hf_repo") as prefetch_hf, \
             patch("lotares.setup_models._prefetch_vad_cache") as prefetch_vad, \
             patch("lotares.setup_models._prefetch_demucs_weights") as prefetch_demucs, \
             patch("lotares.setup_models._ensure_ollama_cli_ready") as ollama_ready, \
             patch("lotares.setup_models._ensure_ollama_model") as ollama_model:
            run_setup(cfg)

        self.assertTrue(prefetch_hf.called)
        prefetch_vad.assert_called_once()
        prefetch_demucs.assert_called_once()
        ollama_ready.assert_not_called()
        ollama_model.assert_not_called()

    def test_setup_with_llm_models_still_prefetches_runtime_models(self):
        cfg = SetupConfig(
            asr_models=("1.7B",),
            llm_models=("12B",),
            ollama_url="http://localhost:11434",
        )
        with patch("lotares.setup_models._prefetch_hf_repo"), \
             patch("lotares.setup_models._prefetch_vad_cache") as prefetch_vad, \
             patch("lotares.setup_models._prefetch_demucs_weights") as prefetch_demucs, \
             patch("lotares.setup_models._ensure_ollama_cli_ready") as ollama_ready, \
             patch("lotares.setup_models._ensure_ollama_model") as ollama_model:
            run_setup(cfg)

        prefetch_vad.assert_called_once()
        prefetch_demucs.assert_called_once()
        ollama_ready.assert_called_once()
        ollama_model.assert_called_once()


if __name__ == "__main__":
    unittest.main()
