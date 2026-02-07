import re
import unittest

from lotares.model_config import ASR_MODEL_BUNDLES


SHA40 = re.compile(r"^[0-9a-f]{40}$")


class ModelConfigPinTests(unittest.TestCase):
    def test_all_revisions_are_pinned_to_full_commit_sha(self):
        for size, bundle in ASR_MODEL_BUNDLES.items():
            with self.subTest(size=size, target="asr"):
                self.assertRegex(bundle.asr_revision, SHA40)
            with self.subTest(size=size, target="forced_aligner"):
                self.assertRegex(bundle.forced_aligner_revision, SHA40)


if __name__ == "__main__":
    unittest.main()
