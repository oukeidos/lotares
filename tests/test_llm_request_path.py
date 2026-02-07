import unittest
from unittest.mock import patch

from lotares.llm import call_ollama_segmentation


class _FakeResponse:
    status_code = 200
    text = ""

    def json(self):
        return {"response": "hello\nworld"}

    def raise_for_status(self):
        return None


class LlmRequestPathTests(unittest.TestCase):
    def test_segmentation_uses_generate_post_without_health_get(self):
        with patch("lotares.llm.requests.get") as get_mock, \
             patch("lotares.llm.requests.post", return_value=_FakeResponse()) as post_mock:
            lines = call_ollama_segmentation(
                "hello world",
                model="gemma3:12b-it-qat",
                ollama_url="http://localhost:11434",
            )

        self.assertEqual(lines, ["hello", "world"])
        get_mock.assert_not_called()
        post_mock.assert_called_once()
        request_json = post_mock.call_args.kwargs["json"]
        self.assertEqual(request_json["options"]["num_gpu"], 0)

    def test_segmentation_gpu_mode_does_not_force_num_gpu(self):
        with patch("lotares.llm.requests.post", return_value=_FakeResponse()) as post_mock:
            lines = call_ollama_segmentation(
                "hello world",
                model="gemma3:12b-it-qat",
                ollama_url="http://localhost:11434",
                llm_device="gpu",
            )

        self.assertEqual(lines, ["hello", "world"])
        post_mock.assert_called_once()
        request_json = post_mock.call_args.kwargs["json"]
        self.assertNotIn("num_gpu", request_json["options"])

    def test_segmentation_warn_level_fidelity_is_accepted(self):
        class _WarnResponse:
            status_code = 200
            text = ""

            def json(self):
                # One character change in a short sentence triggers warn, not fail.
                return {"response": "hello wurld this is a test line"}

            def raise_for_status(self):
                return None

        with patch("lotares.llm.requests.post", return_value=_WarnResponse()) as post_mock:
            lines = call_ollama_segmentation(
                "hello world this is a test line",
                model="gemma3:12b-it-qat",
                ollama_url="http://localhost:11434",
            )

        self.assertEqual(lines, ["hello wurld this is a test line"])
        post_mock.assert_called_once()


if __name__ == "__main__":
    unittest.main()
