from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from google.genai import errors

from backend.core.exceptions import AIServiceUnavailableError
from backend.services import llm_client


class TestLlmClient(unittest.TestCase):
    def setUp(self) -> None:
        llm_client.reset_client()
        llm_client.reset_model_state()

    def tearDown(self) -> None:
        llm_client.reset_client()
        llm_client.reset_model_state()

    def test_extract_and_parse_json_from_markdown_fence(self) -> None:
        raw = "Here is the result:\n```json\n{\"score\": 85, \"next_difficulty\": \"advanced\"}\n```"
        parsed = llm_client.parse_json_response(raw)
        self.assertEqual(parsed["score"], 85)
        self.assertEqual(parsed["next_difficulty"], "advanced")

    def test_extract_json_array_with_preamble(self) -> None:
        raw = 'Sure! [{"question": "What is PCA?", "topic": "ML", "difficulty": "beginner"}]'
        parsed = llm_client.parse_json_response(raw)
        self.assertIsInstance(parsed, list)
        self.assertEqual(parsed[0]["question"], "What is PCA?")

    def test_missing_api_key_raises_ai_unavailable(self) -> None:
        with patch.object(llm_client.settings, "GEMINI_API_KEY", ""):
            with self.assertRaises(AIServiceUnavailableError):
                llm_client.get_client()

    @patch("backend.services.llm_client.time.sleep", return_value=None)
    def test_retries_and_falls_back_on_404(self, _mock_sleep: MagicMock) -> None:
        err_404 = errors.APIError(404, {"error": {"message": "Not found"}})
        err_404.code = 404

        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = [
            err_404,
            SimpleNamespace(text="fallback ok"),
        ]

        with (
            patch("backend.services.llm_client.get_client", return_value=mock_client),
            patch.object(llm_client.settings, "GEMINI_MODEL", "primary-model"),
            patch.object(llm_client.settings, "GEMINI_FALLBACK_MODEL", "fallback-model"),
        ):
            result = llm_client.call_gemini("hello")

        self.assertEqual(result, "fallback ok")
        self.assertEqual(mock_client.models.generate_content.call_count, 2)

    @patch("backend.services.llm_client.time.sleep", return_value=None)
    def test_non_retryable_error_fails_immediately(self, _mock_sleep: MagicMock) -> None:
        err_400 = errors.APIError(400, {"error": {"message": "Bad request"}})
        err_400.code = 400

        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = err_400

        with (
            patch("backend.services.llm_client.get_client", return_value=mock_client),
            patch.object(llm_client.settings, "GEMINI_MODEL", "primary-model"),
            patch.object(llm_client.settings, "GEMINI_FALLBACK_MODEL", "fallback-model"),
        ):
            with self.assertRaises(AIServiceUnavailableError):
                llm_client.call_gemini("hello")

        self.assertEqual(mock_client.models.generate_content.call_count, 1)

    def test_429_limit_shifts_immediately_and_cools_down_model(self) -> None:
        err_429 = errors.APIError(429, {"error": {"message": "Quota exceeded"}})
        err_429.code = 429

        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = [
            err_429,
            SimpleNamespace(text="second model ok"),
            SimpleNamespace(text="started directly on second model"),
        ]

        with (
            patch("backend.services.llm_client.get_client", return_value=mock_client),
            patch.object(llm_client.settings, "GEMINI_MODEL", "model-a"),
            patch.object(llm_client.settings, "GEMINI_FALLBACK_MODEL", "model-b"),
            patch.object(llm_client.settings, "GEMINI_FALLBACK_MODELS", ["model-c"]),
            patch.object(llm_client.settings, "LLM_MODEL_COOLDOWN_SECONDS", 60),
        ):
            first = llm_client.call_gemini("first prompt")
            second = llm_client.call_gemini("second prompt")

        self.assertEqual(first, "second model ok")
        self.assertEqual(second, "started directly on second model")
        called_models = [
            call.kwargs["model"] for call in mock_client.models.generate_content.call_args_list
        ]
        self.assertEqual(called_models, ["model-a", "model-b", "model-b"])


if __name__ == "__main__":
    unittest.main()
