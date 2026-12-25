import unittest
from unittest.mock import MagicMock, patch

from backend.core.exceptions import AIServiceUnavailableError
from backend.services import llm_client


class FakeClientError(Exception):
    """Lightweight stand-in for botocore.exceptions.ClientError for offline tests."""

    def __init__(self, code: str, http_status: int = 400, message: str = "error") -> None:
        super().__init__(f"{code}: {message}")
        self.response = {
            "Error": {"Code": code, "Message": message},
            "ResponseMetadata": {"HTTPStatusCode": http_status},
        }


class NoCredentialsError(Exception):
    pass


class TestBedrockClient(unittest.TestCase):
    def setUp(self) -> None:
        llm_client.reset_client()
        llm_client.reset_model_state()

    def tearDown(self) -> None:
        llm_client.reset_client()
        llm_client.reset_model_state()

    def test_resolve_provider_modes(self) -> None:
        with (
            patch.object(llm_client.settings, "LLM_PROVIDER", "bedrock"),
            patch.object(llm_client.settings, "GEMINI_API_KEY", "some-key"),
        ):
            self.assertEqual(llm_client.resolve_provider(), "bedrock")

        with (
            patch.object(llm_client.settings, "LLM_PROVIDER", "auto"),
            patch.object(llm_client.settings, "GEMINI_API_KEY", ""),
        ):
            self.assertEqual(llm_client.resolve_provider(), "bedrock")

        with (
            patch.object(llm_client.settings, "LLM_PROVIDER", "auto"),
            patch.object(llm_client.settings, "GEMINI_API_KEY", "some-key"),
        ):
            self.assertEqual(llm_client.resolve_provider(), "gemini")

    def test_call_llm_routes_to_bedrock_and_extracts_text(self) -> None:
        mock_bedrock = MagicMock()
        mock_bedrock.converse.return_value = {
            "output": {
                "message": {
                    "role": "assistant",
                    "content": [{"text": "What is "}, {"text": "dimensionality reduction?"}],
                }
            }
        }

        with (
            patch.object(llm_client.settings, "LLM_PROVIDER", "bedrock"),
            patch.object(llm_client.settings, "BEDROCK_MODEL_ID", "us.amazon.nova-pro-v1:0"),
            patch("backend.services.llm_client.get_bedrock_client", return_value=mock_bedrock),
        ):
            result = llm_client.call_llm("Generate a question")

        self.assertEqual(result, "What is dimensionality reduction?")
        call_kwargs = mock_bedrock.converse.call_args.kwargs
        self.assertEqual(call_kwargs["modelId"], "us.amazon.nova-pro-v1:0")

    def test_throttling_shifts_immediately_and_cools_down_bedrock_model(self) -> None:
        mock_bedrock = MagicMock()
        mock_bedrock.converse.side_effect = [
            FakeClientError("ThrottlingException", http_status=429, message="Rate exceeded"),
            {"output": {"message": {"content": [{"text": "fallback bedrock ok"}]}}},
            {"output": {"message": {"content": [{"text": "direct on fallback"}]}}},
        ]

        with (
            patch("backend.services.llm_client.get_bedrock_client", return_value=mock_bedrock),
            patch.object(llm_client.settings, "BEDROCK_MODEL_ID", "bedrock-primary"),
            patch.object(
                llm_client.settings,
                "BEDROCK_FALLBACK_MODELS",
                ["bedrock-secondary", "bedrock-tertiary"],
            ),
            patch.object(llm_client.settings, "LLM_MODEL_COOLDOWN_SECONDS", 60),
        ):
            first = llm_client.call_bedrock("prompt 1")
            second = llm_client.call_bedrock("prompt 2")

        self.assertEqual(first, "fallback bedrock ok")
        self.assertEqual(second, "direct on fallback")
        called_models = [c.kwargs["modelId"] for c in mock_bedrock.converse.call_args_list]
        self.assertEqual(called_models, ["bedrock-primary", "bedrock-secondary", "bedrock-secondary"])

    def test_access_denied_disables_model_and_shifts(self) -> None:
        mock_bedrock = MagicMock()
        mock_bedrock.converse.side_effect = [
            FakeClientError("AccessDeniedException", http_status=403, message="Not enabled"),
            {"output": {"message": {"content": [{"text": "enabled model ok"}]}}},
            {"output": {"message": {"content": [{"text": "still skips disabled"}]}}},
        ]

        with (
            patch("backend.services.llm_client.get_bedrock_client", return_value=mock_bedrock),
            patch.object(llm_client.settings, "BEDROCK_MODEL_ID", "disabled-model"),
            patch.object(llm_client.settings, "BEDROCK_FALLBACK_MODELS", ["enabled-model"]),
        ):
            self.assertEqual(llm_client.call_bedrock("p1"), "enabled model ok")
            self.assertEqual(llm_client.call_bedrock("p2"), "still skips disabled")

        called_models = [c.kwargs["modelId"] for c in mock_bedrock.converse.call_args_list]
        self.assertEqual(called_models, ["disabled-model", "enabled-model", "enabled-model"])

    @patch("backend.services.llm_client.time.sleep", return_value=None)
    def test_transient_bedrock_error_retries_then_shifts(self, _mock_sleep: MagicMock) -> None:
        mock_bedrock = MagicMock()
        mock_bedrock.converse.side_effect = [
            FakeClientError("ServiceUnavailableException", http_status=503),
            FakeClientError("ServiceUnavailableException", http_status=503),
            {"output": {"message": {"content": [{"text": "recovered on fallback"}]}}},
        ]

        with (
            patch("backend.services.llm_client.get_bedrock_client", return_value=mock_bedrock),
            patch.object(llm_client.settings, "BEDROCK_MODEL_ID", "unstable-model"),
            patch.object(llm_client.settings, "BEDROCK_FALLBACK_MODELS", ["healthy-model"]),
            patch.object(llm_client.settings, "LLM_MAX_RETRIES", 2),
        ):
            result = llm_client.call_bedrock("prompt")

        self.assertEqual(result, "recovered on fallback")
        called_models = [c.kwargs["modelId"] for c in mock_bedrock.converse.call_args_list]
        self.assertEqual(called_models, ["unstable-model", "unstable-model", "healthy-model"])

    def test_missing_aws_credentials_raises_immediately(self) -> None:
        mock_bedrock = MagicMock()
        mock_bedrock.converse.side_effect = NoCredentialsError("Unable to locate credentials")

        with (
            patch("backend.services.llm_client.get_bedrock_client", return_value=mock_bedrock),
            patch.object(llm_client.settings, "BEDROCK_MODEL_ID", "bedrock-primary"),
            patch.object(llm_client.settings, "BEDROCK_FALLBACK_MODELS", ["bedrock-secondary"]),
        ):
            with self.assertRaises(AIServiceUnavailableError):
                llm_client.call_bedrock("prompt")

        self.assertEqual(mock_bedrock.converse.call_count, 1)

    def test_bedrock_primary_succeeds_without_fallback(self) -> None:
        mock_bedrock = MagicMock()
        mock_bedrock.converse.return_value = {
            "output": {"message": {"content": [{"text": "primary bedrock ok"}]}}
        }

        with (
            patch("backend.services.llm_client.get_bedrock_client", return_value=mock_bedrock),
            patch.object(llm_client.settings, "BEDROCK_MODEL_ID", "bedrock-primary"),
            patch.object(llm_client.settings, "BEDROCK_FALLBACK_MODELS", ["bedrock-secondary"]),
        ):
            result = llm_client.call_bedrock("prompt")

        self.assertEqual(result, "primary bedrock ok")
        self.assertEqual(mock_bedrock.converse.call_count, 1)
        self.assertEqual(mock_bedrock.converse.call_args.kwargs["modelId"], "bedrock-primary")

    def test_bedrock_cooldown_restores_primary_after_expiry_and_logs_transition(self) -> None:
        mock_bedrock = MagicMock()
        mock_bedrock.converse.side_effect = [
            FakeClientError("ThrottlingException", http_status=429, message="Rate exceeded"),
            {"output": {"message": {"content": [{"text": "fallback ok"}]}}},
            {"output": {"message": {"content": [{"text": "primary restored"}]}}},
        ]

        clock = {"now": 500.0}
        with (
            patch("backend.services.llm_client.time.monotonic", side_effect=lambda: clock["now"]),
            patch("backend.services.llm_client.get_bedrock_client", return_value=mock_bedrock),
            patch.object(llm_client.settings, "BEDROCK_MODEL_ID", "bedrock-primary"),
            patch.object(llm_client.settings, "BEDROCK_FALLBACK_MODELS", ["bedrock-secondary"]),
            patch.object(llm_client.settings, "LLM_MODEL_COOLDOWN_SECONDS", 60),
            self.assertLogs("backend.services.llm_client", level="INFO") as cm,
        ):
            self.assertEqual(llm_client.call_bedrock("p1"), "fallback ok")
            clock["now"] = 561.0
            self.assertEqual(llm_client.call_bedrock("p2"), "primary restored")

        called_models = [c.kwargs["modelId"] for c in mock_bedrock.converse.call_args_list]
        self.assertEqual(called_models, ["bedrock-primary", "bedrock-secondary", "bedrock-primary"])
        joined_logs = "\n".join(cm.output)
        self.assertIn("ThrottlingException", joined_logs)
        self.assertIn("Bedrock fallback succeeded using model 'bedrock-secondary'", joined_logs)

    @patch("backend.services.llm_client.time.sleep", return_value=None)
    def test_bedrock_all_models_fail_raises_ai_unavailable(self, _mock_sleep: MagicMock) -> None:
        mock_bedrock = MagicMock()
        mock_bedrock.converse.side_effect = [
            FakeClientError("ThrottlingException", http_status=429),
            FakeClientError("ServiceUnavailableException", http_status=503),
            FakeClientError("ServiceUnavailableException", http_status=503),
        ]

        with (
            patch("backend.services.llm_client.get_bedrock_client", return_value=mock_bedrock),
            patch.object(llm_client.settings, "BEDROCK_MODEL_ID", "bedrock-primary"),
            patch.object(llm_client.settings, "BEDROCK_FALLBACK_MODELS", ["bedrock-secondary"]),
            patch.object(llm_client.settings, "LLM_MAX_RETRIES", 2),
        ):
            with self.assertRaises(AIServiceUnavailableError):
                llm_client.call_bedrock("prompt")


if __name__ == "__main__":
    unittest.main()
