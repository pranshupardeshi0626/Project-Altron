import json
import logging
import random
import re
import threading
import time
from typing import Any

from google import genai
from google.genai import errors as genai_errors

from backend.core.config import settings
from backend.core.exceptions import AIServiceUnavailableError

logger = logging.getLogger(__name__)

_gemini_client: genai.Client | None = None
_bedrock_client: Any = None
_client_lock = threading.Lock()
_state_lock = threading.Lock()
_model_cooldowns: dict[str, float] = {}
_disabled_models: set[str] = set()

TRANSIENT_RETRY_CODES = (500, 502, 503, 504)
LIMIT_CODES = (429,)
_LIMIT_KEYWORDS = ("quota", "rate limit", "resource_exhausted", "resource exhausted", "limit")
_BEDROCK_DISABLE_CODES = {
    "ResourceNotFoundException",
    "AccessDeniedException",
    "ValidationException",
}
_BEDROCK_LIMIT_CODES = {
    "ThrottlingException",
    "ServiceQuotaExceededException",
    "TooManyRequestsException",
    "LimitExceededException",
}
_BEDROCK_TRANSIENT_CODES = {
    "ModelTimeoutException",
    "ModelNotReadyException",
    "ServiceUnavailableException",
    "InternalServerException",
}
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


def get_client() -> genai.Client:
    """Return a lazily initialized thread-safe Gemini client."""
    global _gemini_client
    if _gemini_client is None:
        with _client_lock:
            if _gemini_client is None:
                if not settings.GEMINI_API_KEY:
                    raise AIServiceUnavailableError(
                        "GEMINI_API_KEY is not configured on the server."
                    )
                _gemini_client = genai.Client(api_key=settings.GEMINI_API_KEY)
    return _gemini_client


def get_bedrock_client() -> Any:
    """Return a lazily initialized thread-safe Amazon Bedrock Runtime client."""
    global _bedrock_client
    if _bedrock_client is None:
        with _client_lock:
            if _bedrock_client is None:
                try:
                    import boto3
                    from botocore.config import Config
                except ImportError as exc:
                    raise AIServiceUnavailableError(
                        "boto3 is not installed. Install dependencies with `pip install -r requirements.txt`."
                    ) from exc

                boto_config = Config(
                    connect_timeout=settings.BEDROCK_CONNECT_TIMEOUT,
                    read_timeout=settings.BEDROCK_READ_TIMEOUT,
                    retries={"max_attempts": 1, "mode": "standard"},
                )
                kwargs: dict[str, Any] = {
                    "region_name": settings.AWS_REGION,
                    "config": boto_config,
                }
                if settings.BEDROCK_ENDPOINT_URL:
                    kwargs["endpoint_url"] = settings.BEDROCK_ENDPOINT_URL
                _bedrock_client = boto3.client("bedrock-runtime", **kwargs)
    return _bedrock_client


def reset_client() -> None:
    """Reset cached LLM clients (useful for tests or credential rotation)."""
    global _gemini_client, _bedrock_client
    with _client_lock:
        _gemini_client = None
        _bedrock_client = None


def reset_model_state() -> None:
    """Clear model cooldowns and disabled-model tracking (useful for tests)."""
    with _state_lock:
        _model_cooldowns.clear()
        _disabled_models.clear()


def _is_limit_error(code: int | None, exc: Exception) -> bool:
    if code in LIMIT_CODES:
        return True
    msg = str(exc).lower()
    return any(keyword in msg for keyword in _LIMIT_KEYWORDS)


def _mark_model_disabled(model_name: str) -> None:
    with _state_lock:
        _disabled_models.add(model_name)
        _model_cooldowns.pop(model_name, None)


def _mark_model_cooldown(model_name: str, cooldown_seconds: int) -> None:
    with _state_lock:
        _model_cooldowns[model_name] = time.monotonic() + max(1, cooldown_seconds)


def _clear_model_cooldown(model_name: str) -> None:
    with _state_lock:
        _model_cooldowns.pop(model_name, None)


def _rank_candidates(configured: list[str]) -> list[str]:
    """Order configured models with healthy ones first and cooled-down ones last."""
    now = time.monotonic()
    with _state_lock:
        available: list[str] = []
        cooling: list[tuple[float, str]] = []
        for model_name in configured:
            if model_name in _disabled_models:
                continue
            expiry = _model_cooldowns.get(model_name, 0.0)
            if expiry <= now:
                _model_cooldowns.pop(model_name, None)
                available.append(model_name)
            else:
                cooling.append((expiry, model_name))

    cooling.sort(key=lambda item: item[0])
    return available + [name for _, name in cooling]


def get_candidate_models() -> list[str]:
    """Return configured Gemini models ordered by health/cooldown status."""
    return _rank_candidates(settings.get_gemini_models())


def get_bedrock_candidate_models() -> list[str]:
    """Return configured Amazon Bedrock model IDs ordered by health/cooldown status."""
    return _rank_candidates(settings.get_bedrock_models())


def call_gemini(prompt: str, *, temperature: float | None = None) -> str:
    """
    Call Google Gemini with automatic multi-model failover and cooldown rotation.
    """
    client = get_client()
    configured_models = settings.get_gemini_models()
    models_to_try = _rank_candidates(configured_models)
    if not models_to_try:
        raise AIServiceUnavailableError("No Gemini models are currently available.")

    primary_model = configured_models[0] if configured_models else models_to_try[0]
    failed_models: list[str] = []
    max_retries = max(1, settings.LLM_MAX_RETRIES)
    last_error: Exception | None = None

    for model_name in models_to_try:
        for attempt in range(max_retries):
            try:
                kwargs: dict[str, Any] = {"model": model_name, "contents": prompt}
                if temperature is not None:
                    kwargs["config"] = {"temperature": temperature}
                response = client.models.generate_content(**kwargs)
                _clear_model_cooldown(model_name)
                if failed_models:
                    logger.info(
                        "Gemini fallback succeeded using model '%s' after failures on: %s",
                        model_name,
                        ", ".join(failed_models),
                    )
                elif model_name != primary_model:
                    logger.info(
                        "Gemini routed directly to active fallback model '%s' (primary '%s' unavailable/in cooldown)",
                        model_name,
                        primary_model,
                    )
                return (response.text or "").strip()
            except genai_errors.APIError as exc:
                last_error = exc
                code = getattr(exc, "code", None)

                if code == 404:
                    logger.warning(
                        "Gemini model '%s' returned 404 (not found); disabling and shifting to next model",
                        model_name,
                    )
                    _mark_model_disabled(model_name)
                    failed_models.append(f"{model_name}(404)")
                    break

                if _is_limit_error(code, exc):
                    logger.warning(
                        "Gemini model '%s' hit rate/quota limit (%s); putting in %ds cooldown and shifting to next model",
                        model_name,
                        code,
                        settings.LLM_MODEL_COOLDOWN_SECONDS,
                    )
                    _mark_model_cooldown(model_name, settings.LLM_MODEL_COOLDOWN_SECONDS)
                    failed_models.append(f"{model_name}({code or 'limit'})")
                    break

                if code not in TRANSIENT_RETRY_CODES:
                    logger.error("Non-retryable Gemini API error (%s) on '%s': %s", code, model_name, exc)
                    raise AIServiceUnavailableError(
                        f"AI service rejected the request (status {code})."
                    ) from exc

                if attempt + 1 < max_retries:
                    wait_seconds = min(2 ** attempt, 4) + random.random()
                    logger.warning(
                        "Transient Gemini error (%s) on model '%s' (attempt %d/%d); retrying in %.2fs",
                        code,
                        model_name,
                        attempt + 1,
                        max_retries,
                        wait_seconds,
                    )
                    time.sleep(wait_seconds)
                else:
                    logger.warning(
                        "Transient Gemini error (%s) on model '%s' exhausted %d attempts; putting in 15s cooldown and shifting to next model",
                        code,
                        model_name,
                        max_retries,
                    )
                    _mark_model_cooldown(model_name, 15)
                    failed_models.append(f"{model_name}({code})")
            except Exception as exc:
                last_error = exc
                logger.exception(
                    "Unexpected error calling Gemini model '%s'; shifting to next model",
                    model_name,
                )
                _mark_model_cooldown(model_name, 15)
                failed_models.append(f"{model_name}({type(exc).__name__})")
                break

    raise AIServiceUnavailableError(
        "All configured Gemini models are currently unavailable. Please try again in a moment."
    ) from last_error


def _extract_bedrock_text(response: dict[str, Any]) -> str:
    output = response.get("output") or {}
    message = output.get("message") or {}
    blocks = message.get("content") or []
    parts = [
        block.get("text", "")
        for block in blocks
        if isinstance(block, dict) and isinstance(block.get("text"), str)
    ]
    return "".join(parts).strip()


def call_bedrock(prompt: str, *, temperature: float | None = None) -> str:
    """
    Call Amazon Bedrock Converse API with automatic multi-model failover and cooldown rotation.
    """
    client = get_bedrock_client()
    configured_models = settings.get_bedrock_models()
    models_to_try = _rank_candidates(configured_models)
    if not models_to_try:
        raise AIServiceUnavailableError("No Amazon Bedrock models are currently available.")

    primary_model = configured_models[0] if configured_models else models_to_try[0]
    failed_models: list[str] = []
    max_retries = max(1, settings.LLM_MAX_RETRIES)
    effective_temp = settings.BEDROCK_TEMPERATURE if temperature is None else temperature
    last_error: Exception | None = None

    for model_id in models_to_try:
        for attempt in range(max_retries):
            try:
                response = client.converse(
                    modelId=model_id,
                    messages=[{"role": "user", "content": [{"text": prompt}]}],
                    inferenceConfig={
                        "maxTokens": settings.BEDROCK_MAX_TOKENS,
                        "temperature": effective_temp,
                    },
                )
                _clear_model_cooldown(model_id)
                if failed_models:
                    logger.info(
                        "Bedrock fallback succeeded using model '%s' after failures on: %s",
                        model_id,
                        ", ".join(failed_models),
                    )
                elif model_id != primary_model:
                    logger.info(
                        "Bedrock routed directly to active fallback model '%s' (primary '%s' unavailable/in cooldown)",
                        model_id,
                        primary_model,
                    )
                return _extract_bedrock_text(response)
            except Exception as exc:
                last_error = exc
                exc_name = type(exc).__name__
                if exc_name in ("NoCredentialsError", "PartialCredentialsError"):
                    logger.error("Missing AWS credentials for Amazon Bedrock: %s", exc)
                    raise AIServiceUnavailableError(
                        "AWS credentials are not configured for Amazon Bedrock."
                    ) from exc

                err_response = getattr(exc, "response", None) or {}
                error_info = err_response.get("Error") or {}
                error_code = str(error_info.get("Code") or exc_name)
                http_status = (err_response.get("ResponseMetadata") or {}).get("HTTPStatusCode")

                if error_code in _BEDROCK_DISABLE_CODES or http_status == 404:
                    logger.warning(
                        "Bedrock model '%s' unavailable (%s); disabling and shifting to next model",
                        model_id,
                        error_code,
                    )
                    _mark_model_disabled(model_id)
                    failed_models.append(f"{model_id}({error_code})")
                    break

                if error_code in _BEDROCK_LIMIT_CODES or http_status == 429:
                    logger.warning(
                        "Bedrock model '%s' hit limit (%s); putting in %ds cooldown and shifting to next model",
                        model_id,
                        error_code,
                        settings.LLM_MODEL_COOLDOWN_SECONDS,
                    )
                    _mark_model_cooldown(model_id, settings.LLM_MODEL_COOLDOWN_SECONDS)
                    failed_models.append(f"{model_id}({error_code})")
                    break

                is_transient = (
                    error_code in _BEDROCK_TRANSIENT_CODES
                    or http_status in TRANSIENT_RETRY_CODES
                )
                if is_transient:
                    if attempt + 1 < max_retries:
                        wait_seconds = min(2 ** attempt, 4) + random.random()
                        logger.warning(
                            "Transient Bedrock error (%s) on model '%s' (attempt %d/%d); retrying in %.2fs",
                            error_code,
                            model_id,
                            attempt + 1,
                            max_retries,
                            wait_seconds,
                        )
                        time.sleep(wait_seconds)
                    else:
                        logger.warning(
                            "Transient Bedrock error (%s) on model '%s' exhausted %d attempts; putting in 15s cooldown and shifting to next model",
                            error_code,
                            model_id,
                            max_retries,
                        )
                        _mark_model_cooldown(model_id, 15)
                        failed_models.append(f"{model_id}({error_code})")
                    continue

                if err_response:
                    logger.error("Non-retryable Bedrock error (%s) on '%s': %s", error_code, model_id, exc)
                    raise AIServiceUnavailableError(
                        f"Amazon Bedrock rejected the request ({error_code})."
                    ) from exc

                logger.exception(
                    "Unexpected error calling Bedrock model '%s'; shifting to next model",
                    model_id,
                )
                _mark_model_cooldown(model_id, 15)
                failed_models.append(f"{model_id}({exc_name})")
                break

    raise AIServiceUnavailableError(
        "All configured Amazon Bedrock models are currently unavailable. Please try again in a moment."
    ) from last_error


def resolve_provider() -> str:
    """Resolve the active LLM provider ('bedrock' or 'gemini')."""
    if settings.LLM_PROVIDER == "bedrock":
        return "bedrock"
    if settings.LLM_PROVIDER == "gemini":
        return "gemini"
    return "gemini" if settings.GEMINI_API_KEY else "bedrock"


def call_llm(prompt: str, *, temperature: float | None = None) -> str:
    """Route an LLM prompt to the active provider (Amazon Bedrock or Google Gemini)."""
    provider = resolve_provider()
    if provider == "bedrock":
        return call_bedrock(prompt, temperature=temperature)
    return call_gemini(prompt, temperature=temperature)


def extract_json_text(raw_text: str) -> str:
    """Strip markdown code fences or surrounding prose to isolate JSON content."""
    text = raw_text.strip()
    fence_match = _CODE_FENCE_RE.search(text)
    if fence_match:
        return fence_match.group(1).strip()

    candidates: list[tuple[int, str, str]] = []
    for opener, closer in (("{", "}"), ("[", "]")):
        idx = text.find(opener)
        if idx != -1:
            candidates.append((idx, opener, closer))

    for start, _opener, closer in sorted(candidates, key=lambda item: item[0]):
        end = text.rfind(closer)
        if end > start:
            return text[start : end + 1].strip()

    return text


def parse_json_response(raw_text: str) -> Any:
    """Parse JSON from an LLM response, stripping markdown wrappers if present."""
    cleaned = extract_json_text(raw_text)
    return json.loads(cleaned)
