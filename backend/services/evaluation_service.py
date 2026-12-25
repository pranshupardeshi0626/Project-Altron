import json
import logging
import re

from backend.core.config import settings
from backend.services import llm_client, vector_store

logger = logging.getLogger(__name__)

_DIFFICULTY_ORDER = ("beginner", "intermediate", "advanced")
_VALID_LEVELS = set(_DIFFICULTY_ORDER)
_VALID_CONFIDENCE = {"low", "medium", "high"}
_LEADING_NUMBER_RE = re.compile(r"^\s*(-?\d+(?:\.\d+)?)")


def compute_next_difficulty(score: float, current_difficulty: str) -> str:
    """Determine the adaptive next difficulty based on evaluation score."""
    cur = current_difficulty.lower() if current_difficulty else "beginner"
    if cur not in _VALID_LEVELS:
        cur = "beginner"

    idx = _DIFFICULTY_ORDER.index(cur)
    if score >= 80:
        return _DIFFICULTY_ORDER[min(idx + 1, len(_DIFFICULTY_ORDER) - 1)]
    if score < 50:
        return _DIFFICULTY_ORDER[max(idx - 1, 0)]
    return cur


def _clamp_score(raw_score: object) -> float:
    if isinstance(raw_score, (int, float)) and not isinstance(raw_score, bool):
        numeric = float(raw_score)
    elif isinstance(raw_score, str):
        match = _LEADING_NUMBER_RE.match(raw_score)
        if not match:
            return 50.0
        numeric = float(match.group(1))
    else:
        return 50.0
    return max(0.0, min(100.0, numeric))


def _normalize_missing_concepts(raw_missing: object) -> str:
    if isinstance(raw_missing, list):
        cleaned = [str(item).strip() for item in raw_missing if str(item).strip()]
        return ", ".join(cleaned) if cleaned else "none"
    text = str(raw_missing or "").strip()
    return text or "none"


def evaluate_answer(
    interview_id: int,
    question_text: str,
    answer_text: str,
    current_difficulty: str,
) -> dict:
    """Evaluate a candidate's answer against RAG reference context using Gemini."""
    context_chunks = vector_store.query_knowledge_base(interview_id, question_text, n_results=3)
    context_text = (
        "\n---\n".join(context_chunks) if context_chunks else "No specific context found."
    )

    prompt = f"""You are {settings.BOT_NAME}, an expert technical interviewer evaluating a candidate's answer.

Question asked (difficulty: {current_difficulty}):
{question_text}

Candidate's answer:
{answer_text}

Reference context (from the job description/syllabus, for checking correctness):
{context_text}

Evaluate the answer and return ONLY valid JSON, no markdown, no explanation, in this exact format:

{{
  "score": <number 0-100>,
  "knowledge_level": "<beginner|intermediate|advanced>",
  "confidence": "<low|medium|high>",
  "missing_concepts": "<comma-separated key concepts the answer missed, or 'none'>",
  "feedback": "<one or two sentence explanation of the judgment>",
  "next_difficulty": "<beginner|intermediate|advanced>"
}}

Rules for next_difficulty:
- If score >= 80: increase difficulty one level (or keep 'advanced' if already there)
- If score is 50-79: keep the same difficulty
- If score < 50: decrease difficulty one level (or keep 'beginner' if already there)
"""

    raw_text = llm_client.call_llm(prompt, temperature=0.2)

    try:
        parsed = llm_client.parse_json_response(raw_text)
    except json.JSONDecodeError:
        logger.warning("Failed to parse evaluation JSON for interview_id=%s", interview_id)
        return {
            "score": 50.0,
            "knowledge_level": "intermediate",
            "confidence": "medium",
            "missing_concepts": "unable to parse AI response",
            "feedback": raw_text,
            "next_difficulty": current_difficulty,
        }

    if not isinstance(parsed, dict):
        return {
            "score": 50.0,
            "knowledge_level": "intermediate",
            "confidence": "medium",
            "missing_concepts": "unable to parse AI response",
            "feedback": raw_text,
            "next_difficulty": current_difficulty,
        }

    score = _clamp_score(parsed.get("score"))
    knowledge_level = str(parsed.get("knowledge_level") or "intermediate").strip().lower()
    if knowledge_level not in _VALID_LEVELS:
        knowledge_level = "intermediate"

    confidence = str(parsed.get("confidence") or "medium").strip().lower()
    if confidence not in _VALID_CONFIDENCE:
        confidence = "medium"

    # Always derive next_difficulty deterministically from the score rules so fallback models
    # stay 100% consistent with adaptive difficulty transitions.
    next_difficulty = compute_next_difficulty(score, current_difficulty)

    return {
        "score": score,
        "knowledge_level": knowledge_level,
        "confidence": confidence,
        "missing_concepts": _normalize_missing_concepts(parsed.get("missing_concepts")),
        "feedback": str(parsed.get("feedback") or ""),
        "next_difficulty": next_difficulty,
    }
