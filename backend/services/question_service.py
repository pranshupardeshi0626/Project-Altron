from difflib import SequenceMatcher
import json
import logging
import re

from backend.core.config import settings
from backend.services import llm_client, vector_store

logger = logging.getLogger(__name__)

_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]+")
_STOPWORDS = {
    "a",
    "an",
    "the",
    "is",
    "are",
    "was",
    "were",
    "be",
    "to",
    "of",
    "in",
    "on",
    "for",
    "with",
    "and",
    "or",
    "how",
    "what",
    "why",
    "when",
    "where",
    "which",
    "can",
    "you",
    "explain",
    "describe",
    "define",
    "difference",
    "between",
    "does",
    "do",
}
_SIMILARITY_THRESHOLD = 0.72


def _normalize_text(text: str) -> str:
    return " ".join(_NON_ALNUM_RE.sub(" ", text.lower()).split())


def _content_tokens(text: str) -> set[str]:
    return {tok for tok in _normalize_text(text).split() if tok not in _STOPWORDS}


def question_similarity(first: str, second: str) -> float:
    """Compute max of sequence ratio and content-token Jaccard similarity."""
    norm_a = _normalize_text(first)
    norm_b = _normalize_text(second)
    if not norm_a or not norm_b:
        return 0.0
    if norm_a == norm_b:
        return 1.0

    seq_ratio = SequenceMatcher(None, norm_a, norm_b).ratio()
    tokens_a = _content_tokens(first)
    tokens_b = _content_tokens(second)
    if not tokens_a or not tokens_b:
        return seq_ratio
    jaccard = len(tokens_a & tokens_b) / len(tokens_a | tokens_b)
    return max(seq_ratio, jaccard)


def _max_similarity(candidate: str, avoid_list: list[str]) -> float:
    if not avoid_list:
        return 0.0
    return max(question_similarity(candidate, existing) for existing in avoid_list)


def _pick_novel_questions(
    candidates: list[dict],
    avoid_list: list[str],
    num_questions: int,
) -> tuple[list[dict], list[dict]]:
    """
    Split candidate questions into `(novel, duplicates)` relative to `avoid_list`
    and relative to already-selected questions in the same batch.
    """
    novel: list[dict] = []
    duplicates: list[dict] = []
    seen_texts = list(avoid_list)

    for item in candidates:
        q_text = item["question"]
        sim = _max_similarity(q_text, seen_texts)
        if sim >= _SIMILARITY_THRESHOLD:
            duplicates.append({**item, "_similarity": sim})
        else:
            novel.append(item)
            seen_texts.append(q_text)
            if len(novel) >= num_questions:
                break

    return novel, duplicates


def generate_questions(
    interview_id: int,
    topic: str,
    difficulty: str,
    num_questions: int = 3,
    avoid_questions: list[str] | None = None,
    cross_interview_avoid: list[str] | None = None,
    candidate_guidance: str | None = None,
    pivot_topic: bool = False,
    role: str | None = None,
) -> list[dict]:
    """
    Generate role-specific interview questions grounded in the interview's RAG context,
    actively avoiding repetitions both within this interview and across other interviews.
    """
    rag_query = (
        f"{role or ''} core skills concepts topics" if pivot_topic else topic
    ).strip()
    context_chunks = vector_store.query_knowledge_base(
        interview_id,
        rag_query,
        n_results=5,
        diverse=True,
    )
    context_text = (
        "\n---\n".join(context_chunks) if context_chunks else "No specific context found."
    )

    same_avoid = [q.strip() for q in (avoid_questions or []) if q and q.strip()]
    other_avoid = [
        q.strip()
        for q in (cross_interview_avoid or [])
        if q and q.strip() and q.strip() not in same_avoid
    ]
    combined_avoid = same_avoid + other_avoid

    # Request extra candidates when asking for 1 question so duplicates can be filtered locally.
    request_count = max(num_questions, 3) if num_questions == 1 else min(num_questions + 2, 10)

    def _build_prompt(extra_avoid: list[str]) -> str:
        avoid_sections = []
        full_avoid = combined_avoid + extra_avoid
        if full_avoid:
            avoid_sections.append(
                "Do NOT repeat or closely paraphrase ANY of these previously asked questions "
                "(from this or other candidates):\n"
                + "\n".join(f"- {question}" for question in full_avoid[:30])
            )

        guidance_section = f"\nCandidate context:\n{candidate_guidance}\n" if candidate_guidance else ""
        if pivot_topic:
            topic_instruction = (
                f'The candidate has struggled on "{topic}". Pick a DIFFERENT relevant topic or '
                f'skill from the Job Description / Syllabus context above (do NOT stay on "{topic}") '
                f'at "{difficulty}" difficulty level.'
            )
            topic_field = "<new_topic_from_context>"
        else:
            topic_instruction = (
                f'Generate {request_count} fresh, varied interview questions on the topic "{topic}" '
                f'at "{difficulty}" difficulty level.'
            )
            topic_field = topic

        avoid_block = ("\n\n" + "\n\n".join(avoid_sections)) if avoid_sections else ""
        return f"""You are {settings.BOT_NAME}, an expert technical interviewer.

Based on the following job description / syllabus context, {topic_instruction}

Context from the job description/syllabus:
{context_text}{avoid_block}{guidance_section}

Rules:
- Questions must be relevant to the context above and clearly distinct from every avoided question.
- Vary the angle/scenario so different candidates do not receive identical boilerplate questions.
- Difficulty must strictly match "{difficulty}":
  * beginner = simple definitions, core intuition, or high-level purpose (never deep derivations or tricky edge cases)
  * intermediate = applied scenarios, practical trade-offs, and debugging
  * advanced = deep internals, edge cases, optimization, and system trade-offs
- Return ONLY valid JSON, no markdown, no explanation, in this exact format:

[
  {{"question": "...", "topic": "{topic_field}", "difficulty": "{difficulty}"}}
]
"""

    def _request_batch(extra_avoid: list[str], temp: float) -> tuple[list[dict], str | None]:
        raw_text = llm_client.call_llm(_build_prompt(extra_avoid), temperature=temp)
        try:
            parsed = llm_client.parse_json_response(raw_text)
        except json.JSONDecodeError:
            logger.warning(
                "Failed to parse generated questions JSON for interview_id=%s",
                interview_id,
            )
            return [], raw_text

        if isinstance(parsed, dict):
            if isinstance(parsed.get("questions"), list):
                parsed = parsed["questions"]
            elif "question" in parsed:
                parsed = [parsed]

        if not isinstance(parsed, list) or not parsed:
            return [], raw_text

        items: list[dict] = []
        for item in parsed:
            if isinstance(item, dict) and str(item.get("question", "")).strip():
                items.append(
                    {
                        "question": str(item["question"]).strip(),
                        "topic": str(item.get("topic") or topic).strip(),
                        "difficulty": str(item.get("difficulty") or difficulty).strip().lower(),
                    }
                )
        if not items:
            return [], raw_text
        return items, None

    candidates, raw_fallback = _request_batch([], temp=0.7)
    if raw_fallback is not None:
        return [
            {
                "question": raw_fallback,
                "topic": topic,
                "difficulty": difficulty,
                "parse_error": True,
            }
        ]

    if not combined_avoid:
        return candidates[:num_questions]

    novel, duplicates = _pick_novel_questions(candidates, combined_avoid, num_questions)
    if len(novel) >= num_questions:
        return novel[:num_questions]

    # Retry once with higher temperature and explicit rejection of collided questions.
    extra_rejects = [d["question"] for d in duplicates]
    retry_candidates, _ = _request_batch(extra_rejects, temp=0.85)
    if retry_candidates:
        remaining = num_questions - len(novel)
        seen_so_far = combined_avoid + [n["question"] for n in novel]
        more_novel, more_dups = _pick_novel_questions(retry_candidates, seen_so_far, remaining)
        novel.extend(more_novel)
        duplicates.extend(more_dups)

    if len(novel) >= num_questions:
        return novel[:num_questions]

    # Last-resort fill: prefer questions not already in THIS interview, sorted by lowest similarity.
    remaining_pool = [
        d for d in duplicates if _max_similarity(d["question"], same_avoid) < 0.9
    ] or duplicates
    remaining_pool.sort(key=lambda d: d.get("_similarity", 1.0))
    for item in remaining_pool:
        cleaned = {k: v for k, v in item.items() if k != "_similarity"}
        if cleaned["question"] not in {n["question"] for n in novel}:
            novel.append(cleaned)
        if len(novel) >= num_questions:
            break

    return novel[:num_questions]
