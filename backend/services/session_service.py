import logging

from sqlalchemy.orm import Session

from backend.core.config import settings
from backend.db import models
from backend.repositories import interview_repo
from backend.schemas.interview import EvaluationOut, QuestionOut
from backend.services import evaluation_service, question_service

logger = logging.getLogger(__name__)


def evaluate_saved_answer(db: Session, db_question: models.Question) -> models.Evaluation | None:
    """
    Evaluate an answer already saved in the database.
    Returns the Evaluation model, or None if the AI service is unavailable.
    """
    db_answer = db_question.answer
    if db_answer is None:
        return None
    if db_answer.evaluation is not None:
        return db_answer.evaluation

    try:
        result = evaluation_service.evaluate_answer(
            interview_id=db_question.interview_id,
            question_text=db_question.question_text,
            answer_text=db_answer.answer_text,
            current_difficulty=db_question.difficulty or "beginner",
        )
    except Exception:
        logger.warning(
            "AI evaluation failed for question_id=%s; answer remains saved for recovery",
            db_question.question_id,
            exc_info=True,
        )
        return None

    return interview_repo.create_evaluation(db, db_answer.answer_id, result)


def _count_consecutive_low_scores(
    questions: list[models.Question], topic: str | None
) -> int:
    """Count trailing consecutive answers on `topic` with score < 50."""
    target = (topic or "").strip().lower()
    count = 0
    for q in reversed(questions):
        if (q.topic or "").strip().lower() != target:
            break
        ev = q.answer.evaluation if q.answer else None
        if ev is None or ev.score is None or ev.score >= 50:
            break
        count += 1
    return count


def create_next_question(
    db: Session,
    db_interview: models.Interview,
    db_question: models.Question,
    db_eval: models.Evaluation | None = None,
) -> models.Question | None:
    """
    Ensure the question following `db_question` exists in the database.
    Uses `db_eval.next_difficulty` when available, otherwise keeps `db_question.difficulty`.
    Pivots to another JD/syllabus topic if the candidate repeatedly struggles on one topic,
    and avoids repeating questions from both this interview and other recent interviews.
    """
    next_order = db_question.question_order + 1
    if next_order > db_interview.total_questions:
        return None

    existing = interview_repo.get_questions_for_interview(db, db_interview.interview_id)
    for q in existing:
        if q.question_order == next_order:
            return q

    next_difficulty = (
        (db_eval.next_difficulty if db_eval is not None else None)
        or db_question.difficulty
        or "beginner"
    )
    current_topic = db_question.topic or "general"

    consecutive_low = _count_consecutive_low_scores(existing, current_topic)
    pivot_topic = consecutive_low >= 2

    candidate_guidance: str | None = None
    if db_eval is not None and db_eval.score is not None:
        if pivot_topic:
            candidate_guidance = (
                f"The candidate scored below 50% on {consecutive_low} consecutive questions in "
                f"'{current_topic}'. Do NOT ask deeper questions on '{current_topic}'. "
                f"Switch to a different relevant topic from the JD/syllabus at '{next_difficulty}' level."
            )
        elif db_eval.score < 50:
            missing = db_eval.missing_concepts or "core fundamentals"
            candidate_guidance = (
                f"The candidate struggled on the previous question (score {db_eval.score}/100, "
                f"missed: {missing}). Ask a simpler, foundational '{next_difficulty}' question — "
                "do NOT go deeper or ask tricky edge cases."
            )
        elif db_eval.score >= 80:
            candidate_guidance = (
                f"The candidate answered strongly (score {db_eval.score}/100). "
                f"Progress to a '{next_difficulty}' question exploring a fresh scenario or depth."
            )

    cross_interview_avoid = interview_repo.get_recent_questions_across_interviews(
        db,
        exclude_interview_id=db_interview.interview_id,
        role=db_interview.role,
        topic=None if pivot_topic else current_topic,
    )

    try:
        questions = question_service.generate_questions(
            db_interview.interview_id,
            current_topic,
            next_difficulty,
            num_questions=1,
            avoid_questions=[q.question_text for q in existing],
            cross_interview_avoid=cross_interview_avoid,
            candidate_guidance=candidate_guidance,
            pivot_topic=pivot_topic,
            role=db_interview.role,
        )
    except Exception:
        logger.warning(
            "Next question generation failed for interview_id=%s order=%s",
            db_interview.interview_id,
            next_order,
            exc_info=True,
        )
        return None

    if not questions or questions[0].get("parse_error"):
        return None

    nq = questions[0]
    return interview_repo.create_question(
        db,
        interview_id=db_interview.interview_id,
        question_text=nq["question"],
        topic=nq.get("topic", current_topic),
        difficulty=nq.get("difficulty", next_difficulty),
        question_order=next_order,
    )


def build_state(db: Session, db_interview: models.Interview) -> dict:
    """
    Describe the exact current state of an interview session.

    Status values:
      - not_started: no questions generated yet
      - awaiting_answer: a question is waiting for the candidate's answer
      - pending_evaluation: the latest answer is saved without an evaluation
      - needs_next_question: the latest answer is evaluated, next question missing
      - complete: all planned questions answered and evaluated
    """
    questions = interview_repo.get_questions_for_interview(db, db_interview.interview_id)

    history = []
    current_question = None
    for q in questions:
        answer = q.answer
        if answer is None:
            current_question = q
            break
        ev = answer.evaluation
        history.append(
            {
                "question_id": q.question_id,
                "question": q.question_text,
                "difficulty": q.difficulty,
                "answer": answer.answer_text,
                "evaluation": (
                    EvaluationOut.model_validate(ev).model_dump(mode="json") if ev else None
                ),
            }
        )

    if not questions:
        status = "not_started"
    elif current_question is not None:
        status = "awaiting_answer"
    else:
        last = questions[-1]
        has_pending_eval = any(
            q.answer is not None and q.answer.evaluation is None for q in questions
        )
        if has_pending_eval:
            status = "pending_evaluation"
        elif last.question_order >= db_interview.total_questions:
            status = "complete"
        else:
            status = "needs_next_question"

    return {
        "interview_id": db_interview.interview_id,
        "bot_name": settings.BOT_NAME,
        "status": status,
        "total_questions": db_interview.total_questions,
        "current_question": (
            QuestionOut.model_validate(current_question).model_dump(mode="json")
            if current_question
            else None
        ),
        "history": history,
    }
