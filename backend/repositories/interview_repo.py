from sqlalchemy import or_, select
from sqlalchemy.orm import Session, joinedload

from backend.db import models
from backend.schemas.interview import InterviewCreate


def create_interview(db: Session, interview: InterviewCreate) -> models.Interview:
    db_interview = models.Interview(**interview.model_dump())
    db.add(db_interview)
    db.commit()
    db.refresh(db_interview)
    return db_interview


def get_interview(db: Session, interview_id: int) -> models.Interview | None:
    return db.get(models.Interview, interview_id)


def get_interviews(db: Session, skip: int = 0, limit: int = 100) -> list[models.Interview]:
    stmt = (
        select(models.Interview)
        .order_by(models.Interview.interview_id.desc())
        .offset(skip)
        .limit(limit)
    )
    return list(db.scalars(stmt).all())


def set_interview_files(
    db: Session,
    interview_id: int,
    jd_path: str | None,
    syllabus_path: str | None,
) -> models.Interview | None:
    db_interview = get_interview(db, interview_id)
    if not db_interview:
        return None
    if jd_path is not None:
        db_interview.jd_file_path = jd_path
    if syllabus_path is not None:
        db_interview.syllabus_file_path = syllabus_path
    db.commit()
    db.refresh(db_interview)
    return db_interview


def create_question(
    db: Session,
    interview_id: int,
    question_text: str,
    topic: str | None,
    difficulty: str,
    question_order: int,
) -> models.Question:
    db_question = models.Question(
        interview_id=interview_id,
        question_text=question_text,
        topic=topic,
        difficulty=difficulty,
        question_order=question_order,
    )
    db.add(db_question)
    db.commit()
    db.refresh(db_question)
    return db_question


def get_question(db: Session, question_id: int) -> models.Question | None:
    stmt = (
        select(models.Question)
        .options(joinedload(models.Question.answer).joinedload(models.Answer.evaluation))
        .where(models.Question.question_id == question_id)
    )
    return db.scalars(stmt).first()


def get_questions_for_interview(db: Session, interview_id: int) -> list[models.Question]:
    stmt = (
        select(models.Question)
        .options(joinedload(models.Question.answer).joinedload(models.Answer.evaluation))
        .where(models.Question.interview_id == interview_id)
        .order_by(models.Question.question_order)
    )
    return list(db.scalars(stmt).unique().all())


def get_recent_questions_across_interviews(
    db: Session,
    *,
    exclude_interview_id: int,
    role: str | None = None,
    topic: str | None = None,
    limit: int = 25,
) -> list[str]:
    """
    Fetch recent questions asked in other interviews (prioritizing the same role or topic)
    so new candidate sessions do not receive identical repeated questions.
    """
    stmt = (
        select(models.Question.question_text)
        .join(models.Interview, models.Question.interview_id == models.Interview.interview_id)
        .where(models.Question.interview_id != exclude_interview_id)
    )
    filters = []
    if role:
        filters.append(models.Interview.role.ilike(f"%{role.strip()}%"))
    if topic:
        filters.append(models.Question.topic.ilike(f"%{topic.strip()}%"))
    if filters:
        stmt = stmt.where(or_(*filters))

    stmt = stmt.order_by(models.Question.question_id.desc()).limit(limit * 2)
    rows = list(db.scalars(stmt).all())

    seen: set[str] = set()
    unique_texts: list[str] = []
    for text in rows:
        cleaned = (text or "").strip()
        key = cleaned.lower()
        if cleaned and key not in seen:
            seen.add(key)
            unique_texts.append(cleaned)
            if len(unique_texts) >= limit:
                break
    return unique_texts


def create_answer(
    db: Session,
    question_id: int,
    answer_text: str,
    time_taken_seconds: int | None,
) -> models.Answer:
    db_answer = models.Answer(
        question_id=question_id,
        answer_text=answer_text,
        time_taken_seconds=time_taken_seconds,
    )
    db.add(db_answer)
    db.commit()
    db.refresh(db_answer)
    return db_answer


def create_evaluation(db: Session, answer_id: int, eval_result: dict) -> models.Evaluation:
    db_eval = models.Evaluation(
        answer_id=answer_id,
        score=eval_result.get("score"),
        knowledge_level=eval_result.get("knowledge_level"),
        confidence=eval_result.get("confidence"),
        missing_concepts=eval_result.get("missing_concepts"),
        feedback=eval_result.get("feedback"),
        next_difficulty=eval_result.get("next_difficulty"),
    )
    db.add(db_eval)
    db.commit()
    db.refresh(db_eval)
    return db_eval
