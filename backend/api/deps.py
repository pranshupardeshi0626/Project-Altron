from fastapi import Depends
from sqlalchemy.orm import Session

from backend.core.exceptions import ResourceNotFoundError
from backend.db import models
from backend.db.session import get_db
from backend.repositories import interview_repo


def get_interview_or_404(
    interview_id: int,
    db: Session = Depends(get_db),
) -> models.Interview:
    """Fetch an interview by ID or raise ResourceNotFoundError (404)."""
    db_interview = interview_repo.get_interview(db, interview_id)
    if db_interview is None:
        raise ResourceNotFoundError(f"Interview {interview_id} not found")
    return db_interview
