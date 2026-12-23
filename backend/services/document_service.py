import logging
from pathlib import Path
import re

from fastapi import UploadFile

from backend.core.config import settings
from backend.core.exceptions import DocumentProcessingError

logger = logging.getLogger(__name__)

_UNSAFE_FILENAME_CHARS = re.compile(r"[^A-Za-z0-9._-]")
_READ_CHUNK_SIZE = 1024 * 1024  # 1 MB


def sanitize_filename(filename: str | None) -> str:
    """Validate and sanitize an uploaded filename to prevent path traversal."""
    if not filename:
        raise DocumentProcessingError("Uploaded file must have a valid filename.")

    basename = Path(filename).name
    ext = Path(basename).suffix.lower()
    if ext not in settings.ALLOWED_UPLOAD_EXTENSIONS:
        allowed = ", ".join(settings.ALLOWED_UPLOAD_EXTENSIONS)
        raise DocumentProcessingError(
            f"Unsupported file type '{ext or 'unknown'}'. Allowed types: {allowed}."
        )

    cleaned = _UNSAFE_FILENAME_CHARS.sub("_", basename).lstrip(".")
    if not cleaned or cleaned == ext:
        cleaned = f"document{ext}"
    return cleaned


async def save_upload_file(interview_id: int, upload_file: UploadFile, doc_type: str) -> Path:
    """Validate size/extension and persist an uploaded file safely on disk."""
    safe_name = sanitize_filename(upload_file.filename)
    interview_dir = settings.UPLOAD_DIR / str(interview_id)
    interview_dir.mkdir(parents=True, exist_ok=True)

    target_path = interview_dir / f"{doc_type}_{safe_name}"
    total_bytes = 0
    max_bytes = settings.max_upload_size_bytes

    try:
        with open(target_path, "wb") as out_file:
            while chunk := await upload_file.read(_READ_CHUNK_SIZE):
                total_bytes += len(chunk)
                if total_bytes > max_bytes:
                    raise DocumentProcessingError(
                        f"File '{safe_name}' exceeds maximum size of {settings.MAX_UPLOAD_SIZE_MB} MB."
                    )
                out_file.write(chunk)
    except DocumentProcessingError:
        target_path.unlink(missing_ok=True)
        raise
    except Exception as exc:
        target_path.unlink(missing_ok=True)
        logger.exception("Failed saving upload '%s' for interview %s", safe_name, interview_id)
        raise DocumentProcessingError(f"Could not save uploaded file '{safe_name}'.") from exc

    if total_bytes == 0:
        target_path.unlink(missing_ok=True)
        raise DocumentProcessingError(f"Uploaded file '{safe_name}' is empty.")

    return target_path


def extract_text(file_path: str | Path) -> str:
    """Extract raw text from PDF, DOCX, or TXT files."""
    path = Path(file_path)
    ext = path.suffix.lower()

    if ext == ".pdf":
        try:
            import pymupdf as fitz

            with fitz.open(path) as doc:
                return "\n".join(page.get_text() for page in doc)
        except Exception as exc:
            raise DocumentProcessingError(f"Failed to read PDF file '{path.name}'.") from exc

    if ext == ".docx":
        try:
            import docx

            document = docx.Document(str(path))
            return "\n".join(paragraph.text for paragraph in document.paragraphs)
        except Exception as exc:
            raise DocumentProcessingError(f"Failed to read DOCX file '{path.name}'.") from exc

    if ext == ".txt":
        try:
            return path.read_text(encoding="utf-8", errors="ignore")
        except Exception as exc:
            raise DocumentProcessingError(f"Failed to read TXT file '{path.name}'.") from exc

    raise DocumentProcessingError(f"Unsupported file type: {ext}")


def _split_recursive(text: str, chunk_size: int, separators: tuple[str, ...]) -> list[str]:
    """Recursively split text on the coarsest separator that produces small enough pieces."""
    if len(text) <= chunk_size:
        return [text] if text else []

    for idx, sep in enumerate(separators):
        if not sep:
            return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]
        if sep in text:
            parts = text.split(sep)
            chunks: list[str] = []
            current = ""
            for part in parts:
                candidate = f"{current}{sep}{part}" if current else part
                if len(candidate) <= chunk_size:
                    current = candidate
                else:
                    if current:
                        chunks.append(current)
                    if len(part) > chunk_size:
                        chunks.extend(_split_recursive(part, chunk_size, separators[idx + 1 :]))
                        current = ""
                    else:
                        current = part
            if current:
                chunks.append(current)
            return chunks

    return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]


def chunk_text(
    text: str,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[str]:
    """Split text into overlapping chunks for vector indexing."""
    size = chunk_size if chunk_size is not None else settings.CHUNK_SIZE
    overlap = chunk_overlap if chunk_overlap is not None else settings.CHUNK_OVERLAP
    if size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size")

    stripped = text.strip()
    if not stripped:
        return []

    base_chunks = _split_recursive(stripped, size, ("\n\n", "\n", " ", ""))
    if overlap == 0 or len(base_chunks) <= 1:
        return base_chunks

    overlapped = [base_chunks[0]]
    for prev, cur in zip(base_chunks, base_chunks[1:]):
        tail = prev[-overlap:]
        merged = f"{tail} {cur}".strip() if len(tail) + len(cur) + 1 <= size else cur
        overlapped.append(merged)
    return overlapped
