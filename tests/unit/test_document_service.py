import asyncio
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi import UploadFile

from backend.core.exceptions import DocumentProcessingError
from backend.services import document_service


class TestDocumentService(unittest.TestCase):
    def test_sanitize_filename_blocks_path_traversal(self) -> None:
        self.assertEqual(document_service.sanitize_filename("../../secret/jd.pdf"), "jd.pdf")
        self.assertEqual(document_service.sanitize_filename("my resume (1).docx"), "my_resume__1_.docx")

    def test_sanitize_filename_rejects_disallowed_extensions(self) -> None:
        with self.assertRaises(DocumentProcessingError):
            document_service.sanitize_filename("malware.exe")
        with self.assertRaises(DocumentProcessingError):
            document_service.sanitize_filename(None)

    def test_extract_text_and_chunk_txt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            txt_path = Path(tmp) / "syllabus.txt"
            content = "Principal Component Analysis reduces dimensionality. " * 25
            txt_path.write_text(content, encoding="utf-8")

            extracted = document_service.extract_text(txt_path)
            self.assertIn("Principal Component Analysis", extracted)

            chunks = document_service.chunk_text(extracted, chunk_size=120, chunk_overlap=20)
            self.assertGreater(len(chunks), 1)

    def test_save_upload_file_persists_and_enforces_limits(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(document_service.settings, "UPLOAD_DIR", Path(tmp)):
                upload = UploadFile(filename="../jd.txt", file=io.BytesIO(b"Python and SQL skills"))
                saved = asyncio.run(document_service.save_upload_file(7, upload, "jd"))
                self.assertTrue(saved.exists())
                self.assertEqual(saved.name, "jd_jd.txt")
                self.assertEqual(saved.read_text(encoding="utf-8"), "Python and SQL skills")

                empty_upload = UploadFile(filename="empty.txt", file=io.BytesIO(b""))
                with self.assertRaises(DocumentProcessingError):
                    asyncio.run(document_service.save_upload_file(7, empty_upload, "jd"))

            with (
                patch.object(document_service.settings, "UPLOAD_DIR", Path(tmp)),
                patch.object(document_service.settings, "MAX_UPLOAD_SIZE_MB", 0),
            ):
                oversized = UploadFile(filename="big.txt", file=io.BytesIO(b"abc"))
                with self.assertRaises(DocumentProcessingError):
                    asyncio.run(document_service.save_upload_file(7, oversized, "jd"))


if __name__ == "__main__":
    unittest.main()
