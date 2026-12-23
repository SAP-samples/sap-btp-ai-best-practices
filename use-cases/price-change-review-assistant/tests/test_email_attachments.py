from __future__ import annotations

import base64
import unittest
from io import BytesIO

from openpyxl import Workbook

from api.app.price_changes.attachments import (
    AttachmentTooLargeError,
    UnsupportedAttachmentTypeError,
    attachment_to_responses_content_blocks,
    build_email_attachment,
    sanitize_filename,
)


class EmailAttachmentTests(unittest.TestCase):
    def test_sanitize_filename_removes_path_segments_and_nulls(self) -> None:
        self.assertEqual(sanitize_filename("../price\x00 update.csv"), "price update.csv")
        self.assertEqual(sanitize_filename("   "), "attachment")

    def test_build_csv_attachment_stores_base64_and_preview_text(self) -> None:
        attachment = build_email_attachment(
            filename="../price update.csv",
            mime_type="text/csv",
            content=b"sku,new_price\nA1,12.50\n",
            source="manual",
        )

        self.assertEqual(attachment.filename, "price update.csv")
        self.assertEqual(attachment.file_extension, "csv")
        self.assertEqual(attachment.mime_type, "text/csv")
        self.assertEqual(attachment.size_bytes, 23)
        self.assertEqual(base64.b64decode(attachment.content_base64), b"sku,new_price\nA1,12.50\n")
        self.assertIn("A1,12.50", attachment.text_preview or "")

    def test_build_pdf_attachment_uses_pdf_content_block(self) -> None:
        attachment = build_email_attachment(
            filename="request.pdf",
            mime_type="application/pdf",
            content=b"%PDF-1.7 fake",
            source="gmail",
            provider_attachment_id="att-1",
        )

        blocks = attachment_to_responses_content_blocks(attachment)

        self.assertEqual(blocks[0]["type"], "input_file")
        self.assertEqual(blocks[0]["filename"], "request.pdf")
        self.assertTrue(blocks[0]["file_data"].startswith("data:application/pdf;base64,"))
        self.assertIsNone(attachment.text_preview)

    def test_build_xlsx_attachment_creates_bounded_text_preview(self) -> None:
        workbook = Workbook()
        sheet = workbook.active
        sheet.title = "Prices"
        sheet.append(["material", "new_price"])
        sheet.append(["A1", 12.5])
        buffer = BytesIO()
        workbook.save(buffer)

        attachment = build_email_attachment(
            filename="price-list.xlsx",
            mime_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            content=buffer.getvalue(),
            source="manual",
        )

        self.assertEqual(attachment.file_extension, "xlsx")
        self.assertIn("Sheet: Prices", attachment.text_preview or "")
        self.assertIn("material,new_price", attachment.text_preview or "")
        self.assertIn("A1,12.5", attachment.text_preview or "")

    def test_unsupported_attachment_type_is_rejected(self) -> None:
        with self.assertRaises(UnsupportedAttachmentTypeError):
            build_email_attachment(
                filename="notes.txt",
                mime_type="text/plain",
                content=b"hello",
                source="manual",
            )

    def test_attachment_larger_than_limit_is_rejected(self) -> None:
        with self.assertRaises(AttachmentTooLargeError):
            build_email_attachment(
                filename="large.csv",
                mime_type="text/csv",
                content=b"x" * 11,
                source="manual",
                max_size_bytes=10,
            )


if __name__ == "__main__":
    unittest.main()
