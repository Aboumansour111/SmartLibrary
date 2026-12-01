from __future__ import annotations

import json
import os
import re
import sqlite3
from pathlib import Path
from typing import Callable

import fitz
import pytesseract
from PIL import Image


OCR_LANGUAGE = os.getenv("OCR_LANGUAGE", "fas")
OCR_DPI = int(os.getenv("OCR_DPI", "250"))
TESSERACT_CMD = os.getenv("TESSERACT_CMD")
if TESSERACT_CMD:
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD


def normalize_persian(text: str) -> str:
    """Normalize common Persian/Arabic glyph variants for indexing."""
    replacements = {
        "ي": "ی",
        "ى": "ی",
        "ك": "ک",
        "ۀ": "ه",
        "ة": "ه",
        "ؤ": "و",
        "إ": "ا",
        "أ": "ا",
        "ٱ": "ا",
        "ـ": "",
        "\u200f": "",
        "\u200e": "",
    }
    for source, target in replacements.items():
        text = text.replace(source, target)
    text = re.sub(r"[\u064B-\u065F\u0670]", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    return text.strip()


def make_chunks(text: str, max_chars: int = 1100, overlap: int = 160) -> list[str]:
    """Split page text into overlapping chunks without losing page association."""
    text = normalize_persian(text)
    if not text:
        return []
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start + max_chars // 2, end)
            if boundary > start:
                end = boundary
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def init_database(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS pages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                book_id TEXT NOT NULL,
                page_number INTEGER NOT NULL,
                text TEXT NOT NULL,
                normalized_text TEXT NOT NULL,
                image_path TEXT NOT NULL,
                UNIQUE(book_id, page_number)
            )
        """)
        connection.execute("""
            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                book_id TEXT NOT NULL,
                page_number INTEGER NOT NULL,
                chunk_index INTEGER NOT NULL,
                text TEXT NOT NULL
            )
        """)
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_pages_book ON pages(book_id, page_number)"
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_chunks_book ON chunks(book_id, page_number)"
        )
        connection.commit()


def process_pdf(
    pdf_path: Path,
    book_id: str,
    book_dir: Path,
    db_path: Path,
    progress: Callable[[int, int], None] | None = None,
) -> int:
    """Render each PDF page, OCR it in Persian, and persist page text/chunks."""
    init_database(db_path)
    images_dir = book_dir / "pages"
    images_dir.mkdir(parents=True, exist_ok=True)
    scale = OCR_DPI / 72
    matrix = fitz.Matrix(scale, scale)
    total_pages = 0

    with fitz.open(pdf_path) as document, sqlite3.connect(db_path) as connection:
        total_pages = document.page_count
        for index, page in enumerate(document):
            page_number = index + 1
            pixmap = page.get_pixmap(matrix=matrix, alpha=False)
            image_path = images_dir / f"page-{page_number:05d}.png"
            pixmap.save(image_path)

            with Image.open(image_path) as image:
                raw_text = pytesseract.image_to_string(
                    image,
                    lang=OCR_LANGUAGE,
                    config="--oem 1 --psm 3",
                )

            normalized = normalize_persian(raw_text)
            connection.execute(
                """INSERT INTO pages
                   (book_id, page_number, text, normalized_text, image_path)
                   VALUES (?, ?, ?, ?, ?)
                   ON CONFLICT(book_id, page_number) DO UPDATE SET
                     text=excluded.text,
                     normalized_text=excluded.normalized_text,
                     image_path=excluded.image_path""",
                (book_id, page_number, raw_text, normalized, str(image_path)),
            )
            connection.execute(
                "DELETE FROM chunks WHERE book_id=? AND page_number=?",
                (book_id, page_number),
            )
            for chunk_index, chunk in enumerate(make_chunks(normalized)):
                connection.execute(
                    """INSERT INTO chunks
                       (book_id, page_number, chunk_index, text)
                       VALUES (?, ?, ?, ?)""",
                    (book_id, page_number, chunk_index, chunk),
                )
            connection.commit()
            if progress:
                progress(page_number, total_pages)

    return total_pages


def get_pages(db_path: Path, book_id: str, limit: int = 50) -> list[dict]:
    with sqlite3.connect(db_path) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            """SELECT page_number, text, normalized_text, image_path
               FROM pages WHERE book_id=?
               ORDER BY page_number LIMIT ?""",
            (book_id, limit),
        ).fetchall()
    return [dict(row) for row in rows]


def search_pages(db_path: Path, query: str, limit: int = 20) -> list[dict]:
    normalized_query = normalize_persian(query)
    if not normalized_query:
        return []
    pattern = f"%{normalized_query}%"
    with sqlite3.connect(db_path) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            """SELECT p.book_id, p.page_number, p.text, p.image_path
               FROM pages p
               WHERE p.normalized_text LIKE ?
               ORDER BY p.book_id, p.page_number LIMIT ?""",
            (pattern, limit),
        ).fetchall()
    return [dict(row) for row in rows]
