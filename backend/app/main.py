from __future__ import annotations

import json
import os
import shutil
import uuid
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from .processor import get_pages, init_database, process_pdf, search_pages


DATA_DIR = Path(os.getenv("SMARTLIBRARY_DATA_DIR", "./data")).resolve()
BOOKS_DIR = DATA_DIR / "books"
DB_PATH = DATA_DIR / "smartlibrary.sqlite3"
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(500 * 1024 * 1024)))

BOOKS_DIR.mkdir(parents=True, exist_ok=True)
init_database(DB_PATH)

app = FastAPI(
    title="SmartLibrary API",
    description="Persian scanned-book ingestion and OCR API",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def metadata_path(book_id: str) -> Path:
    return BOOKS_DIR / book_id / "metadata.json"


def read_metadata(book_id: str) -> dict:
    path = metadata_path(book_id)
    if not path.exists():
        raise HTTPException(status_code=404, detail="کتاب پیدا نشد")
    return json.loads(path.read_text(encoding="utf-8"))


def write_metadata(book_id: str, data: dict) -> None:
    path = metadata_path(book_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def run_ocr(book_id: str) -> None:
    metadata = read_metadata(book_id)
    metadata["status"] = "processing"
    metadata["error"] = None
    write_metadata(book_id, metadata)
    book_dir = BOOKS_DIR / book_id
    try:
        def update_progress(done: int, total: int) -> None:
            current = read_metadata(book_id)
            current["processed_pages"] = done
            current["total_pages"] = total
            write_metadata(book_id, current)

        total = process_pdf(
            book_dir / "original.pdf",
            book_id,
            book_dir,
            DB_PATH,
            progress=update_progress,
        )
        metadata = read_metadata(book_id)
        metadata.update(status="completed", processed_pages=total, total_pages=total)
        write_metadata(book_id, metadata)
    except Exception as exc:
        metadata = read_metadata(book_id)
        metadata.update(status="failed", error=str(exc))
        write_metadata(book_id, metadata)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "service": "SmartLibrary API"}


@app.post("/books/upload")
async def upload_book(title: str = Form(...), file: UploadFile = File(...)) -> dict:
    if not file.filename or Path(file.filename).suffix.lower() != ".pdf":
        raise HTTPException(status_code=400, detail="فقط فایل PDF پذیرفته می‌شود")

    book_id = uuid.uuid4().hex
    book_dir = BOOKS_DIR / book_id
    book_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = book_dir / "original.pdf"
    size = 0

    try:
        with pdf_path.open("wb") as output:
            while True:
                block = await file.read(1024 * 1024)
                if not block:
                    break
                size += len(block)
                if size > MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="حجم فایل بیش از حد مجاز است")
                output.write(block)
    except Exception:
        shutil.rmtree(book_dir, ignore_errors=True)
        raise
    finally:
        await file.close()

    if size == 0:
        shutil.rmtree(book_dir, ignore_errors=True)
        raise HTTPException(status_code=400, detail="فایل خالی است")

    try:
        import fitz
        with fitz.open(pdf_path) as document:
            page_count = document.page_count
            if page_count < 1:
                raise ValueError("PDF بدون صفحه است")
    except Exception as exc:
        shutil.rmtree(book_dir, ignore_errors=True)
        raise HTTPException(status_code=400, detail=f"PDF معتبر نیست: {exc}")

    metadata = {
        "id": book_id,
        "title": title.strip(),
        "filename": file.filename,
        "size_bytes": size,
        "total_pages": page_count,
        "processed_pages": 0,
        "status": "uploaded",
        "error": None,
    }
    write_metadata(book_id, metadata)
    return metadata


@app.post("/books/{book_id}/process")
def process_book(book_id: str, background_tasks: BackgroundTasks) -> dict:
    metadata = read_metadata(book_id)
    if metadata["status"] in ("queued", "processing"):
        return {"message": "پردازش این کتاب در حال انجام است", "book": metadata}
    if metadata["status"] == "completed":
        return {"message": "این کتاب قبلاً پردازش شده است", "book": metadata}
    background_tasks.add_task(run_ocr, book_id)
    metadata["status"] = "queued"
    write_metadata(book_id, metadata)
    return {"message": "کتاب در صف پردازش قرار گرفت", "book": metadata}


@app.get("/books/{book_id}")
def get_book(book_id: str) -> dict:
    return read_metadata(book_id)


@app.get("/books/{book_id}/pages")
def book_pages(book_id: str, limit: int = 50) -> dict:
    metadata = read_metadata(book_id)
    if metadata["status"] != "completed":
        raise HTTPException(status_code=409, detail="پردازش کتاب هنوز کامل نشده است")
    return {"book": metadata, "pages": get_pages(DB_PATH, book_id, min(max(limit, 1), 200))}


@app.get("/books/{book_id}/pages/{page_number}/image")
def page_image(book_id: str, page_number: int) -> FileResponse:
    read_metadata(book_id)
    if page_number < 1:
        raise HTTPException(status_code=404, detail="شماره صفحه نامعتبر است")
    image_path = BOOKS_DIR / book_id / "pages" / f"page-{page_number:05d}.png"
    if not image_path.is_file():
        raise HTTPException(status_code=404, detail="تصویر صفحه پیدا نشد")
    return FileResponse(image_path, media_type="image/png")


@app.get("/search")
def search(q: str, limit: int = 20) -> dict:
    return {"query": q, "results": search_pages(DB_PATH, q, min(max(limit, 1), 100))}
