"""
src/db_initializer.py
======================
Ensures the production ChromaDB is populated before the app starts.

If the collection is empty or does not exist, automatically runs
IndexingPipeline on all PDFs found in KNOWLEDGE_BASE_DIR.

Usage (called automatically by src/app.py):
    from src.storage.db_initializer import ensure_db_ready
    ensure_db_ready()
"""

import logging
import os

import chromadb

from src.config import (
    PROD_DB_DIR,
    PROD_COLLECTION,
    KNOWLEDGE_BASE_DIR,
)
from src.storage.indexing_pipeline import IndexingPipeline

logger = logging.getLogger(__name__)

SEP = "=" * 60


def _get_chunk_count() -> int:
    """Return the number of chunks currently stored in the production DB."""
    try:
        client = chromadb.PersistentClient(path=PROD_DB_DIR)
        collection = client.get_collection(PROD_COLLECTION)
        return collection.count()
    except Exception:
        return 0


def ensure_db_ready(force: bool = False) -> int:
    """
    Check the production ChromaDB and, if empty, index all PDFs.

    Args:
        force: If True, always re-index even if the DB already has data.

    Returns:
        Total number of chunks in the DB after the check.
    """
    count = _get_chunk_count()

    if count > 0 and not force:
        logger.info("ChromaDB ready: %d chunks in '%s'.", count, PROD_COLLECTION)
        print(f"[DB] Koleksi '{PROD_COLLECTION}' sudah berisi {count:,} chunks. Siap digunakan.")
        return count

    # DB is empty — need to index
    pdf_files = sorted([
        f for f in os.listdir(KNOWLEDGE_BASE_DIR) if f.lower().endswith(".pdf")
    ])

    if not pdf_files:
        print(f"[DB] ERROR: Tidak ada PDF di: {KNOWLEDGE_BASE_DIR}")
        logger.error("No PDF files found in %s", KNOWLEDGE_BASE_DIR)
        return 0

    print()
    print(SEP)
    if force:
        print("  AUTO-INIT: Force re-indexing ChromaDB...")
    else:
        print("  AUTO-INIT: ChromaDB kosong — mulai indexing semua buku...")
    print(SEP)
    print(f"  Folder  : {KNOWLEDGE_BASE_DIR}")
    print(f"  Buku    : {len(pdf_files)} PDF")
    print(f"  DB      : {PROD_DB_DIR}")
    print(f"  Koleksi : {PROD_COLLECTION}")
    print()
    for i, f in enumerate(pdf_files, 1):
        print(f"  [{i:2d}] {f}")
    print()
    print("  Proses ini mungkin memakan waktu 5–15 menit...")
    print(SEP)

    pipeline = IndexingPipeline(
        lesson_path=KNOWLEDGE_BASE_DIR,
        persist_directory=PROD_DB_DIR,
        collection_name=PROD_COLLECTION,
    )
    pipeline.run()

    final_count = _get_chunk_count()
    print()
    print(SEP)
    print(f"  ✅ AUTO-INIT SELESAI: {final_count:,} chunks tersimpan di ChromaDB.")
    print(SEP)
    print()

    return final_count
