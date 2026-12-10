"""
rebuild_vector_db.py
====================
Re-indexes curriculum learning materials into ChromaDB using the canonical IndexingPipeline.

Supports:
1. Rebuilding the entire curriculum knowledge base (all 9 PDF books) [DEFAULT]
2. Rebuilding / testing a single specific PDF book (e.g. for rapid debugging of heuristics)

Usage:
    # 1. Rebuild entire knowledge base into production DB:
    python scripts/rebuild_vector_db.py

    # 2. Rebuild a single specific PDF book:
    python scripts/rebuild_vector_db.py --source "knowledge_base/(Python) Teens Lower T1_ID_8Meetings.pdf"

    # 3. Specify custom DB path or collection:
    python scripts/rebuild_vector_db.py --db data/chroma/prod --collection concepta
"""

import argparse
import logging
import os
import sys

# Ensure repository root is in sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import (
    PROD_DB_DIR,
    PROD_COLLECTION,
    LOG_LEVEL,
    KNOWLEDGE_BASE_DIR,
)

logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.WARNING),
    format="%(levelname)s [%(name)s] %(message)s",
)


def main():
    parser = argparse.ArgumentParser(
        description="Re-index curriculum PDFs into ChromaDB via IndexingPipeline."
    )
    parser.add_argument(
        "--source",
        "--pdf",
        dest="source",
        default=KNOWLEDGE_BASE_DIR,
        help="Path to a directory of PDFs or a single PDF file (default: knowledge_base).",
    )
    parser.add_argument(
        "--db",
        default=PROD_DB_DIR,
        help=f"ChromaDB persist directory (default: {PROD_DB_DIR}).",
    )
    parser.add_argument(
        "--collection",
        default=PROD_COLLECTION,
        help=f"ChromaDB collection name (default: {PROD_COLLECTION}).",
    )
    args = parser.parse_args()

    source_path = os.path.abspath(args.source)
    if not os.path.exists(source_path):
        print(f"[ERROR] Source path not found: {source_path}")
        sys.exit(1)

    is_single_file = os.path.isfile(source_path)
    target_desc = (
        f"Single Book: {os.path.basename(source_path)}"
        if is_single_file
        else f"All Curriculum Books in: {source_path}"
    )

    print("=" * 70)
    print("CONCEPTA - REBUILD VECTOR DATABASE")
    print("=" * 70)
    print(f"  Target     : {target_desc}")
    print(f"  Chroma DB  : {args.db}")
    print(f"  Collection : {args.collection}")
    print("=" * 70)

    from src.storage.indexing_pipeline import IndexingPipeline

    pipeline = IndexingPipeline(
        lesson_path=source_path,
        persist_directory=args.db,
        collection_name=args.collection,
    )
    docs = pipeline.run()
    
    print("\n[BM25] Building BM25 index from indexed documents...")
    from src.storage.bm25_index import BM25CorpusIndex
    from src.config import CHROMA_DIR
    bm25 = BM25CorpusIndex(docs)
    bm25_path = os.path.join(CHROMA_DIR, "bm25_index.pkl")
    bm25.save(bm25_path)
    print(f"[BM25] Saved {len(docs)} documents to {bm25_path}")

    print("\n[DONE] Vector database and BM25 index rebuild completed successfully.")


if __name__ == "__main__":
    main()
