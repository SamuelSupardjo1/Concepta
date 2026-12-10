"""
src/baseline/retriever.py
=========================
Standard Naïve Dense Retriever:
Melakukan pencarian kemiripan vektor murni (top-k) langsung pada ChromaDB
tanpa filter metadata structure, tanpa dynamic lexical grounding,
dan tanpa query expansion.
"""

import os
from src.storage.vectordb import LessonVectorDB
from src.config import RETRIEVER_MAX_DISTANCE


class BaselineRetriever:
    """Standard Naïve Dense Retriever untuk perbandingan baseline."""

    def __init__(
        self,
        vectordb: LessonVectorDB,
        top_k: int = 5,
        max_distance: float = RETRIEVER_MAX_DISTANCE,
    ) -> None:
        self.vectordb = vectordb
        self.top_k = top_k
        self.max_distance = max_distance

    def retrieve(self, query: str, source_filter: str = None, **kwargs) -> list:
        if not query or not query.strip():
            return []
        try:
            k_fetch = self.top_k * 4 if source_filter else self.top_k
            results = self.vectordb.get_db().similarity_search_with_score(
                query.strip(),
                k=k_fetch,
            )
        except Exception as err:
            print(f"    [BaselineRetriever Error] {err}")
            return []

        docs = []
        for doc, score in results:
            if source_filter:
                doc_src = os.path.basename(doc.metadata.get("source", ""))
                if source_filter.lower() not in doc_src.lower():
                    continue
            if self.max_distance is None or score <= self.max_distance:
                docs.append(doc)
            if len(docs) >= self.top_k:
                break
        return docs
