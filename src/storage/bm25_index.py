"""
src/bm25_index.py
=================
BM25 lexical retrieval index built over chunk corpus using rank_bm25.
Provides complementary lexical exact-matching to dense vector embeddings.
Strictly zero curriculum hardcoding.
"""

import os
import pickle
import re
from typing import Dict, List, Optional, Tuple
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi


class BM25CorpusIndex:
    """
    BM25 lexical index supporting fast keyword search and Reciprocal Rank Fusion.
    """

    def __init__(self, documents: Optional[List[Document]] = None):
        self.documents: List[Document] = documents or []
        self.bm25: Optional[BM25Okapi] = None
        if self.documents:
            self._build_index()

    def _tokenize(self, text: str) -> List[str]:
        """Normalize and tokenize text into keywords and technical tokens."""
        if not text:
            return []
        text_lower = text.lower()
        # Keep alphanumeric words, hyphenated technical terms, and underscore identifiers
        tokens = re.findall(r"\b[a-zA-Z0-9_-]{2,}\b", text_lower)
        return tokens

    def _build_index(self):
        tokenized_corpus = [self._tokenize(doc.page_content) for doc in self.documents]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def search(self, query: str, top_k: int = 20) -> List[Tuple[Document, float]]:
        """
        Retrieve top-k documents matching query via BM25 lexical score.
        """
        if not self.bm25 or not self.documents:
            return []

        tokens = self._tokenize(query)
        if not tokens:
            return []

        scores = self.bm25.get_scores(tokens)
        scored_pairs = []
        for idx, score in enumerate(scores):
            if score > 0.0:
                scored_pairs.append((self.documents[idx], float(score)))

        scored_pairs.sort(key=lambda x: x[1], reverse=True)
        return scored_pairs[:top_k]

    def save(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"documents": self.documents, "bm25": self.bm25}, f)

    @classmethod
    def load(cls, path: str) -> "BM25CorpusIndex":
        with open(path, "rb") as f:
            data = pickle.load(f)
        idx = cls(documents=data["documents"])
        idx.bm25 = data["bm25"]
        return idx
