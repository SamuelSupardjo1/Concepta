"""
src/retriever.py
================
Production Hybrid Retriever for CONCEPTA.
Combines:
1. Dense vector semantic retrieval (multilingual embedding)
2. Sparse BM25 lexical keyword retrieval
3. Reciprocal Rank Fusion (RRF)
4. Module centroid soft routing boost
5. Query expansion engine (corpus term expansion / multi-query / HyDE / none)
6. Cross-Encoder deep token reranker
7. Conceptual chunk type filtering (removes exercises/UI instructions for theory questions)

Strictly zero curriculum hardcoding. All hyperparameters in config.yaml.
"""

import os
import re
from typing import Dict, List, Optional, Tuple
from langchain_core.documents import Document

from src.config import (
    RETRIEVER_TOP_K,
    RETRIEVER_CANDIDATE_K,
    RETRIEVER_RRF_K,
    RETRIEVER_DENSE_WEIGHT,
    RETRIEVER_BM25_WEIGHT,
    CONCEPTUAL_EXCLUDE_TYPES,
    PROD_DB_DIR,
    PROD_COLLECTION,
    CHROMA_DIR,
)
from src.storage.embedding import EmbeddingModel
from src.storage.vectordb import LessonVectorDB
from src.storage.bm25_index import BM25CorpusIndex
from src.retrieval.module_router import ModuleCentroidRouter
from src.retrieval.reranker import CrossEncoderReranker
from src.retrieval.query_expansion import QueryExpansionEngine


class LessonRetriever:
    """
    State-of-the-art hybrid retriever fusing dense vectors, BM25, and cross-encoders.
    """

    def __init__(
        self,
        top_k: int = RETRIEVER_TOP_K,
        candidate_k: int = RETRIEVER_CANDIDATE_K,
        rrf_k: int = RETRIEVER_RRF_K,
        dense_weight: float = RETRIEVER_DENSE_WEIGHT,
        bm25_weight: float = RETRIEVER_BM25_WEIGHT,
        vectordb: Optional[LessonVectorDB] = None,
        verbose: bool = False,
        **kwargs,
    ):
        self.top_k = top_k
        self.candidate_k = candidate_k
        self.rrf_k = rrf_k
        self.dense_weight = dense_weight
        self.bm25_weight = bm25_weight
        self.verbose = verbose

        # 1. Vector DB & Embedding
        if vectordb is not None:
            self.vectordb = vectordb
            self.embedding = getattr(vectordb, "embedding_model", None)
        else:
            self.embedding = EmbeddingModel().get_model()
            self.vectordb = LessonVectorDB(self.embedding, persist_directory=PROD_DB_DIR, collection_name=PROD_COLLECTION)

        # 2. BM25 Index
        bm25_path = os.path.join(CHROMA_DIR, "bm25_index.pkl")
        if os.path.exists(bm25_path):
            self.bm25_index = BM25CorpusIndex.load(bm25_path)
        else:
            self.bm25_index = self._initialize_bm25_from_db()
            if self.bm25_index and self.bm25_index.documents:
                self.bm25_index.save(bm25_path)

        # 3. Module Centroid Router
        self.router = ModuleCentroidRouter(embedding_model=self.embedding)
        if self.bm25_index and self.bm25_index.documents:
            self.router.build_centroids(self.bm25_index.documents)

        # 4. Query Expansion Engine
        self.expander = QueryExpansionEngine(embedding_model=self.embedding)
        if self.bm25_index and self.bm25_index.documents:
            self.expander.build_corpus_vocabulary(self.bm25_index.documents)

        # 5. Cross-Encoder Reranker
        self.reranker = CrossEncoderReranker()

    def _initialize_bm25_from_db(self) -> BM25CorpusIndex:
        """Fetch all documents from ChromaDB and construct BM25 index."""
        try:
            col = self.vectordb.get_db()._collection
            data = col.get(include=["documents", "metadatas"])
            docs = []
            for text, meta in zip(data.get("documents", []), data.get("metadatas", [])):
                docs.append(Document(page_content=text, metadata=meta or {}))
            return BM25CorpusIndex(docs)
        except Exception:
            return BM25CorpusIndex([])

    def is_conceptual_query(self, query: str) -> bool:
        """
        Determines whether the user question is inquiring about concepts, definitions, or mechanisms.
        """
        q_lower = query.lower()
        concept_patterns = [
            r"\bapa\b", r"\bapakah\b", r"\bjelaskan\b", r"\bpengertian\b",
            r"\bdefinisi\b", r"\bfungsi\b", r"\bkegunaan\b", r"\bdigunakan\b",
            r"\bmengapa\b", r"\bkenapa\b", r"\bbagaimana\b", r"\barti\b",
            r"\bwhat\b", r"\bwhy\b", r"\bhow\b", r"\bexplain\b", r"\bdefinition\b",
            r"\bpurpose\b", r"\bconcept\b", r"\bdifference\b", r"\bperbedaan\b"
        ]
        return any(re.search(pat, q_lower) for pat in concept_patterns)

    def _expand_bilingual_query(self, query: str) -> List[str]:
        """Bilingual translation/expansion helper for cross-lingual query mapping."""
        q_lower = query.lower()
        expanded = [query]
        if "apa itu" in q_lower:
            expanded.append(re.sub(r"\bapa itu\b", "what is", q_lower))
        if "bagaimana cara" in q_lower:
            expanded.append(re.sub(r"\bbagaimana cara\b", "how to", q_lower))
        return expanded

    def retrieve(
        self,
        query: str,
        source_filter: Optional[str] = None,
        expansion_method: Optional[str] = None,
    ) -> List[Document]:
        """
        Full retrieval pipeline:
        Query Expansion -> Dense + BM25 Candidate Generation -> RRF + Module Routing -> Reranker -> Type Filtering
        """
        if not query or not query.strip():
            return []

        query = query.strip()
        is_concept = self.is_conceptual_query(query)

        # 1. Query Expansion (configured strategy: none, corpus_term_expansion, multi_query, hyde)
        query_variants = self.expander.expand(query, method=expansion_method)

        # 2. Candidate Retrieval per variant (Dense & BM25)
        dense_candidates: Dict[str, Tuple[Document, int, float]] = {}  # text -> (doc, rank, distance)
        bm25_candidates: Dict[str, Tuple[Document, int, float]] = {}   # text -> (doc, rank, score)

        for q_var in query_variants:
            # (A) Dense search
            try:
                dense_res = self.vectordb.get_db().similarity_search_with_score(q_var, k=self.candidate_k)
                for rank, (doc, dist) in enumerate(dense_res, 1):
                    txt = doc.page_content
                    if txt not in dense_candidates or rank < dense_candidates[txt][1]:
                        dense_candidates[txt] = (doc, rank, dist)
            except Exception:
                pass

            # (B) BM25 search
            try:
                bm25_res = self.bm25_index.search(q_var, top_k=self.candidate_k)
                for rank, (doc, score) in enumerate(bm25_res, 1):
                    txt = doc.page_content
                    if txt not in bm25_candidates or rank < bm25_candidates[txt][1]:
                        bm25_candidates[txt] = (doc, rank, score)
            except Exception:
                pass

        # 3. Reciprocal Rank Fusion (RRF) + Module Centroid Routing Boost
        all_candidate_texts = set(dense_candidates.keys()) | set(bm25_candidates.keys())
        routing_boosts = self.router.get_routing_boosts(query)

        rrf_scored: List[Tuple[Document, float]] = []

        for txt in all_candidate_texts:
            # Pick doc object
            doc = dense_candidates[txt][0] if txt in dense_candidates else bm25_candidates[txt][0]

            # Optional source filter
            if source_filter and source_filter.strip():
                doc_src = str(doc.metadata.get("source", "")).lower()
                if source_filter.lower() not in doc_src:
                    continue

            # Dense RRF component
            dense_rank = dense_candidates[txt][1] if txt in dense_candidates else 9999
            dense_dist = dense_candidates[txt][2] if txt in dense_candidates else 1.0
            score_dense = self.dense_weight / (self.rrf_k + dense_rank)

            # BM25 RRF component
            bm25_rank = bm25_candidates[txt][1] if txt in bm25_candidates else 9999
            score_bm25 = self.bm25_weight / (self.rrf_k + bm25_rank)

            # Routing boost
            src = doc.metadata.get("source", "")
            route_boost = routing_boosts.get(src, 0.0)

            total_rrf = score_dense + score_bm25 + route_boost

            doc.metadata["rrf_score"] = round(total_rrf, 5)
            doc.metadata["distance"] = round(float(dense_dist), 4)

            rrf_scored.append((doc, total_rrf))

        if not rrf_scored:
            return []

        # Sort by RRF score to select top candidates for cross-encoder reranking
        rrf_scored.sort(key=lambda x: x[1], reverse=True)
        top_candidates = [item[0] for item in rrf_scored[:self.candidate_k]]

        # 4. Cross-Encoder Reranker
        reranked_pairs = self.reranker.rerank(query, top_candidates, top_n=self.candidate_k)

        # 5. Conceptual Chunk Type Filtering
        # For conceptual questions, exclude exercises (worksheets with blanks) and UI instructions
        final_docs: List[Document] = []
        for doc, rerank_score in reranked_pairs:
            c_type = doc.metadata.get("chunk_type", "concept")
            # Table-of-contents pages ("TITLE ....... 70") are noise for every query
            if len(re.findall(r"\.{5,}\s*\d{1,3}\b", doc.page_content)) >= 3:
                continue
            if is_concept and c_type in CONCEPTUAL_EXCLUDE_TYPES:
                if self.verbose:
                    print(f"[Retriever] Filtering out {c_type} chunk from conceptual query.")
                continue

            doc.metadata["relevance"] = round(float(rerank_score), 4)
            final_docs.append(doc)
            if len(final_docs) >= self.top_k:
                break

        # Fallback if all candidates were filtered out
        if not final_docs and reranked_pairs:
            final_docs = [p[0] for p in reranked_pairs[:self.top_k]]

        return final_docs
