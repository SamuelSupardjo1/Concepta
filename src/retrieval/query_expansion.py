"""
src/query_expansion.py
======================
Vocabulary mismatch handler comparing 4 automated expansion strategies:
(a) none: raw user query without expansion.
(b) multi_query: local LLM generates multi-query paraphrases fused with RRF.
(c) corpus_term_expansion: finds nearest neighbor curriculum headings/terms in embedding space.
(d) hyde: generates hypothetical document embedding snippet via LLM.
Strictly zero manual synonym dictionaries. Configurable via config.yaml.
"""

import re
from typing import Dict, List, Optional, Set
import numpy as np
from langchain_core.documents import Document

from src.config import (
    QUERY_EXPANSION_METHOD,
    EXPANSION_TOP_TERMS,
    EXPANSION_SIMILARITY_THRESHOLD,
)
from src.generation.llm import OllamaLLM


class QueryExpansionEngine:
    """
    Automated query expansion without manual synonym dictionaries.
    """

    def __init__(
        self,
        method: str = QUERY_EXPANSION_METHOD,
        embedding_model=None,
        llm: Optional[OllamaLLM] = None,
        top_terms: int = EXPANSION_TOP_TERMS,
        similarity_threshold: float = EXPANSION_SIMILARITY_THRESHOLD,
    ):
        self.method = method
        self.embedding_model = embedding_model
        self.llm = llm or OllamaLLM()
        self.top_terms = top_terms
        self.similarity_threshold = similarity_threshold

        # Corpus vocabulary embeddings for method (c)
        self.corpus_terms: List[str] = []
        self.corpus_term_vectors: Optional[np.ndarray] = None

    def build_corpus_vocabulary(self, documents: List[Document]):
        """
        Extract distinct structural headings and technical terms from indexed documents
        and pre-compute their embeddings for corpus term expansion.
        """
        if not self.embedding_model or not documents:
            return

        unique_terms: Set[str] = set()
        for doc in documents:
            meta = doc.metadata or {}
            lesson = meta.get("lesson", "")
            section = meta.get("section", "")
            track = meta.get("track", "")

            for s in [lesson, section, track]:
                if s and len(s) > 2 and s not in ["General Lesson", "General Section"]:
                    clean_s = re.sub(r"[_\(\)\-:0-9]+", " ", s).strip()
                    if len(clean_s) >= 3:
                        unique_terms.add(clean_s.lower())

            # Also extract leading heading-like phrases from page_content
            for line in doc.page_content.splitlines()[:3]:
                line_clean = line.strip().lower()
                if 2 <= len(line_clean.split()) <= 6 and not line_clean.endswith("."):
                    unique_terms.add(line_clean)

        self.corpus_terms = sorted(list(unique_terms))
        if self.corpus_terms:
            embeddings = self.embedding_model.embed_documents(self.corpus_terms)
            vectors = np.array(embeddings)
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            self.corpus_term_vectors = vectors / norms

    def expand(self, query: str, method: Optional[str] = None) -> List[str]:
        """
        Expand query using the configured strategy:
        Returns list of query variants (original query is always first).
        """
        target_method = method or self.method
        if not query or not query.strip():
            return []

        query = query.strip()
        variants = [query]

        if target_method == "none":
            return variants

        elif target_method == "multi_query":
            try:
                prompt = (
                    f"Generate 2 alternative concise search queries in the same language for: '{query}'.\n"
                    f"Only write the 2 queries, one per line, no commentary:"
                )
                response = self.llm.generate(prompt=prompt)
                for line in response.splitlines():
                    cleaned = re.sub(r"^\d+[\.\)]\s*", "", line).strip()
                    if cleaned and cleaned.lower() != query.lower():
                        variants.append(cleaned)
            except Exception:
                pass

        elif target_method == "corpus_term_expansion":
            if self.corpus_term_vectors is not None and self.embedding_model:
                try:
                    q_emb = np.array(self.embedding_model.embed_query(query))
                    q_norm = np.linalg.norm(q_emb)
                    if q_norm > 0:
                        q_emb = q_emb / q_norm
                        sims = np.dot(self.corpus_term_vectors, q_emb)
                        top_idx = np.argsort(sims)[::-1][:self.top_terms]
                        for idx in top_idx:
                            if sims[idx] >= self.similarity_threshold:
                                term = self.corpus_terms[idx]
                                if term not in query.lower():
                                    variants.append(f"{query} {term}")
                except Exception:
                    pass

        elif target_method == "hyde":
            try:
                prompt = (
                    f"Write a brief 1-sentence theoretical explanation for: '{query}'.\n"
                    f"Answer directly without introduction:"
                )
                hypo = self.llm.generate(prompt=prompt).strip()
                if hypo:
                    # Clean out conversational filler
                    hypo_first = hypo.splitlines()[0]
                    variants.append(f"{query} {hypo_first}")
            except Exception:
                pass

        return variants
