"""
src/module_router.py
====================
Dynamic Module Router using embedding space centroids.
Calculates centroid vectors for each module/track from indexed chunks.
Provides a soft routing boost to chunks whose module centroid is semantically close to the query.
Strictly zero curriculum hardcoding.
"""

from typing import Dict, List, Optional
import numpy as np
from langchain_core.documents import Document

from src.config import CENTROID_BOOST_WEIGHT, ROUTING_ENABLED


class ModuleCentroidRouter:
    """
    Computes module centroids and scores query-to-module semantic affinity.
    """

    def __init__(
        self,
        embedding_model=None,
        boost_weight: float = CENTROID_BOOST_WEIGHT,
        enabled: bool = ROUTING_ENABLED,
    ):
        self.embedding_model = embedding_model
        self.boost_weight = boost_weight
        self.enabled = enabled
        self.module_centroids: Dict[str, np.ndarray] = {}

    def build_centroids(self, documents: List[Document]):
        """Compute the centroid vector for each unique document source."""
        if not self.embedding_model or not documents:
            return

        # Group document texts by source
        docs_by_source: Dict[str, List[str]] = {}
        for d in documents:
            src = d.metadata.get("source", "default")
            docs_by_source.setdefault(src, []).append(d.page_content)

        for src, texts in docs_by_source.items():
            if not texts:
                continue
            # Sample up to 20 representative chunks per source to compute fast centroid
            sample_texts = texts[:25]
            embeddings = self.embedding_model.embed_documents(sample_texts)
            centroid = np.mean(embeddings, axis=0)
            norm = np.linalg.norm(centroid)
            if norm > 0:
                centroid = centroid / norm
            self.module_centroids[src] = centroid

    def get_routing_boosts(self, query: str) -> Dict[str, float]:
        """
        Compute cosine similarity between query embedding and each module centroid.
        Returns a dict mapping source filename to routing boost float.
        """
        if not self.enabled or not self.module_centroids or not self.embedding_model:
            return {}

        query_emb = np.array(self.embedding_model.embed_query(query))
        q_norm = np.linalg.norm(query_emb)
        if q_norm > 0:
            query_emb = query_emb / q_norm

        boosts: Dict[str, float] = {}
        for src, centroid in self.module_centroids.items():
            sim = float(np.dot(query_emb, centroid))
            # Only positive alignment contributes to boost
            boosts[src] = max(0.0, sim) * self.boost_weight

        return boosts
