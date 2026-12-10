"""
src/reranker.py
===============
Cross-encoder / late-interaction token alignment reranker.
Reranks top-N retrieval candidates (e.g., top-20 -> top-5) using fine-grained
token interaction and cross-encoding.
Strictly zero curriculum hardcoding.
"""

from typing import List, Optional, Tuple
import torch
import torch.nn.functional as F
from langchain_core.documents import Document
from transformers import AutoTokenizer, AutoModel

from src.config import RERANKER_MODEL_NAME, RERANKER_DEVICE, EMBEDDING_MODEL_NAME


class CrossEncoderReranker:
    """
    Reranks candidate documents using deep token-level cross-interaction.
    Loaded as a cached singleton at startup.
    """

    _instance = None

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super(CrossEncoderReranker, cls).__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(
        self,
        model_name: str = RERANKER_MODEL_NAME,
        device: str = RERANKER_DEVICE,
    ):
        if self._initialized:
            return

        self.model_name = model_name
        self.device = device
        self._cross_encoder = None
        self._tokenizer = None
        self._transformer = None

        # 1. Attempt loading standard sentence-transformers CrossEncoder if cached locally
        try:
            if self.model_name:  # empty name in config = use MaxSim scorer below
                from sentence_transformers import CrossEncoder
                self._cross_encoder = CrossEncoder(self.model_name, device=self.device, local_files_only=True)
        except Exception:
            self._cross_encoder = None

        # 2. Local token-interaction cross-aligner (ColBERT MaxSim) using cached HuggingFace model
        if self._cross_encoder is None:
            try:
                base_name = EMBEDDING_MODEL_NAME
                self._tokenizer = AutoTokenizer.from_pretrained(base_name, local_files_only=True)
                self._transformer = AutoModel.from_pretrained(base_name, local_files_only=True)
                self._transformer.to(self.device)
                self._transformer.eval()
            except Exception as e:
                print(f"[Reranker] Warning: could not load local cross aligner ({e}).")

        self._initialized = True

    def score_pairs(self, query: str, texts: List[str]) -> List[float]:
        """Compute reranking scores for a query against a list of candidate texts."""
        if not texts:
            return []

        # Use CrossEncoder if available
        if self._cross_encoder is not None:
            try:
                pairs = [(query, t) for t in texts]
                # predict() already applies the model's activation (Sigmoid for 1-label rerankers)
                return [float(s) for s in self._cross_encoder.predict(pairs)]
            except Exception:
                pass

        # Use Token-Interaction Cross-Aligner (ColBERT-style MaxSim)
        if self._transformer is not None and self._tokenizer is not None:
            inputs_q =self._tokenizer(f"query: {query}", return_tensors="pt", truncation=True, max_length=128)
            inputs_q = {k: v.to(self.device) for k, v in inputs_q.items()}
            with torch.no_grad():
                out_q = self._transformer(**inputs_q).last_hidden_state
                out_q = F.normalize(out_q, p=2, dim=-1)

            # All passages in one padded batch; pad positions are masked out of the max so scores match per-passage scoring
            inputs_d = self._tokenizer([f"passage: {t[:600]}" for t in texts], return_tensors="pt",
                                       truncation=True, max_length=256, padding=True)
            inputs_d = {k: v.to(self.device) for k, v in inputs_d.items()}
            with torch.no_grad():
                out_d = self._transformer(**inputs_d).last_hidden_state
                out_d = F.normalize(out_d, p=2, dim=-1)

            sim_matrix = torch.matmul(out_q, out_d.transpose(1, 2))  # (n_docs, q_len, d_len)
            sim_matrix = sim_matrix.masked_fill(inputs_d["attention_mask"][:, None, :] == 0, float("-inf"))
            # Maximum similarity per query token, averaged across query tokens
            scores = sim_matrix.max(dim=2).values.mean(dim=1).tolist()

            return scores

        # Fallback length/keyword alignment
        return [0.5] * len(texts)

    def rerank(
        self,
        query: str,
        documents: List[Document],
        top_n: int = 5,
    ) -> List[Tuple[Document, float]]:
        """
        Reranks a list of candidate documents and returns top_n (doc, score) pairs.
        """
        if not documents:
            return []

        texts = [d.page_content for d in documents]
        scores = self.score_pairs(query, texts)

        scored_docs = list(zip(documents, scores))
        scored_docs.sort(key=lambda x: x[1], reverse=True)

        # Attach reranker_score to metadata
        result = []
        for doc, score in scored_docs[:top_n]:
            doc.metadata["reranker_score"] = round(float(score), 4)
            result.append((doc, float(score)))

        return result
