"""
src
===
CONCEPTA - Core Package Root.
Modularized into:
- src.ingestion
- src.storage
- src.retrieval
- src.generation
- src.validation
"""

from src.rag_pipeline import RAGPipeline
from src.config import get_config

__all__ = ["RAGPipeline", "get_config"]
