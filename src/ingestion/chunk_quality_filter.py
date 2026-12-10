"""
src/chunk_quality_filter.py
===========================
Quality filter for knowledge chunks.
Removes fragments that do not contain substantive learning material using
structural, length, and typographical checks. Strictly zero curriculum hardcoding.
"""

import re
from typing import List, Dict


class ChunkQualityFilter:
    """
    Quality filter for knowledge chunks based on information density and structure.
    """

    def __init__(self, min_words: int = 15):
        self.min_words = min_words

    def filter(self, chunks: List[Dict]) -> List[Dict]:
        clean_chunks = []
        for chunk in chunks:
            content = chunk.get("content", "").strip()
            if not content:
                continue
            if self.is_low_quality(content):
                continue
            clean_chunks.append(chunk)
        return clean_chunks

    def is_low_quality(self, content: str) -> bool:
        normalized = self.normalize(content)

        # 1. Empty content
        if not normalized:
            return True

        # 2. Too short to be a valid educational concept (fewer than min_words)
        words = normalized.split()
        if len(words) < self.min_words:
            return True

        # 3. Purely numeric or pagination artifacts
        if re.fullmatch(r"[\d\s\.\-\(\)]+", normalized):
            return True

        # 4. Solitary numbers with fragments
        if re.fullmatch(r"(?:\d+[\.\)]?\s*)+", normalized):
            return True

        # 5. URL-only or source-only content
        if re.fullmatch(r"(?:https?://\S+|www\.\S+)", normalized):
            return True
        if normalized.startswith("source:"):
            return True

        # 6. Conversational filler and non-educational motivational slogans
        filler_patterns = [
            r"^(?:kamu\s+)?bisa\s+bebas\s+berkreasi(?:\s+ya)?\s*!*$",
            r"^(?:selamat\s+(?:mencoba|belajar|mengerjakan))(?:\s+ya)?\s*!*$",
            r"^(?:good\s+luck|happy\s+coding|have\s+fun)\s*!*$",
            r"^(?:terima\s+kasih|thank\s+you)\s*!*$",
            r"^sampai\s+jumpa\s+(?:di|pada)?\s*(?:pertemuan|sesi|kelas)\s+berikutnya\s*!*$",
        ]
        for fp in filler_patterns:
            if re.search(fp, normalized):
                return True

        return False

    def normalize(self, text: str) -> str:
        text = text.replace("\u200b", " ").replace("\xa0", " ")
        return re.sub(r"\s+", " ", text).strip().lower()
