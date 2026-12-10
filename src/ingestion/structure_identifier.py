"""
src/structure_identifier.py
===========================
Identifies structural context (lesson heading and section) from extracted blocks.
Uses configurable heading patterns from config.py without hardcoded domain literals.
"""

import re
from typing import List, Dict, Optional
from src.config import HEADING_PATTERNS


class StructureIdentifier:
    """
    Tracks structural hierarchy (current lesson and section) across documents.
    """

    def __init__(self, heading_patterns: Optional[List[str]] = None):
        self.heading_patterns = heading_patterns or HEADING_PATTERNS
        self.current_lesson = None
        self.current_section = None

    def identify(self, extracted_blocks: List[Dict]) -> List[Dict]:
        results = []

        for block in extracted_blocks:
            content = block.get("content", "")
            content_type = block.get("content_type", "")

            if content_type != "structure":
                if embedded_lesson := self._find_embedded_lesson(content):
                    self.current_lesson = embedded_lesson
                    self.current_section = None

                results.append({
                    "content": content,
                    "content_type": content_type,
                    "lesson": self.current_lesson,
                    "section": self.current_section,
                })
                continue

            # Lesson heading
            if self._is_lesson_heading(content):
                self.current_lesson = content
                self.current_section = None
                continue

            # Other structure = section
            self.current_section = content

        return results

    def _find_embedded_lesson(self, text: str) -> Optional[str]:
        for line in text.splitlines():
            normalized = line.strip()
            if self._is_lesson_heading(normalized):
                return normalized
        return None

    def _is_lesson_heading(self, text: str) -> bool:
        normalized = text.strip().lower()
        for pat in self.heading_patterns:
            if re.search(pat, normalized, re.IGNORECASE):
                return True
        return False
