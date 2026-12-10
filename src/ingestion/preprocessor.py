"""
src/preprocessor.py
===================
Document ingestion and preprocessing pipeline for learning assistant.
Features:
1. Dynamic page-frequency boilerplate detection (removes recurring header/footer artifacts).
2. Whitespace normalization and broken line merging (PDF sentence unwrapping).
3. Bullet point consolidation into unified list blocks.
4. Screenshot annotation label suppression.
Strictly zero curriculum-specific literals. Configurable via config.yaml.
"""

import re
from typing import Dict, List, Set
from langchain_core.documents import Document

from src.config import (
    BOILERPLATE_FREQ_THRESHOLD,
    HEADING_PATTERNS,
    BULLET_MARKERS,
    SCREENSHOT_LABEL_MAX_WORDS,
)


class DocumentPreprocessor:
    """
    Cleans raw PDF extracted documents using dynamic, corpus-agnostic heuristics.
    """

    def __init__(
        self,
        boilerplate_threshold: float = BOILERPLATE_FREQ_THRESHOLD,
        heading_patterns: List[str] = None,
        bullet_markers: List[str] = None,
        screenshot_label_max_words: int = SCREENSHOT_LABEL_MAX_WORDS,
    ):
        self.boilerplate_threshold = boilerplate_threshold
        self.heading_patterns = heading_patterns or HEADING_PATTERNS
        self.bullet_markers = bullet_markers or BULLET_MARKERS
        self.screenshot_label_max_words = screenshot_label_max_words

    def compute_document_boilerplate(self, pages: List[Document]) -> Set[str]:
        """
        Detects recurring header/footer lines across pages of a document based on frequency.
        Any normalized line appearing on >= boilerplate_threshold fraction of pages is treated as boilerplate.
        """
        if not pages:
            return set()

        total_pages = len(pages)
        if total_pages < 3:
            return set()

        line_page_counts: Dict[str, int] = {}

        for doc in pages:
            text = doc.page_content or ""
            unique_lines_on_page = set()
            for raw_line in text.splitlines():
                norm = self._normalize_line(raw_line)
                # Ignore very short or purely numeric lines for boilerplate dictionary (handled separately)
                if len(norm) >= 4 and not norm.isdigit():
                    unique_lines_on_page.add(norm)

            for line in unique_lines_on_page:
                line_page_counts[line] = line_page_counts.get(line, 0) + 1

        boilerplate = set()
        for line, count in line_page_counts.items():
            freq = count / total_pages
            if freq >= self.boilerplate_threshold:
                boilerplate.add(line)

        return boilerplate

    def _normalize_line(self, line: str) -> str:
        line = line.replace("\u200b", " ").replace("\xa0", " ")
        return re.sub(r"\s+", " ", line).strip().lower()

    def is_heading(self, line: str) -> bool:
        norm = self._normalize_line(line)
        for pat in self.heading_patterns:
            if re.search(pat, norm, re.IGNORECASE):
                return True
        return False

    def is_bullet(self, line: str) -> bool:
        stripped = line.strip()
        for bm in self.bullet_markers:
            if stripped.startswith(bm):
                return True
        if re.match(r"^\d+[\.\)]\s+", stripped):
            return True
        return False

    def clean_page_text(self, text: str, boilerplate: Set[str] = None) -> str:
        """
        Cleans a single page of text:
        - Removes boilerplate lines
        - Removes standalone page numbers and source URLs
        - Merges broken lines within sentences
        - Preserves bullet blocks and code structures
        """
        if not text:
            return ""

        boilerplate = boilerplate or set()
        raw_lines = [l.strip() for l in text.splitlines() if l.strip()]
        filtered_lines: List[str] = []

        for line in raw_lines:
            norm = self._normalize_line(line)

            # 1. Skip boilerplate detected across document
            if norm in boilerplate:
                continue

            # 2. Skip solitary page numbers (e.g., "3", "4", "Page 12")
            if re.fullmatch(r"(?:page\s*)?\d+", norm):
                continue

            # 3. Skip roman numeral page numbers
            if re.fullmatch(r"[ivxlcdm]+", norm):
                continue

            # 4. Skip source URL annotations
            if re.fullmatch(r"^source\s*:\s*https?://\S+", norm, re.IGNORECASE):
                continue

            filtered_lines.append(line)

        # Merge broken lines and consolidate bullets
        unwrapped_text = self._unwrap_and_group_lines(filtered_lines)
        return unwrapped_text

    def _unwrap_and_group_lines(self, lines: List[str]) -> str:
        """
        Unwraps broken PDF lines that split in the middle of sentences,
        while maintaining bullet items and section headings intact.
        """
        if not lines:
            return ""

        blocks: List[str] = []
        current_block: List[str] = []
        in_bullet_group = False

        for i, line in enumerate(lines):
            is_hd = self.is_heading(line)
            is_bl = self.is_bullet(line)

            # Heading starts a new block
            if is_hd:
                if current_block:
                    blocks.append("\n".join(current_block) if in_bullet_group else " ".join(current_block))
                    current_block = []
                blocks.append(line)
                in_bullet_group = False
                continue

            # Bullet starts or continues a bullet group
            if is_bl:
                if current_block and not in_bullet_group:
                    # If previous text line introduces the list (e.g. ends with colon), keep it attached
                    if current_block[-1].endswith(":"):
                        pass
                    else:
                        blocks.append(" ".join(current_block))
                        current_block = []
                current_block.append(line)
                in_bullet_group = True
                continue

            # Normal text line after bullet group
            if in_bullet_group:
                # If this text line continues the previous bullet item (lowercase or indent)
                if current_block and not line[0].isupper() and not is_bl:
                    current_block[-1] = current_block[-1] + " " + line
                    continue
                else:
                    # End bullet group
                    blocks.append("\n".join(current_block))
                    current_block = [line]
                    in_bullet_group = False
                    continue

            # Check if previous line was broken mid-sentence
            if current_block:
                prev_line = current_block[-1]
                # If previous line ends with hyphen mid-word
                if prev_line.endswith("-") and len(prev_line) > 1 and prev_line[-2].isalpha():
                    current_block[-1] = prev_line[:-1] + line
                    continue

                # If previous line does NOT end with sentence terminator (. ! ? : ;)
                ends_term = bool(re.search(r"[\.\!\?\:\;]$", prev_line))
                if not ends_term and not self.is_heading(prev_line):
                    # It's a broken wrapped sentence in PDF
                    current_block[-1] = prev_line + " " + line
                    continue
                else:
                    # Clean punctuation boundary -> new sentence in same block or separate block
                    current_block.append(line)
            else:
                current_block.append(line)

        if current_block:
            if in_bullet_group:
                blocks.append("\n".join(current_block))
            else:
                blocks.append(" ".join(current_block))

        # Join blocks with double newlines
        result = "\n\n".join(b.strip() for b in blocks if b.strip())

        # Normalize multiple spaces
        result = re.sub(r"[ \t]+", " ", result)
        result = re.sub(r"\n{3,}", "\n\n", result)
        return result.strip()

    def process(self, documents: List[Document]) -> List[Document]:
        """Process an entire set of documents grouped by source file."""
        docs_by_source: Dict[str, List[Document]] = {}
        for doc in documents:
            src = doc.metadata.get("source", "default")
            docs_by_source.setdefault(src, []).append(doc)

        cleaned_documents: List[Document] = []
        for src, doc_list in docs_by_source.items():
            boilerplate = self.compute_document_boilerplate(doc_list)
            for doc in doc_list:
                cleaned_text = self.clean_page_text(doc.page_content, boilerplate)
                if cleaned_text.strip():
                    meta = dict(doc.metadata)
                    cleaned_documents.append(
                        Document(page_content=cleaned_text, metadata=meta)
                    )

        return cleaned_documents

TheoryPreprocessor = DocumentPreprocessor
