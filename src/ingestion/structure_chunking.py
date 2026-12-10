"""
src/structure_chunking.py
=========================
Structure-aware chunking for programming theory and concepts.
Features:
1. One chunk = one coherent concept / slide topic.
2. Merges small fragments (< min_words) under the same structural section.
3. Prepends contextual header "{track} > {lesson} > {section}" to embedded page_content.
4. Enriches metadata with track, language_prog, language_nat, lesson_no, page,
   chunk_type, and parent_section.
Strictly zero curriculum hardcoding.
"""

import re
from typing import Dict, List, Optional
from src.config import (
    CHUNK_MIN_WORDS,
    CHUNK_TARGET_WORDS,
    CHUNK_MAX_WORDS,
    CONTEXT_HEADER_TEMPLATE,
)
from src.ingestion.chunk_type_classifier import ChunkTypeClassifier
from src.ingestion.metadata_detector import MetadataDetector


class StructureChunking:
    """
    Creates rich, context-enriched knowledge chunks from structured document blocks.
    """

    def __init__(
        self,
        min_words: int = CHUNK_MIN_WORDS,
        target_words: int = CHUNK_TARGET_WORDS,
        max_words: int = CHUNK_MAX_WORDS,
        header_template: str = CONTEXT_HEADER_TEMPLATE,
    ):
        self.min_words = min_words
        self.target_words = target_words
        self.max_words = max_words
        self.header_template = header_template
        self.classifier = ChunkTypeClassifier()
        self.meta_detector = MetadataDetector()

    def chunk(self, structured_blocks: List[Dict]) -> List[Dict]:
        """
        Groups blocks into coherent chunks of at least min_words,
        merging small contiguous blocks within the same lesson & section.
        """
        if not structured_blocks:
            return []

        # 1. First pass: Merge tiny contiguous blocks under identical lesson/section
        merged_blocks = self._merge_small_blocks(structured_blocks)

        # 2. Second pass: Construct enriched chunk objects
        chunks = []
        for idx, block in enumerate(merged_blocks, start=1):
            content = block.get("content", "").strip()
            if not content:
                continue

            lesson = block.get("lesson") or "General Lesson"
            section = block.get("section") or "General Section"
            source_file = block.get("source", "")
            page = block.get("page", 1)

            # Metadata inference
            lang_nat = self.meta_detector.detect_natural_language(content)
            lang_prog = self.meta_detector.detect_programming_language(content, source_file)
            track = self.meta_detector.detect_track(source_file)
            lesson_no = self.meta_detector.extract_lesson_number(lesson)
            chunk_type = self.classifier.classify(content)

            # Contextual header: "Track > Lesson > Section"
            header = self.header_template.format(
                track=track,
                lesson=lesson,
                section=section,
            )
            enriched_page_content = f"{header}\n\n{content}"

            chunks.append({
                "chunk_id": f"chk_{idx:04d}",
                "content": content,
                "page_content": enriched_page_content,
                "metadata": {
                    "source": source_file,
                    "page": int(page) if page is not None else 1,
                    "lesson": lesson,
                    "section": section,
                    "parent_section": section if section != "General Section" else lesson,
                    "track": track,
                    "language_prog": lang_prog,
                    "language_nat": lang_nat,
                    "lesson_no": lesson_no if lesson_no is not None else 0,
                    "chunk_type": chunk_type,
                    "word_count": len(content.split()),
                },
            })

        return chunks

    def _merge_small_blocks(self, blocks: List[Dict]) -> List[Dict]:
        """
        Merge small contiguous blocks (< min_words) with the preceding or following
        block under the same lesson and section to maintain conceptual completeness.
        """
        if not blocks:
            return []

        merged = []
        buffer_block = None

        for b in blocks:
            c = b.get("content", "").strip()
            if not c:
                continue

            words = len(c.split())

            if buffer_block is None:
                if words < self.min_words:
                    buffer_block = dict(b)
                else:
                    merged.append(dict(b))
            else:
                # Check if buffer belongs to the same lesson & section
                same_lesson = (buffer_block.get("lesson") == b.get("lesson")) and bool(b.get("lesson"))
                same_source = buffer_block.get("source") == b.get("source")
                same_page = buffer_block.get("page") == b.get("page")

                if same_source and same_page and same_lesson:
                    # Combine buffer and current block
                    buffer_block["content"] = buffer_block["content"] + "\n\n" + c
                    if len(buffer_block["content"].split()) >= self.min_words:
                        merged.append(buffer_block)
                        buffer_block = None
                else:
                    # Flush buffer if substantive or merge with previous block under same lesson
                    if len(buffer_block["content"].split()) >= 8 or not merged or buffer_block.get("lesson") != merged[-1].get("lesson"):
                        merged.append(buffer_block)
                    elif merged and buffer_block.get("source") == merged[-1].get("source") and buffer_block.get("lesson") == merged[-1].get("lesson"):
                        merged[-1]["content"] = merged[-1]["content"] + "\n\n" + buffer_block["content"]
                    else:
                        merged.append(buffer_block)

                    if words < self.min_words:
                        buffer_block = dict(b)
                    else:
                        merged.append(dict(b))
                        buffer_block = None

        if buffer_block is not None:
            if len(buffer_block["content"].split()) >= 8 or not merged or buffer_block.get("lesson") != merged[-1].get("lesson"):
                merged.append(buffer_block)
            elif merged and buffer_block.get("source") == merged[-1].get("source") and buffer_block.get("lesson") == merged[-1].get("lesson"):
                merged[-1]["content"] = merged[-1]["content"] + "\n\n" + buffer_block["content"]
            else:
                merged.append(buffer_block)

        return merged
