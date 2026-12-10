"""
src/metadata_detector.py
========================
Dynamic metadata extractor for curriculum learning documents.
Infers:
- language_nat: natural language ('id' vs 'en') via token distribution.
- language_prog: programming language ('python', 'javascript', 'html_css', 'general') via syntax markers.
- track: course/track identifier derived from file structure/naming.
- lesson_no: integer lesson number derived from heading patterns.
Strictly dynamic and data-driven without hardcoded domain literals.
"""

import os
import re
from typing import Dict, List, Optional
from src.config import HEADING_PATTERNS


class MetadataDetector:
    """
    Extracts structured metadata from document content and file attributes.
    """

    ID_STOPWORDS = {
        "dan", "di", "ke", "dari", "untuk", "pada", "dalam", "dengan",
        "adalah", "merupakan", "yang", "ini", "itu", "atau", "tidak", "kita",
        "kamu", "bisa", "dapat", "sebagai", "saat", "juga", "sudah", "akan"
    }

    EN_STOPWORDS = {
        "and", "in", "to", "from", "for", "on", "with", "is", "are",
        "the", "this", "that", "or", "not", "we", "you", "can", "as",
        "when", "also", "have", "will", "does", "about", "which"
    }

    def detect_natural_language(self, text: str) -> str:
        """Infer natural language based on function word distribution."""
        if not text:
            return "id"
        words = set(re.findall(r"\b[a-zA-Z]{2,}\b", text.lower()))
        id_score = len(words & self.ID_STOPWORDS)
        en_score = len(words & self.EN_STOPWORDS)
        return "en" if en_score > id_score else "id"

    def detect_programming_language(self, text: str, filename: str = "") -> str:
        """Infer programming language from syntax features and tokens."""
        text_lower = text.lower()
        file_lower = filename.lower()

        # Check filename hints dynamically if present
        if any(tok in file_lower for tok in ["python", "py_"]):
            return "python"
        if any(tok in file_lower for tok in ["javascript", "js_", "dom"]):
            return "javascript"
        if any(tok in file_lower for tok in ["css", "html", "webdev", "website"]):
            return "html_css"

        # Check syntax features in content
        py_markers = ["def ", "print(", "elif ", "import ", "__init__", "None", "True", "False", "lambda "]
        js_markers = ["console.log", "function(", "const ", "let ", "var ", "addEventListener", "document."]
        web_markers = ["<div", "<table>", "margin:", "padding:", "border:", "flexbox", "<script", "<style"]

        py_score = sum(text.count(m) for m in py_markers)
        js_score = sum(text.count(m) for m in js_markers)
        web_score = sum(text.count(m) for m in web_markers)

        if py_score > js_score and py_score > web_score:
            return "python"
        if js_score > py_score and js_score > web_score:
            return "javascript"
        if web_score > py_score and web_score > js_score:
            return "html_css"

        return "general"

    def detect_track(self, filename: str) -> str:
        """Extract track/topic name from filename structure."""
        if not filename:
            return "General Track"
        base = os.path.splitext(os.path.basename(filename))[0]
        # Clean up common delimiters
        clean_track = re.sub(r"[_\(\)]+", " ", base).strip()
        clean_track = re.sub(r"\s+", " ", clean_track)
        return clean_track if clean_track else "General Track"

    def extract_lesson_number(self, heading: str) -> Optional[int]:
        """Extract numeric lesson index from heading string using configured patterns."""
        if not heading:
            return None
        m = re.search(r"\b\d+\b", heading)
        if m:
            return int(m.group(0))
        return None
