"""
src/chunk_type_classifier.py
============================
Structural classifier for chunk content types:
- concept: theoretical definitions, conceptual explanations, architectural models.
- example: concrete code demonstrations, input/output walkthroughs.
- exercise: fill-in-the-blanks, practice questions, worksheets.
- ui_instruction: procedural step-by-step UI actions (e.g., Click, Sign up, Open URL).

Strictly structural. Driven by config.yaml with zero hardcoded curriculum strings.
"""

import re
from typing import Dict, List, Optional
from src.config import IMPERATIVE_VERBS, EXERCISE_MARKERS


class ChunkTypeClassifier:
    """
    Classifies content chunks into structural types using lexical and typographical features.
    """

    TYPES = ["concept", "example", "exercise", "ui_instruction"]

    def __init__(
        self,
        imperative_verbs: Optional[Dict[str, List[str]]] = None,
        exercise_markers: Optional[List[str]] = None,
    ):
        self.imperative_verbs = imperative_verbs or IMPERATIVE_VERBS
        self.exercise_markers = exercise_markers or EXERCISE_MARKERS

        # Build flat set of imperative verbs
        self._all_imperatives = set()
        for lang_verbs in self.imperative_verbs.values():
            for v in lang_verbs:
                self._all_imperatives.add(v.lower().strip())

    def extract_features(self, text: str) -> Dict[str, float]:
        """Extract structural features from text."""
        if not text:
            return {
                "length": 0,
                "underscore_ratio": 0.0,
                "question_count": 0,
                "imperative_count": 0,
                "numbered_steps": 0,
                "exercise_marker_count": 0,
                "code_density": 0.0,
                "theory_copula_count": 0,
            }

        text_lower = text.lower()
        length = len(text)
        words = re.findall(r"\b[a-zA-Z0-9_-]+\b", text_lower)
        total_words = max(len(words), 1)

        # 1. Underscore ratio (fill-in-the-blank blanks)
        underscore_count = text.count("_")
        underscore_ratio = underscore_count / max(length, 1)

        # 2. Question count
        question_count = text.count("?")

        # 3. Imperative verbs count
        imperative_count = sum(1 for w in words if w in self._all_imperatives)

        # 4. Numbered steps (e.g. "1. Buka link...", "2. Click...")
        numbered_steps = len(re.findall(r"(?:^|\n)\s*\d+[\.\)]\s+", text))

        # 5. Exercise markers
        exercise_marker_count = sum(1 for em in self.exercise_markers if em in text_lower)

        # 6. Code density indicators
        code_syntax_chars = sum(text.count(c) for c in ["{", "}", ";", "<", ">", "(", ")", "[", "]", "=", ":", "+", "->"])
        code_keywords = ["def ", "class ", "import ", "from ", "print(", "function", "let ", "const ", "var ", "for ", "while ", "return ", "console.log"]
        code_keyword_count = sum(1 for ck in code_keywords if ck in text_lower)
        has_indented_code = bool(re.search(r"\n\s{4,}\S+", text))
        has_example_prefix = bool(re.search(r"\b(?:contoh|example|syntax|syntax!|codes)\b", text_lower))

        # 7. Theory copula indicators across ID and EN
        theory_copulas = [
            "adalah", "merupakan", "yaitu", "berfungsi", "digunakan untuk",
            "is a", "is an", "refers to", "defined as", "used for", "means"
        ]
        theory_copula_count = sum(1 for tc in theory_copulas if f" {tc} " in f" {text_lower} ")


        return {
            "length": length,
            "total_words": total_words,
            "underscore_ratio": underscore_ratio,
            "question_count": question_count,
            "imperative_count": imperative_count,
            "numbered_steps": numbered_steps,
            "exercise_marker_count": exercise_marker_count,
            "code_density": (code_syntax_chars + code_keyword_count * 3) / total_words,
            "has_indented_code": has_indented_code,
            "has_example_prefix": has_example_prefix,
            "theory_copula_count": theory_copula_count,
        }

    def classify(self, text: str) -> str:
        """Classify chunk text into one of the 4 structural types."""
        if not text or not text.strip():
            return "concept"

        feats = self.extract_features(text)

        # 1. Exercise: worksheets, fill-in-the-blank, explicit quiz markers, multi-questions
        if feats["underscore_ratio"] >= 0.025:
            return "exercise"
        if feats["exercise_marker_count"] >= 1 and (feats["question_count"] >= 1 or feats["underscore_ratio"] > 0.01):
            return "exercise"
        if feats["question_count"] >= 3:
            return "exercise"
        if feats["question_count"] >= 2 and (feats["numbered_steps"] >= 2 or feats["exercise_marker_count"] >= 1):
            return "exercise"

        # 2. UI Instruction: sequential numbered steps with action verbs (e.g., Click, Buka, Sign up)
        if feats["numbered_steps"] >= 2 and feats["imperative_count"] >= 2:
            return "ui_instruction"
        if feats["numbered_steps"] >= 3:
            return "ui_instruction"

        # 3. Example: code snippets, practical demos
        if feats["has_example_prefix"] and (feats["code_density"] >= 0.20 or feats["has_indented_code"]):
            return "example"
        if feats["code_density"] >= 0.40 and feats["theory_copula_count"] <= 1:
            return "example"
        if feats["has_indented_code"] and feats["code_density"] >= 0.25 and feats["theory_copula_count"] == 0:
            return "example"

        # 4. Concept (default theory / concept)
        return "concept"
