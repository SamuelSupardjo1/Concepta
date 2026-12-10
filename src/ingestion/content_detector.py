import re
from enum import Enum
from src.ingestion.heuristic_manager import HeuristicManager
from src.config import HEADING_PATTERNS

class ContentType(str, Enum):
    THEORY = "theory"
    CODE = "code"
    ACTIVITY = "activity"
    QUESTION = "question"
    NOISE = "noise"
    STRUCTURE = "structure"

class ContentDetector:
    """
    Classify segmented document blocks into content categories using dynamic rules.
    """
    def __init__(self, heuristic_manager: HeuristicManager = None):
        self.hm = heuristic_manager or HeuristicManager()

    def classify(self, text: str) -> ContentType:
        if not text or not text.strip():
            return ContentType.NOISE
        text = text.strip()

        if self.is_noise(text):
            return ContentType.NOISE
        if self.is_code(text):
            return ContentType.CODE
        if self.is_question(text):
            return ContentType.QUESTION
        if self.is_activity(text):
            return ContentType.ACTIVITY
        if self.is_structure(text):
            return ContentType.STRUCTURE

        return ContentType.THEORY

    def is_noise(self, text: str) -> bool:
        normalized = self.normalize(text)
        if normalized in self.hm.noise_exact:
            return True
        if normalized in self.hm.code_markers:
            return True
        if re.fullmatch(r"\d+", normalized):
            return True
        if re.fullmatch(r"[ivxlcdm]+", normalized):
            return True
        for pattern in self.hm.noise_patterns:
            if re.match(pattern, normalized, re.IGNORECASE):
                return True
        return False

    def is_code(self, text: str) -> bool:
        normalized = self.normalize(text)
        
        # If the text contains theory/explanation indicators, treat as THEORY not CODE
        # This prevents English definition sentences like "HTML is a standard markup language"
        # from being discarded because they happen to contain an HTML tag example.
        if any(re.search(pat, normalized) for pat in self.hm.explanation_indicators):
            return False

        # HTML/XML tags — only classify as code if the text is predominantly structural
        # (not a sentence that merely mentions a tag as an example)
        if re.search(r"<\s*/?\s*[a-zA-Z][^>]*>", text):
            # If the surrounding text looks like a sentence (has many words), it is theory
            word_count = len(text.split())
            tag_count = len(re.findall(r"<\s*/?\s*[a-zA-Z][^>]*>", text))
            # Ratio of tags to words: if predominantly tags → code, otherwise theory
            if tag_count / max(word_count, 1) < 0.4:
                return False
            return True
            
        if re.search(r"[.#]?[a-zA-Z][\w-]*\s*\{[^}]*\}", text, re.DOTALL):
            return True
            
        keywords_pattern = r"\b(" + "|".join(self.hm.programming_keywords) + r")\b"
        if re.search(keywords_pattern, normalized):
            return True
            
        if ("{" in text and "}" in text) or (";" in text and len(text.split()) < 80):
            return True
        return False

    def is_question(self, text: str) -> bool:
        normalized = self.normalize(text)
        if normalized in self.hm.question_markers:
            return True
        # If it ends with question mark and is not too long, or explicitly matches question commands
        if normalized.endswith("?"):
            return True
        return False

    def is_activity(self, text: str) -> bool:
        normalized = self.normalize(text)
        if normalized in self.hm.activity_markers:
            return True
        if re.search(r"\b(yuk|ayo)\s+(kita\s+)?coba\b", normalized):
            return True
            
        activity_patterns = [
            r"^buatlah\b", r"^buat\s", r"^tambahkan\b", r"^carilah\b", r"^cari\s",
            r"^buka\s", r"^kerjakan\b", r"^gunakan\b", r"^lakukan\b",
            r"^create\s", r"^create\b", r"^add\s", r"^find\s", r"^open\s",
            r"^make\s", r"^write\s", r"^build\s", r"^use\s", r"^complete\s"
        ]
        for pattern in activity_patterns:
            if re.search(pattern, normalized):
                return True
                
        if re.match(r"^\d+[\.\)]\s+", normalized):
            instruction_words = [
                "buat", "tambahkan", "carilah", "cari", "buka", "gunakan", "kerjakan", "lakukan",
                "create", "add", "find", "open", "make", "write", "build", "use", "complete"
            ]
            if any(word in normalized for word in instruction_words):
                return True
        return False

    def is_structure(self, text: str) -> bool:
        normalized = self.normalize(text)
        if any(re.search(pat, normalized, re.IGNORECASE) for pat in HEADING_PATTERNS):
            return True
        if normalized in self.hm.structure_markers:
            return True
            
        words = normalized.split()
        if not (1 <= len(words) <= 8):
            return False
            
        if normalized.endswith(".") or normalized.endswith("?") or normalized.endswith("!") or normalized.endswith(":"):
            return False
            
        if normalized.startswith("source") or normalized.startswith("http") or normalized.startswith("www."):
            return False
        if normalized == "table of contents":
            return False
        return True

    def normalize(self, text: str) -> str:
        text = text.replace("\u200b", " ").replace("\xa0", " ")
        return re.sub(r"\s+", " ", text).strip().lower()

class ClassifiedBlock:
    def __init__(self, content: str, content_type: ContentType):
        self.content = content
        self.content_type = content_type

    def __repr__(self) -> str:
        return f"ClassifiedBlock(type={self.content_type.value}, content={self.content[:50]!r})"
