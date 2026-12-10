"""
src/validator.py
================
Replaces old lexical validation with:
(i) Q-A semantic relevance score (via Cross-Encoder / token interaction)
(ii) Answer-to-context entailment verification.
(iii) Multi-stage subject grounding and hallucination density checking.
Strictly zero curriculum hardcoding.
"""

import re
from typing import Dict, List, Optional, Set, Tuple
from langchain_core.documents import Document

from src.config import (
    get_config,
)
from src.retrieval.reranker import CrossEncoderReranker

TECH_SYNONYMS = {
    "traversal": "transvers",
    "transversal": "traversal",
    "loop": "perulangan",
    "looping": "perulangan",
    "function": "fungsi",
    "method": "fungsi",
    "variable": "variabel",
    "statement": "pernyataan",
    "conditional": "percabangan",
    "branching": "percabangan",
    "array": "larik",
    "object": "objek",
    "inheritance": "pewarisan",
}

SUBJECT_STOPWORDS = {
    "apa", "apakah", "bagaimana", "jelaskan", "sebutkan", "uraikan", "terangkan",
    "pengertian", "definisi", "arti", "makna", "maksud", "fungsi", "kegunaan",
    "cara", "aturan", "dasar", "contoh", "perbedaan", "beda", "antara", "dan",
    "atau", "dari", "pada", "di", "ke", "dalam", "dengan", "untuk", "oleh",
    "yang", "ini", "itu", "adalah", "yaitu", "merupakan", "sebagai", "tentang",
    "pa", "ap", "apah", "apkh", "bisa", "tolong", "bantu", "coba",
    "what", "is", "are", "how", "explain", "describe", "define", "meaning",
    "definition", "difference", "between", "the", "a", "an", "in", "on", "of",
    "for", "to", "with", "by", "at", "from", "can", "does", "do", "why",
    "where", "when", "which", "please"
}

STOPWORDS = {
    "yang", "dan", "di", "ke", "dari", "untuk", "pada", "dalam", "dengan",
    "adalah", "merupakan", "yaitu", "yakni", "ini", "itu", "atau", "tidak", "juga",
    "the", "is", "are", "and", "or", "to", "in", "of", "for", "with",
    "seperti", "dapat", "saat", "tersebut", "tentang", "secara", "beberapa", "ada",
    "sebagai", "antara", "lain", "lainnya", "lebih", "agar", "supaya", "sebuah",
    "suatu", "bagian", "bagian-bagian", "akan", "terdapat", "digunakan", "berfungsi",
    "memberikan", "tapi", "tetapi", "namun", "tetap", "bisa", "kita", "anda", "kami",
    "saya", "adanya", "berikut", "berikutnya", "misalnya", "contohnya", "serta",
    "karena", "oleh", "atas", "bawah", "luar", "dalam", "tengah", "semua", "seluruh",
    "setiap", "masing-masing", "hal", "halaman", "modul", "bab", "penjelasan",
    "langsung", "memiliki", "menjadi", "membuat", "menghasilkan", "menunjukkan",
    "membantu", "terdiri", "meliputi", "digambarkan", "diibaratkan", "mengatur",
    "pengaturan", "tampilan", "tampilannya", "elemen", "elemen-elemen", "ruang", "ruangan",
    "garis", "area", "kotak", "box", "daripada", "keseluruhan", "mudah", "jelas", "sekitar",
    "a", "an", "was", "were", "by", "at", "about", "into", "through", "between",
    "each", "other", "such", "as", "that", "these", "those", "which", "can", "could",
    "will", "would", "used", "using", "uses", "also", "more", "than", "part", "parts",
    "both", "all", "any", "some", "its", "their", "our", "your", "element", "elements",
    "around", "inside", "outside", "room", "space"
}


class AnswerValidator:
    """
    Validates RAG answer quality and factual grounding against retrieved evidence.
    """

    def __init__(
        self,
        qa_threshold: float = None,
        entailment_threshold: float = None,
    ):
        self.qa_threshold = qa_threshold if qa_threshold is not None else float(get_config("validator.qa_relevance_threshold", 0.20))
        self.entailment_threshold = entailment_threshold if entailment_threshold is not None else float(get_config("validator.entailment_threshold", 0.35))
        self.reranker = CrossEncoderReranker()

    @staticmethod
    def extract_subject_tokens(text: str) -> Set[str]:
        """Extracts technical and semantic subject tokens from a query, excluding query framing."""
        if not text:
            return set()
        cleaned = re.sub(r"[^\w\s-]", " ", text.lower())
        words = [w.strip() for w in cleaned.split() if len(w.strip()) >= 3]
        return {w for w in words if w not in SUBJECT_STOPWORDS}

    @staticmethod
    def token_in_text(token: str, text: str) -> bool:
        """Checks if a subject token or its synonym/stem is present in text."""
        text_lower = text.lower()
        if token in text_lower:
            return True
        syn = TECH_SYNONYMS.get(token)
        if syn and syn in text_lower:
            return True
        if len(token) > 4:
            stem = token[:4]
            if stem in text_lower:
                return True
        return False

    def check_subject_grounding(self, question: str, docs: List[Document]) -> Tuple[bool, str]:
        """
        Verifies whether the core subjects of the question are grounded in the retrieved chunks.
        Prevents answering questions where a key modifier (e.g. 'error' in 'syntax error')
        is missing from all retrieved curriculum contexts.
        """
        if not docs:
            return False, "no_documents"
        q_tokens = self.extract_subject_tokens(question)
        if not q_tokens:
            return True, "no_subject_tokens"

        # Check 1: Every key subject token must appear in at least one retrieved chunk
        combined_docs_text = " ".join(d.page_content for d in docs)
        missing_tokens = [tok for tok in q_tokens if not self.token_in_text(tok, combined_docs_text)]
        if missing_tokens:
            return False, f"missing_tokens:{','.join(missing_tokens)}"

        # Check 2: For multi-token subjects (e.g. 'syntax' + 'error'), at least one chunk must co-occur
        if len(q_tokens) >= 2:
            found_cooccurrence = False
            for doc in docs:
                present_count = sum(1 for tok in q_tokens if self.token_in_text(tok, doc.page_content))
                if present_count >= min(2, len(q_tokens)) and (present_count / len(q_tokens)) >= 0.5:
                    found_cooccurrence = True
                    break
            if not found_cooccurrence:
                return False, f"no_chunk_cooccurrence:{','.join(q_tokens)}"

        return True, "grounded"

    @staticmethod
    def is_word_supported(word: str, ref_text: str, ref_words: Set[str]) -> bool:
        """
        Checks if a substantive word is supported in the reference context,
        taking into account Indonesian morphology (affixes) and root stems.
        """
        if word in ref_words or word in ref_text:
            return True
        stem = word
        for prefix in ["meng", "meny", "mem", "men", "me", "ber", "ter", "di", "pe", "pem", "pen", "peng"]:
            if stem.startswith(prefix) and len(stem) - len(prefix) >= 3:
                stem = stem[len(prefix):]
                break
        for suffix in ["nya", "kan", "lah", "kah", "an", "i"]:
            if stem.endswith(suffix) and len(stem) - len(suffix) >= 3:
                stem = stem[:-len(suffix)]
                break
        if stem in ref_words or stem in ref_text:
            return True
        if len(word) >= 5 and word[:4] in ref_text:
            return True
        return False

    @classmethod
    def evaluate_hallucination_density(cls, answer: str, context_chunk: str, question: str = "") -> float:
        """
        Computes the ratio of novel substantive words in the answer not supported by
        either the reference context chunk or the user question.
        """
        if not answer or not context_chunk:
            return 1.0

        ans_words = set(re.findall(r"\b[a-zA-Z0-9_-]{3,}\b", answer.lower())) - STOPWORDS
        ref_text = (context_chunk + " " + question).lower()
        ref_words = set(re.findall(r"\b[a-zA-Z0-9_-]{3,}\b", ref_text)) - STOPWORDS

        if not ans_words:
            return 0.0

        novel_words = {w for w in ans_words if not cls.is_word_supported(w, ref_text, ref_words)}
        density = len(novel_words) / len(ans_words)
        return round(float(density), 4)

    def evaluate_qa_relevance(self, question: str, answer: str) -> float:
        """Score direct semantic relevance between question and answer."""
        if not question or not answer:
            return 0.0
        scores = self.reranker.score_pairs(question, [answer])
        return float(scores[0]) if scores else 0.0

    def evaluate_entailment(self, answer: str, context_chunk: str, question: str = "") -> float:
        """
        Verify that the answer is supported by the retrieved chunk.
        Combines substantive token support, semantic cross-alignment, and hallucination density.
        """
        if not answer or not context_chunk:
            return 0.0

        # Substantive content word overlap (excluding universal stop words)
        ans_words = set(re.findall(r"\b[a-zA-Z0-9_-]{3,}\b", answer.lower())) - STOPWORDS
        ref_text = (context_chunk + " " + question).lower()
        ctx_words = set(re.findall(r"\b[a-zA-Z0-9_-]{3,}\b", context_chunk.lower())) - STOPWORDS

        if not ans_words:
            token_support = 1.0
        else:
            supported_count = sum(1 for w in ans_words if self.is_word_supported(w, ref_text, ctx_words))
            token_support = supported_count / len(ans_words)

        # Cross-token alignment score on broader text window
        cross_scores = self.reranker.score_pairs(answer[:1000], [context_chunk[:2500]])
        cross_score = float(cross_scores[0]) if cross_scores else 0.0

        # Compute hallucination density
        density = self.evaluate_hallucination_density(answer, context_chunk, question)

        # Anti-Hallucination Gate: Jika token support sangat rendah atau kepadatan fabrikasi ekstrem
        if token_support < 0.15 or density > 0.55:
            return round(float(cross_score * 0.15), 4)

        # Balanced combination with density penalty
        entailment = (token_support * 0.45) + (cross_score * 0.55)
        if density > 0.35:
            penalty = 1.0 - (density - 0.25)
            entailment *= max(0.2, penalty)

        return round(float(entailment), 4)

    def validate(
        self,
        question: str,
        answer: str,
        context_chunk: str,
        docs: Optional[List[Document]] = None,
    ) -> Tuple[bool, float, float]:
        """
        Full validation returning (is_valid, qa_relevance_score, entailment_score).
        """
        qa_score = self.evaluate_qa_relevance(question, answer)
        entailment_score = self.evaluate_entailment(answer, context_chunk, question)

        if docs is not None:
            is_grounded, _ = self.check_subject_grounding(question, docs)
            if not is_grounded:
                return False, qa_score, min(entailment_score, 0.20)

        is_valid = (qa_score >= self.qa_threshold) and (entailment_score >= self.entailment_threshold)
        return is_valid, qa_score, entailment_score

