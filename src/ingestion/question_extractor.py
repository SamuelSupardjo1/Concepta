from src.ingestion.content_detector import (
    ContentDetector,
    ContentType,
)
import re

class QuestionExtractor:
    """
    Extract question-related content from classified blocks.
    """

    def __init__(self):
        self.classifier = ContentDetector()

    def extract(
        self,
        blocks: list[str],
    ) -> list[dict]:

        results = []

        for block in blocks:
            content_type = self.classifier.classify(block)

            if content_type == ContentType.QUESTION:
                results.append(
                    {
                        "content": block,
                        "content_type": content_type.value,
                    }
                )

        return results

    def extract_questions(
        self,
        blocks: list[str],
        metadata: dict | None = None,
    ) -> list[dict]:
        """Return individual questions with optional document metadata."""
        metadata = metadata or {}
        questions = []

        for block in blocks:
            if self.classifier.classify(block) != ContentType.QUESTION:
                continue

            for sentence in self._split_questions(block):
                question = sentence.strip()
                if not question.endswith("?"):
                    continue

                questions.append({
                    "question": question,
                    "content_type": ContentType.QUESTION.value,
                    **metadata,
                })

        return questions

    def _split_questions(self, block: str) -> list[str]:
        """Split question blocks and discard preceding PDF layout text."""
        text = re.sub(r"\s+", " ", block).strip()
        starts = re.compile(
            r"\b(apa|apakah|bagaimana|mengapa|kenapa|siapa|kapan|"
            r"dimana|berapa|sebutkan|jelaskan|coba|what|how|why|"
            r"which|when|where|who|function)\b",
            re.IGNORECASE,
        )
        questions = []
        cursor = 0
        for match in re.finditer(r"\?", text):
            candidates = [item for item in starts.finditer(text, cursor, match.start())]
            start = candidates[-1].start() if candidates else cursor
            questions.append(text[start:match.end()])
            cursor = match.end()
        return questions
