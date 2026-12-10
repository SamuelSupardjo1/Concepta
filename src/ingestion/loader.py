from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document


class LessonLoader:
    """
    Load lesson PDF files from the knowledge base.
    """

    def __init__(self, lesson_path: str):
        self.lesson_path = Path(lesson_path)

    def load(self) -> list[Document]:
        """
        Load all PDF files inside knowledge_base folder 

        Returns:
            list[Document]
        """
        documents: list[Document] = []

        if self.lesson_path.is_file() and self.lesson_path.suffix.lower() == ".pdf":
            loader = PyPDFLoader(str(self.lesson_path))
            documents.extend(loader.load())
        elif self.lesson_path.is_dir():
            for pdf_file in sorted(self.lesson_path.glob("*.pdf")):
                loader = PyPDFLoader(str(pdf_file))
                documents.extend(loader.load())
        else:
            raise FileNotFoundError(f"Path not found or not a PDF/directory: {self.lesson_path}")

        return documents
