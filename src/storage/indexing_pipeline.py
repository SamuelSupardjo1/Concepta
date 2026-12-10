"""
src/indexing_pipeline.py
========================
End-to-end ingestion and indexing pipeline for CONCEPTA.
Coordinates:
1. Document loading
2. Document preprocessing (frequency-based boilerplate removal, broken line unwrapping, bullet merging)
3. Content segmentation & Theory extraction
4. Structural context tracking (lesson & section)
5. Structure-aware chunking (>= 55 words, contextual header: Track > Lesson > Section, rich metadata)
6. Sub-chunking for oversized tokens
7. Quality filtering
8. ChromaDB vector indexing
"""

from typing import List
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.ingestion.loader import LessonLoader
from src.ingestion.preprocessor import DocumentPreprocessor
from src.ingestion.content_segmenter import ContentSegmenter
from src.ingestion.theory_extractor import TheoryExtractor
from src.ingestion.structure_identifier import StructureIdentifier
from src.ingestion.structure_chunking import StructureChunking
from src.storage.embedding import EmbeddingModel
from src.storage.vectordb import LessonVectorDB
from src.ingestion.chunk_quality_filter import ChunkQualityFilter
from src.config import (
    PROD_DB_DIR,
    PROD_COLLECTION,
    SUB_CHUNK_THRESHOLD,
    SUB_CHUNK_SIZE,
    SUB_CHUNK_OVERLAP,
)


class IndexingPipeline:
    """
    End-to-end pipeline for creating the theory knowledge base.
    """

    def __init__(
        self,
        lesson_path: str,
        persist_directory: str = PROD_DB_DIR,
        collection_name: str = PROD_COLLECTION,
    ):
        self.lesson_path = lesson_path
        self.preprocessor = DocumentPreprocessor()
        self.segmenter = ContentSegmenter()
        self.extractor = TheoryExtractor()
        self.identifier = StructureIdentifier()
        self.chunker = StructureChunking()
        self.quality_filter = ChunkQualityFilter()

        self.sub_splitter = RecursiveCharacterTextSplitter(
            chunk_size=SUB_CHUNK_SIZE,
            chunk_overlap=SUB_CHUNK_OVERLAP,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

        self.embedding = EmbeddingModel().get_model()
        self.vectordb = LessonVectorDB(
            self.embedding,
            persist_directory=persist_directory,
            collection_name=collection_name,
        )

    def run(self) -> List[Document]:
        print("=" * 70)
        print("CONCEPTA - ENHANCED STRUCTURE INDEXING PIPELINE")
        print("=" * 70)

        # 1. LOAD DOCUMENTS
        print("\n[1] Loading raw PDF documents...")
        loader = LessonLoader(self.lesson_path)
        raw_documents = loader.load()
        print(f"Raw pages loaded: {len(raw_documents)}")

        # 2. PREPROCESS DOCUMENTS (Boilerplate removal, sentence unwrapping, bullet merging)
        print("\n[2] Applying dynamic document preprocessing...")
        clean_documents = self.preprocessor.process(raw_documents)
        print(f"Cleaned pages: {len(clean_documents)}")

        # 3. SEGMENT & EXTRACT STRUCTURE
        print("\n[3] Segmenting and identifying structures...")
        all_chunks = []
        current_source = None

        for doc in clean_documents:
            source = doc.metadata.get("source", "")
            page = doc.metadata.get("page", 1)

            if source != current_source:
                self.identifier = StructureIdentifier()
                current_source = source

            blocks = self.segmenter.segment(doc.page_content)
            extracted = self.extractor.extract(blocks)

            # Attach page and source to extracted blocks before structure identification
            for item in extracted:
                item["source"] = source
                item["page"] = page

            structured = self.identifier.identify(extracted)
            for item in structured:
                item["source"] = source
                item["page"] = page

            # Concept-level chunking with contextual header and metadata
            page_chunks = self.chunker.chunk(structured)

            # Sub-split oversized chunks if necessary to stay within embedding context
            for ch in page_chunks:
                if len(ch["content"]) <= SUB_CHUNK_THRESHOLD:
                    all_chunks.append(ch)
                else:
                    pieces = self.sub_splitter.split_text(ch["content"])
                    for p_idx, piece in enumerate(pieces, start=1):
                        sub_meta = dict(ch["metadata"])
                        sub_meta["word_count"] = len(piece.split())
                        header = f"{sub_meta.get('track', '')} > {sub_meta.get('lesson', '')} > {sub_meta.get('section', '')}"
                        all_chunks.append({
                            "chunk_id": f"{ch['chunk_id']}.{p_idx}",
                            "content": piece,
                            "page_content": f"{header}\n\n{piece}",
                            "metadata": sub_meta,
                        })

        print(f"Generated chunks: {len(all_chunks)}")

        # 4. CHUNK QUALITY FILTER
        print("\n[4] Filtering low-quality fragments...")
        filtered_chunks = self.quality_filter.filter(all_chunks)
        print(f"Chunks retained after quality filter: {len(filtered_chunks)}")

        # 5. CONVERT TO LANGCHAIN DOCUMENTS
        documents_for_db = []
        for ch in filtered_chunks:
            documents_for_db.append(
                Document(
                    page_content=ch.get("page_content", ch["content"]),
                    metadata=ch["metadata"],
                )
            )

        # 6. PERSIST TO CHROMADB
        print(f"\n[5] Storing {len(documents_for_db)} chunks in ChromaDB ({self.vectordb.collection_name})...")
        self.vectordb.clear()
        self.vectordb.add_documents(documents_for_db)
        print("ChromaDB index build complete.")

        print("\n" + "=" * 70)
        print(f"INDEXING COMPLETED: {len(documents_for_db)} chunks indexed.")
        print("=" * 70)

        return documents_for_db
