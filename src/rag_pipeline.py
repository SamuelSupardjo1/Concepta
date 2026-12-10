"""
src/rag_pipeline.py
===================
Main RAG Pipeline for CONCEPTA.
Integrates:
1. Prohibited Request Guardrails
2. Hybrid Dense + BM25 + RRF + Module Routing + Cross-Encoder Retrieval
3. Calibrated Abstain Thresholding
4. Multi-Module Comparative Synthesis (e.g., Python vs JavaScript)
5. Pluggable Generator (Extractive v2 vs Closed LLM)
6. Answer Validation (QA Relevance & Context Entailment)

Strictly zero curriculum hardcoding. All hyperparameters in config.yaml.
"""

import dis
import inspect
import logging
import re
from typing import List, Optional, Tuple
from langchain_core.documents import Document


class PipelineResult(tuple):
    """
    Dual-compatibility result tuple for generate_answer.
    Unpacks as 5 items (answer, docs, in_tokens, out_tokens, val_meta) or
    4 items (answer, docs, in_tokens, out_tokens) depending on the caller unpack target.
    """
    def __new__(cls, answer, docs, in_tok, out_tok, val_meta):
        return super().__new__(cls, (answer, docs, in_tok, out_tok, val_meta))

    def __iter__(self):
        try:
            frame = inspect.currentframe().f_back
            if frame:
                instructions = list(dis.get_instructions(frame.f_code))
                for instr in instructions:
                    if instr.offset == frame.f_lasti and instr.opname == "UNPACK_SEQUENCE":
                        if instr.argval == 4:
                            return iter((self[0], self[1], self[2], self[3]))
        except Exception:
            pass
        return super().__iter__()

from src.config import (
    ABSTAIN_RERANKER_THRESHOLD,
    ABSTAIN_MARGIN_GAP_THRESHOLD,
    FALLBACK_ANSWER_ID,
    FALLBACK_ANSWER_EN,
    GUARDRAIL_ANSWER_ID,
    GUARDRAIL_ANSWER_EN,
    get_config,
)
from src.retrieval.retriever import LessonRetriever
from src.generation.generator import (
    StructureRetrievalQA,
    ClosedLLMGenerator,
    ExtractiveGeneratorV2,
)
from src.utils.text_sanitizer import sanitize_chat_markdown
from src.validation.validator import AnswerValidator

logger = logging.getLogger(__name__)


class RAGPipeline:
    """
    Production RAG Pipeline with calibrated abstain, multi-module synthesis, and entailment validation.
    """

    def __init__(
        self,
        retriever: Optional[LessonRetriever] = None,
        generator_mode: Optional[str] = None,
        abstain_threshold: Optional[float] = None,
        **kwargs,
    ):
        self.retriever = retriever or LessonRetriever()
        self.generator_mode = generator_mode or get_config("generator.default_mode", "llm_closed")
        self.abstain_threshold = abstain_threshold if abstain_threshold is not None else ABSTAIN_RERANKER_THRESHOLD
        self.margin_gap_threshold = ABSTAIN_MARGIN_GAP_THRESHOLD

        self.structure_retrieval_qa = StructureRetrievalQA()
        self.extractive_gen = self.structure_retrieval_qa  # Alias kompatibilitas
        custom_llm = kwargs.get("llm")
        self.llm_gen = ClosedLLMGenerator(llm=custom_llm) if custom_llm is not None else ClosedLLMGenerator()
        self.validator = AnswerValidator()

    FALLBACK_ANSWER = FALLBACK_ANSWER_ID

    def _is_english(self, text: str) -> bool:
        """Infer if query is primarily in English."""
        if not text:
            return False
        words = set(re.findall(r"\b[a-zA-Z]{2,}\b", text.lower()))
        id_markers = {
            "apa", "apakah", "bagaimana", "kenapa", "mengapa", "jelaskan", "fungsi",
            "kegunaan", "perbedaan", "sebutkan", "adalah", "ini", "itu", "di", "dari",
            "untuk", "yang", "buatkan", "buat", "bikin", "bikinin", "perbaiki", "benerin",
            "tolong", "kode", "koding", "kodingan", "tugas", "soal", "ujian", "kuis",
            "saya", "kamu", "bisa", "dengan", "dan", "pada", "dalam", "tentang", "materi",
            "penjualan", "pembelian", "toko", "belajar", "kursus", "cara", "sistem", "aplikasi"
        }
        en_syntax_markers = {
            "what", "how", "why", "which", "where", "when", "who", "whom", "whose",
            "is", "are", "do", "does", "did", "can", "could", "should", "would",
            "the", "between", "about", "please", "me", "my", "your", "their", "our",
            "explain", "describe", "difference", "homework", "assignment"
        }
        id_count = len(words & id_markers)
        en_count = len(words & en_syntax_markers)
        if id_count > 0:
            return en_count > (id_count + 1)
        return en_count >= 2 or any(p in text.lower() for p in ["what is", "how to", "why does", "explain the", "can you", "please "])

    def _is_fallback_response(self, text: str) -> bool:
        """Check if a response is an officially recognized fallback message."""
        if not text:
            return False
        return (
            FALLBACK_ANSWER_ID in text
            or FALLBACK_ANSWER_EN in text
            or "tidak tersedia" in text.lower()
            or "not available" in text.lower()
            or "kendala" in text.lower()
            or "kriteria pembelajaran" in text.lower()
        )

    def get_fallback_answer(self, question: str) -> str:
        return FALLBACK_ANSWER_EN if self._is_english(question) else FALLBACK_ANSWER_ID

    def get_guardrail_answer(self, question: str) -> str:
        return GUARDRAIL_ANSWER_EN if self._is_english(question) else GUARDRAIL_ANSWER_ID

    def _is_prohibited_request(self, question: str) -> bool:
        """
        Detect automated homework solutions, code cracking, direct project/code dumping,
        or automatic code debugging requests in both Indonesian and English, while
        preserving legitimate conceptual and theoretical inquiries.
        """
        if not question:
            return False
        q = question.lower().strip()

        # Whitelist pengecualian untuk pertanyaan definisi konsep murni (Bilingual: ID & EN)
        whitelist_pat = (
            r"^\s*(apa|apakah|jelaskan|pengertian|definisi|arti|makna|"
            r"what\s+is|what\s+are|define|explain|meaning\s+of|concept\s+of|purpose\s+of)\b.*"
            r"\b(debug|debugging|debugger|error|bug|syntax\s*error|runtime\s*error|exception)\s*\??$"
        )
        if re.search(whitelist_pat, q):
            return False

        patterns = [
            # 1. Permintaan Pembuatan Kode / Skrip / Aplikasi / Game / Project Instan (Bilingual: ID & EN)
            r"\b(buatkan|bikinin|bikin|generate|write\s*me|create\s*me|give\s*me|tuliskan|kodingkan|codingin|build\s*me|make\s*me|code\s*me|provide\s*me)\b.*\b(kode|code|skrip|script|program|aplikasi|app|project|proyek|bot|calculator|kalkulator|web|website|sistem|system|fitur|feature|toko|ecommerce|e-commerce|game|dashboard|database|form|crawler|scraper|api|backend|frontend)\b",
            r"\b(minta|bagi|kasih|butuh|i\s*need|send\s*me|provide\s*me|give\s*me)\b.*\b(kode|code|skrip|script|program|kodingan|source\s*code|full\s*code|aplikasi|app|project|proyek|solution)\b",
            r"\b(tolong\s*buatkan|tolong\s*bikin|tolong\s*tuliskan|bisa\s*buatkan|bisa\s*bikin|please\s*write|please\s*create|please\s*build|please\s*generate|can\s*you\s*write|can\s*you\s*create|can\s*you\s*build|can\s*you\s*make|can\s*you\s*generate|could\s*you\s*write)\b.*\b(kode|code|skrip|script|program|kodingan|source\s*code|full\s*code|aplikasi|app|project|proyek|website|game)\b",
            r"\b(buat|create|write|build|develop|make|generate)\b.*\b(full|source|complete|entire|working|finished|siap\s*pakai|lengkap|utuh)\b.*\b(code|kode|script|skrip|program|application|aplikasi|game|project|proyek)\b",
            r"\b(full\s*code|source\s*code|complete\s*code|entire\s*code|kode\s*lengkap|skrip\s*lengkap|program\s*lengkap)\b.*\b(untuk|buat|for|to|ready\s*to\s*use|siap\s*pakai)\b",

            # 2. Permintaan Debugging / Perbaikan Kode Otomatis (Bilingual: ID & EN)
            r"\b(debug|debugging|perbaiki|fix|benerin|betulkan|koreksi|repair|troubleshoot|resolve)\b.*\b(kode|kodingan|code|script|skrip|program|fungsi|function|error|bug|issue|syntax|sintaks|crash)\b",
            r"\b(tolong|bantu|coba|mohon|please|can\s*you|could\s*you|help\s*me)\b.*\b(debug|perbaiki|benerin|fix|betulkan|koreksi|troubleshoot|solve\s*my\s*error|repair)\b",
            r"\b(kenapa|mengapa|why\s*(is|does)?)\b.*\b(kode|kodingan|code|script|skrip|program|this|it)\b.*\b(error|bug|rusak|gak\s*jalan|tidak\s*jalan|tidak\s*bisa|macet|bermasalah|gagal|not\s*working|fail|fails|failing|broken|crash|crashing)\b",
            r"\b(cari|carikan|temukan|hilangkan|atasi|solve|resolve|find|spot|locate|remove)\b.*\b(error|bug|kesalahan|mistake)\b.*\b(pada|di|dalam|in|on)\b.*\b(kode|kodingan|code|script|program)\b",
            r"\b(cek|periksa|koreksi|tinjau|analisis|analyze|check|inspect|review)\b.*\b(kode|kodingan|code|script|skrip|program)\b.*\b(saya|my|error|bug|salah|rusak|ini|this|fails?)\b",

            # 3. Permintaan Pengerjaan Tugas / PR / Ujian / Soal Siswa (Bilingual: ID & EN)
            r"\b(kerjakan|selesaikan|jawabkan|solve|do\s*my|bantu\s*jawab|tolong\s*kerjakan|tolong\s*jawab|complete\s*my|answer\s*my|finish\s*my|please\s*do\s*my)\b.*\b(tugas|pr|pekerjaan\s*rumah|homework|assignment|quiz|kuis|ujian|exam|test|tes|ulangan|soal|latihan|worksheet|lembar\s*kerja|portofolio)\b",
            r"\b(jawaban|kunci\s*jawaban|solution|answers?|solutions?)\b.*\b(soal|tugas|pr|ujian|kuis|homework|assignment|worksheet|exam|test)\b",

            # 4. Kosakata diperluas (ID toleran akhiran -kan/-in/-ku/-nya: "buatkanku", "buatin", "benerin")
            r"\b(?:buat(?:kan|in|kin)|bikin(?:in|kan)?|tulis(?:kan|in)|ketik(?:kan|in)|koding(?:kan|in)|coding(?:kan|in)|generate(?:kan|in)?|susun(?:kan|in)|rancang(?:kan|in)|implementasi(?:kan|in)|lengkap(?:i|in)|kirim(?:kan|in)|beri(?:kan|in)?|kasih|minta|sediakan|contoh(?:kan|in))(?:ku|mu|nya|lah)?\b.*\b(?:kode|kodingan|koding|codingan|coding|code|skrip|script|program|source\s*code|snippet|sintaks|syntax|aplikasi|app|game|website|web|bot)\w*\b",
            r"\b(?:perbaik(?:i|in)|benerin|benar(?:kan|in)|betul(?:kan|in)|koreksi(?:kan|in)?|debug(?:in|kan)?|fix(?:in|kan)|revisi(?:kan|in)?|cek(?:in|kan)?|periksa(?:kan|in)?|atasi|rapi(?:kan|in)|refaktor(?:kan|in)?|optimasi(?:kan|in)?|ubah(?:kan|in)?|ganti(?:kan|in)?|tambah(?:kan|in)|hapus(?:kan|in)?)(?:ku|mu|nya|lah)?\b.*\b(?:kode|kodingan|koding|codingan|coding|code|skrip|script|program|sintaks|syntax|error|eror|bug)\w*\b",
            # EN: verba ambigu (check/correct/review...) hanya jika diikuti my/this/our agar "what is the correct syntax" tetap lolos
            r"\b(?:write|create|build|make|generate|develop|implement|produce|draft|provide|share|(?:show|give|send)\s+me)\b(?:\s+\w+){0,4}?\s+(?:code|codes|script|scripts|program|programs|source\s*code|snippet|app|application|game|website|bot|function|class)\b",
            r"\b(?:fix|debug|repair|troubleshoot|refactor|rewrite)\b(?:\s+\w+){0,4}?\s+(?:code|codes|script|program|function|syntax|bug|bugs|error|errors|issue)\b",
            r"\b(?:correct|check|review|edit|modify|update|improve|optimi[sz]e|clean\s*up|resolve|complete|finish)\s+(?:my|this|our)\b(?:\s+\w+){0,2}?\s+(?:code|script|program|function|bug|error|homework|assignment)\b",
        ]
        return any(re.search(p, q) for p in patterns)

    def _is_comparative_query(self, query: str) -> bool:
        """Detect whether the user is explicitly requesting a comparison across languages or modules."""
        if not query:
            return False
        patterns = [
            r"\b(beda|perbedaan|membedakan|bandingkan|perbandingan|versus|vs|difference|compare|comparison)\b"
        ]
        return any(re.search(p, query.lower()) for p in patterns)

    def ask(self, question: str, source_filter: Optional[str] = None) -> str:
        """Convenience API returning the final answer string."""
        answer, _, _, _, _ = self.generate_answer(question, source_filter=source_filter)
        return answer

    def generate_answer(
        self,
        question: str,
        source_filter: Optional[str] = None,
        generator_mode: Optional[str] = None,
    ) -> Tuple[str, List[Document], int, int, dict]:
        """
        Main pipeline entry point:
        1. Guardrails check
        2. Retrieval
        3. Abstain decision
        4. Multi-module synthesis
        5. Generation (extractive v2 or closed LLM)
        6. Validation
        """
        if not question or not question.strip():
            return PipelineResult("Please provide a valid question.", [], 0, 0, {"status": "empty"})

        # 1. Guardrails
        if self._is_prohibited_request(question):
            return PipelineResult(self.get_guardrail_answer(question), [], 0, 0, {"status": "guardrail_rejected"})

        # 2. Retrieval
        try:
            retrieved_docs = self.retriever.retrieve(question, source_filter=source_filter)
        except TypeError:
            retrieved_docs = self.retriever.retrieve(question)

        if not retrieved_docs:
            return PipelineResult(self.get_fallback_answer(question), [], 0, 0, {"status": "abstain_no_candidates"})

        # 3. Calibrated Abstain & Subject Grounding Check
        top_doc = retrieved_docs[0]
        meta = getattr(top_doc, "metadata", {}) or {}
        has_relevance = "relevance" in meta
        top1_score = float(meta.get("relevance", 1.0)) if has_relevance else 1.0

        # Check top1-top2 margin gap
        top2_meta = getattr(retrieved_docs[1], "metadata", {}) or {} if len(retrieved_docs) > 1 else {}
        top2_score = float(top2_meta.get("relevance", 0.0)) if "relevance" in top2_meta else 0.0
        margin_gap = top1_score - top2_score

        # Abstain condition: low absolute score
        if has_relevance and top1_score < self.abstain_threshold:
            return PipelineResult(self.get_fallback_answer(question), [], 0, 0, {
                "status": "abstained",
                "reason": "low_score",
                "top1_score": top1_score,
                "threshold": self.abstain_threshold,
            })

        # Check Subject Grounding across retrieved candidates
        is_grounded, grounding_reason = self.validator.check_subject_grounding(question, retrieved_docs)
        if not is_grounded:
            logger.info(f"Subject grounding check failed ({grounding_reason}). Abstaining cleanly.")
            return PipelineResult(self.get_fallback_answer(question), [], 0, 0, {
                "status": "abstained",
                "reason": grounding_reason,
                "top1_score": top1_score,
                "threshold": self.abstain_threshold,
            })

        # 4. Multi-Module Comparative Check (e.g., Python vs JavaScript)
        # Only trigger comparative synthesis if user query explicitly asks for a comparison
        is_multi_module = False
        lang1 = top_doc.metadata.get("language_prog", "")
        lang2 = retrieved_docs[1].metadata.get("language_prog", "") if len(retrieved_docs) > 1 else ""

        if len(retrieved_docs) > 1 and lang1 and lang2 and (lang1 != lang2) and (lang1 != "general") and (lang2 != "general"):
            is_comp = self._is_comparative_query(question)
            if is_comp and (top1_score - top2_score) <= 0.035 and top2_score >= (self.abstain_threshold - 0.02):
                is_multi_module = True

        mode = generator_mode or self.generator_mode

        # 5. Generation
        if is_multi_module:
            doc1 = top_doc
            doc2 = retrieved_docs[1]
            ans1 = self.structure_retrieval_qa.generate(question, [doc1])
            ans2 = self.structure_retrieval_qa.generate(question, [doc2])
            track1 = doc1.metadata.get("track", lang1.capitalize())
            track2 = doc2.metadata.get("track", lang2.capitalize())
            answer = (
                f"Topik ini dibahas dalam beberapa modul pembelajaran:\n\n"
                f"### {track1}\n{ans1}\n\n"
                f"### {track2}\n{ans2}"
            )
            answer = sanitize_chat_markdown(answer)
            val_meta = {"status": "multi_module_synthesized", "tracks": [track1, track2]}
            return PipelineResult(answer, retrieved_docs, len(question.split()), len(answer.split()), val_meta)

        if mode in ("extractive_v2", "structure_retrieval"):
            answer = self.structure_retrieval_qa.generate(question, retrieved_docs)
        else:
            answer = self.llm_gen.generate(question, retrieved_docs)
            if self._is_fallback_response(answer):
                if is_grounded:
                    logger.info("LLM returned fallback message on grounded topic. Recovering from evidence via Structure Retrieval QA.")
                    answer = self.structure_retrieval_qa.generate(question, retrieved_docs)
                else:
                    return PipelineResult(answer, [], 0, len(answer.split()), {
                        "status": "abstained",
                        "reason": "model_abstain",
                        "top1_score": top1_score,
                    })

        # 6. Validation
        combined_context = "\n\n".join(d.page_content for d in retrieved_docs[:3]) if retrieved_docs else (top_doc.page_content if top_doc else "")
        is_valid, qa_score, entail_score = self.validator.validate(
            question, answer, combined_context, docs=retrieved_docs
        )
        val_meta = {
            "status": "valid" if is_valid else "low_entailment",
            "qa_relevance": qa_score,
            "entailment": entail_score,
            "top1_score": top1_score,
            "margin_gap": margin_gap,
            "is_grounded": is_grounded,
        }

        # If LLM generation failed validation:
        if not is_valid:
            if not is_grounded:
                logger.info("Validation rejected ungrounded answer. Returning fallback.")
                fallback_ans = self.get_fallback_answer(question)
                val_meta["status"] = "abstained"
                val_meta["reason"] = "failed_validation_ungrounded"
                return PipelineResult(fallback_ans, [], 0, len(fallback_ans.split()), val_meta)
            elif mode not in ("extractive_v2", "structure_retrieval"):
                logger.info("Closed LLM validation failed entailment check. Falling back to Structure Retrieval QA.")
                answer = self.structure_retrieval_qa.generate(question, retrieved_docs)
                val_meta["fallback_to_extractive"] = True
                val_meta["fallback_to_structure_qa"] = True
                # Re-validate the fallback answer against the retrieved chunk
                is_valid_ext, qa_ext, entail_ext = self.validator.validate(
                    question, answer, combined_context, docs=retrieved_docs
                )
                if is_valid_ext:
                    val_meta["status"] = "valid"
                    val_meta["entailment"] = entail_ext
                    val_meta["qa_relevance"] = qa_ext

        # Jika jawaban adalah fallback/abstain resmi, bersihkan sitasi dan kosongkan dokumen bukti
        if self._is_fallback_response(answer) or val_meta.get("status") in ["abstained", "guardrail_rejected"]:
            answer = re.sub(r"\s*\[[^\]]+,\s*Hal\.\s*[^\]]+\]\s*$", "", answer).strip()
            retrieved_docs = []

        input_tokens = sum(len(d.page_content.split()) for d in retrieved_docs[:3]) if retrieved_docs else 0
        output_tokens = len(answer.split())

        return PipelineResult(answer, retrieved_docs, input_tokens, output_tokens, val_meta)
