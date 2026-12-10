"""
src/generator.py
================
Two generator variants for CONCEPTA RAG:
1. StructureRetrievalQA (sebelumnya ExtractiveGeneratorV2): Selects complete paragraphs, sections, and full structured lists with citations.
2. ClosedLLMGenerator: Strict context-grounded generation requiring citations and zero external facts.
Strictly zero curriculum hardcoding.
"""

import re
from typing import List, Optional, Tuple
from langchain_core.documents import Document

from src.config import (
    LLM_MODEL,
    LLM_TEMPERATURE,
    LLM_NUM_PREDICT,
    FALLBACK_ANSWER_ID,
    FALLBACK_ANSWER_EN,
)
from src.generation.llm import OllamaLLM
from src.generation.prompt import SYSTEM_PROMPT_ID


def clean_slide_noise(text: str) -> str:
    """Strip pedagogical presentation artifacts such as video invites, slide title noise, and external tool directives."""
    # Video invites (ID & EN: "Let's watch this video!", "Cek video tentang ... yuk!", "Watch this video")
    text = re.sub(r"(?i)\b(?:let['’]?s\s+watch|watch|cek|tonton|check)\s+(?:this\s+video|video|tautan|link)[^.!?\n]*[.!?]*", "", text)
    text = re.sub(r"(?i)\blet['’]?s\s+watch\s+this\s+video[.!?]*", "", text)
    # Practice calls (ID & EN: "Let's practice!", "Ayo coba!", "Mari berlatih!")
    text = re.sub(r"(?i)\b(?:let['’]?s\s+practice|let['’]?s\s+try|ayo\s+coba|mari\s+berlatih|selamat\s+mencoba)[^.!?\n]*[.!?]*", "", text)
    # External tool directives (Replit, Google Classroom, Scratch, etc.)
    text = re.sub(r"(?i)\b(?:create|buka|buka\s+project|open)\s+(?:new\s+)?project\s+(?:on|di)\s+replit\b[^.!?\n]*[.!?]*", "", text)
    # Strip standalone capitalized slide introduction headers (e.g. "INTRO TO WEBSITE AND HTML ")
    # Case-sensitive on purpose: with (?i) the pattern ate the first sentence ("INTRO TO PYTHON Python adalah ... di dunia").
    text = re.sub(r"^(?:INTRO|INTRODUCTION)\s+TO\s+[A-Z0-9 &]+?\s+(?=[A-Z][a-z])", "", text)
    # Clean redundant whitespace
    text = re.sub(r"[ \t]+", " ", text).strip()
    return text


from src.utils.text_sanitizer import sanitize_chat_markdown


class StructureRetrievalQA:
    """
    Structure Retrieval QA (sebelumnya ExtractiveGeneratorV2):
    Pembangkit jawaban berbasis ekstraksi blok konseptual dan daftar terstruktur
    dari chunk materi silabus kurikulum dengan sitasi modul dan halaman.
    """

    DEFINITION_PAT = re.compile(
        r"\b(adalah|merupakan|yaitu|digunakan untuk|berfungsi|is an?|is used|are used|refers to|means)\b", re.I
    )
    MAX_WORDS = 90

    @staticmethod
    def _body(doc: Document) -> str:
        """Strip the contextual header ("Track > Lesson > Section") and slide noise."""
        lines = doc.page_content.strip().splitlines()
        if lines and " > " in lines[0]:
            lines = lines[1:]
        return clean_slide_noise("\n".join(lines).strip())

    @staticmethod
    def _units(body: str) -> List[str]:
        """Split a chunk into sentence units; a "...:" sentence keeps its bullet list."""
        units = []
        for raw in re.split(r"(?<=[.!?])\s+", body):
            unit = re.sub(r"^(?:[A-Z0-9&/\-]{2,}\s+){2,}(?=[A-Z][a-z])", "", raw.strip())  # drop ALL-CAPS slide title
            unit = re.sub(r"^[^\w\"'(<`]+", "", unit)  # drop leading bullet glyphs
            if (not 4 <= len(unit.split()) <= 60 or unit.endswith("?") or unit[0].islower()
                    or unit.count("<") > 3 or len(re.findall(r"[;{}]|\(\)", unit)) > 2
                    or re.search(r"https?://|\w+/\w+/\w+", unit)):
                continue
            units.append(unit)
        return units

    def generate(self, question: str, contexts: List[Document]) -> str:
        if not contexts:
            return FALLBACK_ANSWER_ID

        from src.validation.validator import AnswerValidator  # local import: validator loads the reranker
        tokens = AnswerValidator.extract_subject_tokens(question)

        best = None  # (score, units, start, doc)
        for rank, doc in enumerate(contexts[:5]):
            body = self._body(doc)
            if len(re.findall(r"\.{5,}", body)) >= 2:  # table of contents page
                continue
            units = self._units(body)
            for i, unit in enumerate(units):
                score = sum(AnswerValidator.token_in_text(t, unit) for t in tokens)
                if tokens and score == 0:  # sentence must mention the asked subject
                    continue
                score += 2.5 if self.DEFINITION_PAT.search(unit) else 0
                score -= 0.3 * rank
                if best is None or score > best[0]:
                    best = (score, units, i, doc)

        if best is None:
            return FALLBACK_ANSWER_ID

        _, units, start, doc = best
        picked = [units[start]]
        for unit in units[start + 1:start + 3]:
            if len(" ".join(picked + [unit]).split()) > self.MAX_WORDS:
                break
            picked.append(unit)

        meta = doc.metadata or {}
        track = meta.get("track") or meta.get("source", "Modul")
        citation = f"\n\n[{track}, Hal. {meta.get('page', 1)}]"
        # Sanitize and fence raw HTML/CSS from slides into markdown code blocks
        return sanitize_chat_markdown(" ".join(picked)) + citation


# Alias untuk kompatibilitas ke belakang
ExtractiveGeneratorV2 = StructureRetrievalQA


class ClosedLLMGenerator:
    """
    Variant 2: Closed LLM generator strictly restricted to provided context with citations.
    """

    SYSTEM_PROMPT = SYSTEM_PROMPT_ID

    def __init__(self, llm: Optional[OllamaLLM] = None):
        self.llm = llm or OllamaLLM(
            model=LLM_MODEL,
            temperature=LLM_TEMPERATURE,
            num_predict=LLM_NUM_PREDICT,
        )

    def _build_prompt(self, question: str, contexts: List[Document]) -> str:
        context_blocks = []
        for i, doc in enumerate(contexts[:3], start=1):
            meta = doc.metadata or {}
            track = meta.get("track") or meta.get("source", "Modul")
            page = meta.get("page", "?")
            # Strip header from content for cleaner LLM context
            lines = doc.page_content.splitlines()
            raw_body = "\n".join(lines[1:]).strip() if (lines and " > " in lines[0]) else doc.page_content
            # Clean trivial slide noise (e.g. video links, external tool instructions)
            body = clean_slide_noise(raw_body)
            context_blocks.append(f"--- Konteks {i} [{track}, Hal. {page}] ---\n{body}")

        all_context = "\n\n".join(context_blocks)

        is_en = any(w in question.lower().split() for w in ["what", "how", "explain", "describe", "why", "difference", "between"])
        grounding_rules = (
            "ATURAN JAWABAN:\n"
            "1. Jawab HANYA menggunakan fakta yang tertulis langsung pada KONTEKS MATERI di atas.\n"
            "2. DILARANG KERAS mengarang contoh kode atau konsep yang tidak ada di teks konteks.\n"
            "3. Jika istilah yang ditanyakan muncul dalam studi kasus, rumus, atau data latihan (bukan definisi formal), jelaskan BAGAIMANA istilah tersebut digunakan dan berperan HANYA dalam konteks materi tersebut (misalnya: 'Dalam materi ini, [istilah] dibahas dalam konteks [topik], di mana [istilah] dijadikan sebagai...'). Dilarang menambahkan definisi umum dari luar materi.\n"
            "4. Dilarang menulis komentar meta, nomor konteks, atau instruksi aplikasi eksternal (video/replit).\n"
            f"5. Jika informasi tidak ada di konteks di atas, Anda WAJIB menjawab singkat persis: {FALLBACK_ANSWER_ID}\n"
            "6. Cantumkan sitasi [Nama Modul, Hal. X] di akhir jawaban jika menjawab dari konteks.\n"
            "7. Sajikan rangkuman inti secara padat, lugas, dan terstruktur (2-4 kalimat atau bullet list jika memuat beberapa bagian).\n"
            "8. FORMAT KODE: Jika jawaban memuat contoh kode, tag HTML, atau aturan CSS dari konteks, Anda WAJIB menuliskannya di dalam blok kode markdown (contoh: ```html ... ``` atau ```css ... ```) atau kode sebaris (`<tag>`). DILARANG menuliskan tag <style>, <script>, atau <html> secara telanjang di luar blok kode."
            if not is_en else
            "ANSWER RULES:\n"
            "1. Answer ONLY using facts directly written in the MATERIAL CONTEXT above.\n"
            "2. DO NOT invent code examples or concepts not present in the context text.\n"
            "3. If the asked term appears in a case study, formula, or exercise dataset (rather than a formal definition), explain its role and function ONLY as used in that specific material topic (e.g. 'In this material, [term] is used in the context of [topic] as...'). DO NOT add outside general definitions.\n"
            "4. Do not include meta comments, context numbers, or external app cues (video/replit).\n"
            f"5. If the information is not in the context above, answer concisely: {FALLBACK_ANSWER_EN}\n"
            "6. Include citation [Module Name, Page X] at the end if answering from context.\n"
            "7. Provide a concise, structured summary (2-4 sentences or bullet points if explaining multiple parts).\n"
            "8. CODE FORMATTING: If your answer includes code snippets, HTML tags, or CSS rules from context, you MUST write them inside markdown code blocks (e.g. ```html ... ``` or ```css ... ```) or inline code backticks (`<tag>`). NEVER write raw <style>, <script>, or <html> tags outside code blocks."
        )

        prompt = (
            f"{self.SYSTEM_PROMPT}\n\n"
            f"KONTEKS MATERI:\n{all_context}\n\n"
            f"{grounding_rules}\n\n"
            f"PERTANYAAN SISWA:\n{question}\n\n"
            f"JAWABAN TERVERIFIKASI:"
        )
        return prompt

    def generate(self, question: str, contexts: List[Document]) -> str:
        is_en = any(w in question.lower().split() for w in ["what", "how", "explain", "describe", "why", "difference", "between"])
        fallback_msg = FALLBACK_ANSWER_EN if is_en else FALLBACK_ANSWER_ID

        if not contexts:
            return fallback_msg

        prompt = self._build_prompt(question, contexts)
        try:
            answer = self.llm.generate(prompt=prompt).strip()
            # Clean echoed prompts or markdown code wrappers if any
            answer = re.sub(r"(?mi)^#{1,4}\s*JAWABAN[^\n]*\n*", "", answer).strip()

            first_100 = answer.lower()[:100]
            is_pure_abstain = any(m in first_100 for m in [
                "tidak ditemukan", "tidak tersedia", "belum tersedia", "not found",
                "not available", "materi ini belum tersedia", "informasi tidak ditemukan"
            ]) and len(answer.split()) < 35

            if not answer or is_pure_abstain:
                return fallback_msg

            # Ensure citation is present
            top_doc = contexts[0]
            meta = top_doc.metadata or {}
            track = meta.get("track") or meta.get("source", "Modul")
            page = meta.get("page", 1)
            citation = f"[{track}, Hal. {page}]"

            if "[" not in answer or "Hal." not in answer:
                answer = f"{answer}\n\n{citation}"

            return sanitize_chat_markdown(answer)
        except Exception:
            # Fall back to Structure Retrieval QA if LLM fails
            backup_gen = StructureRetrievalQA()
            return backup_gen.generate(question, contexts)
