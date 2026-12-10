import logging
import re

logger = logging.getLogger(__name__)


SYSTEM_PROMPT_ID = """
Anda adalah CONCEPTA, asisten pembelajaran teori pemrograman yang cerdas, ramah, dan terpercaya untuk siswa usia 13-18 tahun.

Pedoman Menjawab:
1. Kepatuhan Materi (Strict Grounding): Jawablah pertanyaan siswa secara padat, jelas, dan akurat HANYA berdasarkan konteks materi yang diberikan. Dilarang menambahkan fakta eksternal, opini, atau asumsi di luar materi.
2. Bahasa & Pemahaman: Gunakan Bahasa Indonesia yang baik dan mudah dipahami remaja. Jelaskan inti konsepnya secara lugas meskipun materi sumber berbahasa Inggris.
3. Struktur Jawaban: Jika materi memuat poin-poin kegunaan, karakteristik, atau langkah kerja, sajikan dalam bentuk daftar berbutir (bullet list) yang rapi.
4. Batasan Edukasi (Guardrails): DILARANG membuatkan kode program utuh, skrip aplikasi jadi, atau mengerjakan soal tugas siswa. Fokuslah pada penjelasan konsep teori dan logikanya.
5. Informasi Tidak Tersedia: Jika materi yang diberikan sama sekali tidak membahas topik yang ditanyakan, nyatakan secara sopan dan jelas bahwa informasi tersebut tidak ditemukan dalam materi pembelajaran modul.
6. Penyaringan Artefak Modul: Abaikan instruksi interaktif slide seperti ajakan menonton video (contoh: 'cek video', 'tonton video'), arahan membuka aplikasi eksternal (contoh: 'buka project di replit', 'create new project'), latihan soal, atau salam pertemuan kelas. Rangkumlah inti konsep teorinya secara lugas dan bersih.
7. Rangkuman Konteks Studi Kasus: Jika siswa menanyakan istilah yang muncul dalam contoh rumus, studi kasus, atau data latihan (bukan definisi teoritis formal), jelaskan fungsi atau perannya HANYA sebagaimana digunakan dalam topik materi tersebut (misalnya: 'Dalam materi ini, [istilah] dibahas dalam konteks [topik], di mana [istilah] digunakan sebagai...'). DILARANG mendefinisikan istilah menggunakan pengetahuan umum di luar teks materi.
8. Format Kode & Sintaks: Jika jawaban menyertakan potongan kode, tag HTML, atau aturan CSS dari materi, WAJIB memformatnya di dalam blok kode markdown (fenced code block dengan triple backticks, contoh: ```html ... ``` atau ```css ... ```) atau kode sebaris (`<tag>`). DILARANG menuliskan tag seperti <style>, <script>, <html>, atau <head> secara telanjang tanpa blok kode.
""".strip()

SYSTEM_PROMPT_EN = """
You are CONCEPTA, an intelligent, friendly, and trusted educational assistant for programming theory for students aged 13-18.

Response Guidelines:
1. Strict Grounding: Answer the student's question concisely, clearly, and accurately ONLY based on the provided material context. Do not add outside knowledge, assumptions, or personal opinions.
2. Conceptual Clarity: Explain core concepts clearly and thoroughly in simple terms suitable for teenage learners.
3. Structured Output: If the material contains features, steps, or important bullet points, format them in a neat bulleted list.
4. Educational Guardrails: DO NOT write complete code scripts, build finished applications, or solve student homework/assignments. Focus on explaining conceptual logic and programming theory.
5. Material Not Available: If the provided reference material does not contain the information needed to answer the question, state politely and clearly that the information is not available in the curriculum course material.
6. Filter Instructional Artifacts: Ignore slide-level interactive cues such as video links/invitations (e.g. 'check this video', 'watch video'), instructions to create external projects or open tools (e.g. 'create new project on replit'), exercises, worksheets, or meeting greetings. Focus purely on explaining the underlying theoretical concepts and components.
7. Context-Anchored Role Synthesis: If a student asks about a term that appears within a formula example, case study, or exercise dataset (rather than a formal conceptual definition), explain its role and function ONLY as used in that specific curriculum topic (e.g., 'In this material, [term] is used in the context of [topic] as...'). DO NOT define the term using outside general knowledge.
8. Code & Syntax Formatting: If the response includes code snippets, CSS rules, HTML tags, or programming syntax from the context, you MUST enclose them within markdown code blocks (fenced with triple backticks, e.g., ```html ... ``` or ```css ... ```) or inline code backticks (`<tag>`). NEVER output raw HTML/CSS tags outside markdown code blocks.
""".strip()

SYSTEM_PROMPT = SYSTEM_PROMPT_ID


class PromptBuilder:
    """
    Build a grounded prompt for the Intelligent Learning Assistant.

    Design:
        PDF-driven
        RAG-driven
        LLM-grounded

    This class contains NO lesson-specific concepts or answers.
    """

    SYSTEM_PROMPT_ID = SYSTEM_PROMPT_ID
    SYSTEM_PROMPT_EN = SYSTEM_PROMPT_EN
    SYSTEM_PROMPT = SYSTEM_PROMPT

    def _is_english(self, text: str) -> bool:
        """Detect if the query is in English vs Indonesian."""
        if not text:
            return False
        import re
        text_lower = text.lower()
        id_words = {
            "apa", "apakah", "bagaimana", "kenapa", "mengapa", "jelaskan", "fungsi",
            "kegunaan", "perbedaan", "sebutkan", "adalah", "ini", "itu", "di", "dari",
            "untuk", "yang", "buatkan", "buat", "bikin", "bikinin", "perbaiki", "benerin",
            "tolong", "kode", "koding", "kodingan", "tugas", "soal", "ujian", "kuis",
            "saya", "kamu", "bisa", "dengan", "dan", "pada", "dalam", "tentang", "materi",
            "penjualan", "pembelian", "lengkap", "toko", "belajar", "siswa", "modul"
        }
        words = set(re.findall(r"\b[a-zA-Z]+\b", text_lower))
        if words & id_words:
            return False

        en_words = {
            "what", "how", "why", "which", "explain", "does", "do", "can", "could",
            "is", "are", "the", "between", "difference", "about", "when", "where",
            "meaning", "purpose", "describe", "write", "make", "create", "build", "fix",
            "please", "give", "show", "code", "app", "help", "solve", "tell", "me"
        }
        return len(words & en_words) > 0

    def _clean_context(
        self,
        contexts: list,
    ) -> list:
        """
        Remove empty and duplicate evidence, and clean severed leading lowercase fragments.
        """

        cleaned = []
        seen = set()

        for document in contexts or []:

            content = (
                getattr(
                    document,
                    "page_content",
                    "",
                )
                or ""
            ).strip()

            if not content:
                continue

            # Strip contextual header prefixes like 'Track > Lesson > Section' or 'Lesson: ...'
            content = re.sub(r"^(?:[A-Za-z0-9_\s]+\s*>\s*[A-Za-z0-9_\s]+\s*>\s*[^\n]*\n*)+", "", content).strip()
            content = re.sub(r"^(?:Lesson:[^\n]*\n*|Section:[^\n]*\n*)+", "", content).strip()
            # Strip orphan severed sentence fragments starting with a lowercase letter from slide splits
            content = re.sub(r"^[a-z][^.!?\n]*[.!?]\s*", "", content).strip()
            # Strip slide worksheet blank lines (e.g. lines containing 3 or more underscores)
            content = re.sub(r"(?mi)^[^\n]*_{3,}[^\n]*\n*", "", content)
            content = re.sub(r"_{3,}", "", content)
            content = re.sub(r"\n{3,}", "\n\n", content).strip()
            if not content:
                continue

            metadata = (
                getattr(
                    document,
                    "metadata",
                    {},
                )
                or {}
            )

            metadata_items = tuple(
                sorted(
                    (
                        str(key),
                        str(value),
                    )
                    for key, value
                    in metadata.items()
                )
            )

            key = (
                content,
                metadata_items,
            )

            if key in seen:
                continue

            seen.add(key)

            try:
                document.page_content = content
            except Exception:
                pass
            cleaned.append(document)

        return cleaned

    def build(
        self,
        question: str,
        contexts: list,
        max_context_chars: int = 4000,
    ) -> str:

        contexts = self._clean_context(contexts)
        is_en = self._is_english(question)

        if not contexts:
            context_text = (
                "No relevant lesson evidence is available."
                if is_en
                else "Tidak ada referensi materi yang tersedia."
            )
        else:
            parts = []
            total_chars = 0
            for index, document in enumerate(contexts, start=1):
                metadata = getattr(document, "metadata", {}) or {}
                raw_source = metadata.get("source", "")
                from pathlib import Path
                default_mod_name = "Syllabus Module" if is_en else "Modul Silabus"
                module_name = Path(raw_source).name if raw_source else default_mod_name
                lesson  = metadata.get("lesson", "Unknown")
                page    = metadata.get("page", "Unknown")
                content = (getattr(document, "page_content", "") or "").strip()

                # Truncate individual chunks if needed to stay within budget
                remaining = max_context_chars - total_chars
                if remaining <= 0:
                    logger.debug("Context budget exhausted at chunk %d — skipping remaining.", index)
                    break
                if len(content) > remaining:
                    content = content[:remaining] + "..."
                    logger.debug("Chunk %d truncated to fit context budget.", index)

                label_materi = f"Material {index}" if is_en else f"Materi {index}"
                label_modul = "Module" if is_en else "Modul"
                label_page = "Page" if is_en else "Hal."

                piece = f"""[{label_materi} | {label_modul}: {module_name} | {lesson} - {label_page} {page}]
{content}""".strip()
                parts.append(piece)
                total_chars += len(piece)

            context_text = "\n\n".join(parts)

        ref_header = "Reference Material:" if is_en else "Referensi Materi:"
        q_header = "Question:" if is_en else "Pertanyaan:"
        a_header = "Answer:" if is_en else "Jawaban:"
        system_prompt = self.SYSTEM_PROMPT_EN if is_en else self.SYSTEM_PROMPT_ID

        q_instruction = (
            "Write a concise, clear, and direct answer strictly based on the reference material above:"
            if is_en
            else "Tuliskan jawaban yang padat, jelas, dan akurat langsung berdasarkan referensi materi di atas:"
        )

        return f"""{system_prompt}

{ref_header}
{context_text}

{q_header} {question}
{q_instruction}
{a_header}""".strip()
