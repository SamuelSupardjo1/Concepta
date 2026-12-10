"""
app.py
======
CONCEPTA - Intelligent Learning Assistant for Programming Theory
Desain UI Modern, Rapi & Elegan berbasis Streamlit

Fitur:
1. Sesi Tanya Jawab (Chat Assistant) dengan Evidence Validation & Dynamic Lexical Grounding
2. Basis Pengetahuan (Knowledge Base) dengan Structure Chunking & Katalog 9 Modul Silabus
3. Panduan Penggunaan & Batasan Sistem (User Guide & Boundaries)
4. Riwayat Percakapan Terintegrasi di Sidebar

Jalankan dengan perintah:
    streamlit run app.py
    atau
    streamlit run src/app.py
"""

import os
import sys
import time
from datetime import datetime
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

# Daftarkan root project ke sys.path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import streamlit as st
import pandas as pd
import html

from src.config import (
    PROD_DB_DIR,
    PROD_COLLECTION,
    LLM_MODEL,
    LLM_TEMPERATURE,
    LLM_NUM_PREDICT,
    LLM_REPEAT_PENALTY,
    LLM_REPEAT_LAST_N,
    LLM_TOP_P,
    RETRIEVER_TOP_K,
    RETRIEVER_CANDIDATE_K,
    RETRIEVER_MIN_RELEVANCE,
    get_config,
)
from src.storage.db_initializer import ensure_db_ready
from src.storage.embedding import EmbeddingModel
from src.storage.vectordb import LessonVectorDB
from src.retrieval.retriever import LessonRetriever
from src.generation.llm import OllamaLLM
from src.utils.text_sanitizer import sanitize_chat_markdown
from src.rag_pipeline import RAGPipeline

# ── 1. KONFIGURASI HALAMAN ───────────────────────────────────────────────────
st.set_page_config(
    page_title="Concepta - Intelligent Learning Assistant",
    page_icon="https://api.iconify.design/lucide:graduation-cap.svg",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── 2. SVG ICONS REUSABLE ───────────────────────────────────────────────────
ICONS = {
    "logo": '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="vertical-align:middle; color:#4F46E5;"><path d="M22 10v6M2 10l10-5 10 5-10 5z"/><path d="M6 12v5c3 3 9 3 12 0v-5"/></svg>',
    "chat": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="vertical-align:middle;"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg>',
    "kb": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="vertical-align:middle;"><path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20"/><path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z"/></svg>',
    "bookmark": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="vertical-align:middle;"><path d="m19 21-7-4-7 4V5a2 2 0 0 1 2-2h10a2 2 0 0 1 2 2v16z"/></svg>',
    "guide": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="vertical-align:middle;"><circle cx="12" cy="12" r="10"/><path d="M12 16v-4"/><path d="M12 8h.01"/></svg>',
    "plus": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" style="vertical-align:middle;"><path d="M12 5v14M5 12h14"/></svg>',
    "trash": '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="vertical-align:middle;"><path d="M3 6h18"/><path d="M19 6v14c0 1-1 2-2 2H7c-1 0-2-1-2-2V6"/><path d="M8 6V4c0-1 1-2 2-2h4c1 0 2 1 2 2v2"/></svg>',
    "search": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="vertical-align:middle;"><circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/></svg>',
    "check": '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="vertical-align:middle; color:#059669;"><polyline points="20 6 9 17 4 12"/></svg>',
    "alert": '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="vertical-align:middle; color:#DC2626;"><circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/></svg>',
    "history": '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="vertical-align:middle;"><circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/></svg>',
}

# ── 3. DYNAMIC COURSE CATALOG (Scanned from Knowledge Base) ──────────────────
from src.config import KNOWLEDGE_BASE_DIR

@st.cache_data(show_spinner=False)
def load_dynamic_course_catalog():
    from pypdf import PdfReader
    catalog = {
        "Semua Modul": {
            "file": None,
            "domain": "All Module",
            "desc": "Pencarian melintasi seluruh buku silabus pembelajaran.",
            "pages": 0,
        }
    }
    kb_path = Path(KNOWLEDGE_BASE_DIR)
    if kb_path.is_dir():
        for pdf_file in sorted(kb_path.glob("*.pdf")):
            stem = pdf_file.stem
            catalog[stem] = {
                "file": pdf_file.name,
                "domain": "Course Module",
                "desc": f"Modul pembelajaran: {stem}",
                "pages": len(PdfReader(str(pdf_file)).pages),
            }
            catalog["Semua Modul"]["pages"] += catalog[stem]["pages"]
    return catalog

COURSE_CATALOG = load_dynamic_course_catalog()

# ── 4. CUSTOM CSS BERSIH & MODERN ───────────────────────────────────────────
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

html, body, [class*="css"], .stApp {
    font-family: 'Plus Jakarta Sans', sans-serif !important;
}

/* Isolasi & Ketahanan Tipografi: Cegah injeksi CSS global dari materi/jawaban merusak styling teks aplikasi */
.stApp p, .stMarkdown p, [data-testid="stChatMessage"] p {
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    color: #1E293B !important;
}

.stApp, [data-testid="stAppViewContainer"], .main, section.main {
    background-color: #FAF8FF !important;
}

[data-testid="stHeader"] {
    background-color: rgba(250, 248, 255, 0.9) !important;
}

code, pre {
    font-family: 'JetBrains Mono', monospace !important;
}

/* Sembunyikan icon link di sebelah judul fitur dan header */
[data-testid="stHeaderActionElements"],
a.header-anchor,
a[data-testid="stHeaderAnchor"],
.st-emotion-cache-15zrgzn,
button[data-testid="stHeaderAction"] {
    display: none !important;
}

/* Sidebar Styling */
[data-testid="stSidebar"],
[data-testid="stSidebar"] > div:first-child,
section[data-testid="stSidebar"] {
    background-color: #EAEDFF !important;
    border-right: 1px solid #D5DCFF !important;
}

/* Sidebar Button Left-Align & Style */
[data-testid="stSidebar"] button {
    text-align: left !important;
    justify-content: flex-start !important;
    display: flex !important;
    align-items: center !important;
    padding-left: 12px !important;
    padding-right: 12px !important;
    border-radius: 8px !important;
}

[data-testid="stSidebar"] button > div,
[data-testid="stSidebar"] button [data-testid="stMarkdownContainer"],
[data-testid="stSidebar"] button p {
    text-align: left !important;
    justify-content: flex-start !important;
    display: flex !important;
    align-items: center !important;
    width: 100% !important;
    margin: 0 !important;
}

[data-testid="stSidebar"] button span[data-testid="stIconMaterial"] {
    margin-right: 8px !important;
    display: inline-flex !important;
    align-items: center !important;
    flex-shrink: 0 !important;
}

[data-testid="stSidebar"] button[kind="primary"],
[data-testid="stSidebar"] [data-testid="stBaseButton-primary"],
[data-testid="stSidebar"] [data-testid="baseButton-primary"] {
    background: linear-gradient(135deg, #4F46E5 0%, #4338CA 100%) !important;
    color: #FFFFFF !important;
    border: none !important;
    box-shadow: 0 2px 8px rgba(79, 70, 229, 0.2) !important;
}

[data-testid="stSidebar"] button[kind="primary"] p,
[data-testid="stSidebar"] [data-testid="stBaseButton-primary"] p,
[data-testid="stSidebar"] [data-testid="baseButton-primary"] p {
    color: #FFFFFF !important;
    font-weight: 700 !important;
}

[data-testid="stSidebar"] button[kind="primary"] span,
[data-testid="stSidebar"] [data-testid="stBaseButton-primary"] span,
[data-testid="stSidebar"] [data-testid="baseButton-primary"] span {
    color: #FFFFFF !important;
}

/* Tombol Percakapan Baru (Warna Dark Slate / Midnight Black agar kontras & tidak dobel dengan menu aktif) */
[data-testid="stSidebar"] div.st-key-btn_new_chat button,
[data-testid="stSidebar"] [class*="st-key-btn_new_chat"] button,
div.st-key-btn_new_chat button,
[class*="st-key-btn_new_chat"] button {
    background: #0F172A !important;
    color: #FFFFFF !important;
    border: 1px solid #1E293B !important;
    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.25) !important;
}

[data-testid="stSidebar"] div.st-key-btn_new_chat button:hover,
[data-testid="stSidebar"] [class*="st-key-btn_new_chat"] button:hover,
div.st-key-btn_new_chat button:hover,
[class*="st-key-btn_new_chat"] button:hover {
    background: #1E293B !important;
    border-color: #334155 !important;
}

[data-testid="stSidebar"] div.st-key-btn_new_chat button p,
[data-testid="stSidebar"] [class*="st-key-btn_new_chat"] button p,
[data-testid="stSidebar"] div.st-key-btn_new_chat button span,
[data-testid="stSidebar"] [class*="st-key-btn_new_chat"] button span,
div.st-key-btn_new_chat button p,
[class*="st-key-btn_new_chat"] button p,
div.st-key-btn_new_chat button span,
[class*="st-key-btn_new_chat"] button span {
    color: #FFFFFF !important;
}

[data-testid="stSidebar"] button[kind="secondary"],
[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"],
[data-testid="stSidebar"] [data-testid="baseButton-secondary"] {
    background-color: transparent !important;
    color: #334155 !important;
    border: 1px solid transparent !important;
    font-weight: 600 !important;
}

[data-testid="stSidebar"] button[kind="secondary"] span,
[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"] span,
[data-testid="stSidebar"] [data-testid="baseButton-secondary"] span {
    color: #64748B !important;
}

[data-testid="stSidebar"] button[kind="secondary"]:hover,
[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"]:hover,
[data-testid="stSidebar"] [data-testid="baseButton-secondary"]:hover {
    background-color: #DCE2FF !important;
    color: #4338CA !important;
    border-color: #C7D2FE !important;
}

[data-testid="stSidebar"] button[kind="secondary"]:hover p,
[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"]:hover p,
[data-testid="stSidebar"] [data-testid="baseButton-secondary"]:hover p,
[data-testid="stSidebar"] button[kind="secondary"]:hover span,
[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"]:hover span,
[data-testid="stSidebar"] [data-testid="baseButton-secondary"]:hover span {
    color: #4338CA !important;
}

/* Badges */
.badge-grounded {
    background-color: #ECFDF5;
    color: #059669;
    border: 1px solid #A7F3D0;
    padding: 2px 8px;
    border-radius: 6px;
    font-size: 11px;
    font-weight: 700;
    display: inline-block;
}

.badge-guardrail {
    background-color: #FEF2F2;
    color: #DC2626;
    border: 1px solid #FECACA;
    padding: 2px 8px;
    border-radius: 6px;
    font-size: 11px;
    font-weight: 700;
    display: inline-block;
}

.badge-fallback {
    background-color: #FFFBEB;
    color: #D97706;
    border: 1px solid #FDE68A;
    padding: 2px 8px;
    border-radius: 6px;
    font-size: 11px;
    font-weight: 700;
    display: inline-block;
}

.badge-domain {
    background-color: #EEF2FF;
    color: #4338CA;
    border: 1px solid #C7D2FE;
    padding: 3px 10px;
    border-radius: 6px;
    font-size: 11.5px;
    font-weight: 700;
    display: inline-block;
}

/* Card Styling */
.clean-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 18px;
    box-shadow: 0 1px 3px rgba(0,0,0,0.02);
    margin-bottom: 14px;
}
</style>
"""
st.html(CUSTOM_CSS)


# ── 5. BACKEND PIPELINE & CACHING ───────────────────────────────────────────
@st.cache_resource(show_spinner="Menyiapkan Basis Pengetahuan...")
def init_system(_cache_ver: str = "v4.4_css_sanitization_fix"):
    import importlib
    import src.config as _config_mod
    import src.generation.prompt as _prompt_mod
    import src.retrieval.retriever as _retriever_mod
    import src.generation.llm as _llm_mod
    import src.generation.generator as _gen_mod
    import src.validation.validator as _val_mod
    import src.rag_pipeline as _rag_mod

    importlib.reload(_config_mod)
    importlib.reload(_prompt_mod)
    importlib.reload(_retriever_mod)
    importlib.reload(_llm_mod)
    importlib.reload(_gen_mod)
    importlib.reload(_val_mod)
    importlib.reload(_rag_mod)

    ensure_db_ready(force=False)
    embedder = EmbeddingModel()
    vectordb = LessonVectorDB(
        embedding_model=embedder.model,
        persist_directory=PROD_DB_DIR,
        collection_name=PROD_COLLECTION,
    )
    llm = OllamaLLM(
        model=LLM_MODEL,
        temperature=LLM_TEMPERATURE,
        num_predict=LLM_NUM_PREDICT,
        repeat_penalty=LLM_REPEAT_PENALTY,
        repeat_last_n=LLM_REPEAT_LAST_N,
        top_p=LLM_TOP_P,
    )
    retriever = LessonRetriever(
        vectordb=vectordb,
        top_k=RETRIEVER_TOP_K,
        candidate_k=RETRIEVER_CANDIDATE_K,
    )
    pipeline = _rag_mod.RAGPipeline(
        retriever=retriever,
    )
    return pipeline, llm, vectordb, retriever


# ── 6. SESSION STATE MANAGEMENT ──────────────────────────────────────────────
catalog_keys = list(COURSE_CATALOG.keys())

def _build_greeting_message(module_key: str) -> dict:
    total_modules = len([k for k, v in COURSE_CATALOG.items() if v.get("file") is not None])
    if module_key == "Semua Modul" or COURSE_CATALOG.get(module_key, {}).get("file") is None:
        content = f"Halo! Saya **Concepta**, asisten pembelajaran cerdas untuk teori pemrograman. Saya menjawab pertanyaan konseptual Anda secara murni berlandaskan {total_modules} modul."
    else:
        content = f"Halo! Saya **Concepta**, asisten pembelajaran cerdas untuk teori pemrograman. Saya menjawab pertanyaan konseptual Anda secara murni berlandaskan modul **{module_key}**."

    return {
        "role": "assistant",
        "content": content,
        "evidence": [],
        "status": "SUCCESS",
        "metrics": None,
        "timestamp": datetime.now().strftime("%H:%M"),
    }

if "current_view" not in st.session_state:
    st.session_state.current_view = "chat"

if "active_module_key" not in st.session_state or st.session_state.active_module_key not in COURSE_CATALOG:
    st.session_state.active_module_key = catalog_keys[0]

if "chat_history_archive" not in st.session_state:
    st.session_state.chat_history_archive = []

if "messages" not in st.session_state:
    st.session_state.messages = [_build_greeting_message(st.session_state.active_module_key)]


@st.cache_data(ttl=15, show_spinner=False)
def check_ollama_status(_llm):
    return _llm.health_check() if _llm else False


pipeline, llm, vectordb, retriever = init_system()
is_ollama_online = check_ollama_status(llm)


# ── 7. SIDEBAR NAVIGATION ───────────────────────────────────────────────────
def _switch_to_module(new_module: str):
    old_module = st.session_state.get("active_module_key")
    if new_module != old_module:
        user_msgs = [m for m in st.session_state.get("messages", []) if m["role"] == "user"]
        if user_msgs:
            first_q = user_msgs[0]["content"]
            st.session_state.chat_history_archive.append({
                "id": len(st.session_state.chat_history_archive) + 1,
                "title": (first_q[:28] + "...") if len(first_q) > 28 else first_q,
                "date": datetime.now().strftime("%d %b %Y, %H:%M"),
                "messages": list(st.session_state.messages),
                "module": old_module,
            })
        st.session_state.active_module_key = new_module
        st.session_state.sidebar_mod_selector = new_module
        st.session_state.messages = [_build_greeting_message(new_module)]
    if st.session_state.current_view not in ["chat", "chat_chunks"]:
        st.session_state.current_view = "chat"


def _start_new_chat():
    user_msgs = [m for m in st.session_state.messages if m["role"] == "user"]
    if user_msgs:
        first_q = user_msgs[0]["content"]
        st.session_state.chat_history_archive.append({
            "id": len(st.session_state.chat_history_archive) + 1,
            "title": (first_q[:28] + "...") if len(first_q) > 28 else first_q,
            "date": datetime.now().strftime("%d %b %Y, %H:%M"),
            "messages": list(st.session_state.messages),
            "module": st.session_state.active_module_key,
        })
    st.session_state.messages = [_build_greeting_message(st.session_state.active_module_key)]
    if st.session_state.current_view not in ["chat", "chat_chunks"]:
        st.session_state.current_view = "chat"


def _change_view(new_view):
    st.session_state.current_view = new_view


def _change_module():
    if "sidebar_mod_selector" in st.session_state:
        _switch_to_module(st.session_state.sidebar_mod_selector)


def _restore_session(archive_idx):
    if 0 <= archive_idx < len(st.session_state.chat_history_archive):
        item = st.session_state.chat_history_archive[archive_idx]
        st.session_state.messages = list(item["messages"])
        st.session_state.active_module_key = item["module"]
        st.session_state.sidebar_mod_selector = item["module"]
        if st.session_state.current_view not in ["chat", "chat_chunks"]:
            st.session_state.current_view = "chat"


with st.sidebar:
    # Header Brand
    st.markdown(
        f"""
        <div style="display:flex; align-items:center; gap:10px; margin-bottom:16px;">
            <div style="width:38px; height:38px; background:#FFFFFF; border-radius:10px; display:flex; align-items:center; justify-content:center; border:1px solid #D5DCFF; box-shadow:0 1px 3px rgba(0,0,0,0.05);">
                {ICONS['logo']}
            </div>
            <div>
                <div style="margin:0; color:#3730A3; font-weight:800; font-size:18px; line-height:1.1;">Concepta</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Tombol + Percakapan Baru (Instant Callback)
    st.button(
        "Percakapan Baru",
        icon=":material/add:",
        key="btn_new_chat",
        type="primary",
        use_container_width=True,
        on_click=_start_new_chat,
    )

    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)

    # Menu Navigasi Utama (Instant Callback - tanpa double rerun)
    nav_items = [
        ("chat", "Sesi Tanya Jawab", ":material/chat:"),
        ("chat_chunks", "Sesi Tanya Jawab (Detail Chunk)", ":material/manage_search:"),
        ("kb", "Basis Pengetahuan", ":material/menu_book:"),
        ("guide", "Panduan Penggunaan", ":material/help:"),
    ]

    for view_key, view_label, view_icon in nav_items:
        is_active = (st.session_state.current_view == view_key)
        btn_type = "primary" if is_active else "secondary"
        st.button(
            view_label,
            icon=view_icon,
            key=f"nav_{view_key}",
            type=btn_type,
            use_container_width=True,
            on_click=_change_view,
            args=(view_key,),
        )

    st.markdown("---")

    # Filter Modul Materi (Instant Callback)
    st.markdown("<span style='font-size:11px; font-weight:800; color:#4338CA;'>FILTER RETRIEVAL MODUL:</span>", unsafe_allow_html=True)
    curr_mod_idx = catalog_keys.index(st.session_state.active_module_key) if st.session_state.active_module_key in catalog_keys else 0

    st.selectbox(
        "Pilih Modul:",
        options=catalog_keys,
        index=curr_mod_idx,
        key="sidebar_mod_selector",
        on_change=_change_module,
        label_visibility="collapsed",
    )

    # Sinkronisasi filter modul aktif
    if "sidebar_mod_selector" in st.session_state and st.session_state.sidebar_mod_selector in COURSE_CATALOG:
        st.session_state.active_module_key = st.session_state.sidebar_mod_selector

    active_file_filter = COURSE_CATALOG[st.session_state.active_module_key]["file"]


    # Riwayat Sesi Terintegrasi di Sidebar (Instant Callback)
    if st.session_state.chat_history_archive:
        st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
        st.markdown("<span style='font-size:11px; font-weight:800; color:#64748B;'>RIWAYAT SESI SEBELUMNYA:</span>", unsafe_allow_html=True)
        for idx, item in enumerate(reversed(st.session_state.chat_history_archive)):
            real_idx = len(st.session_state.chat_history_archive) - 1 - idx
            st.button(
                f"{item['title']}",
                icon=":material/history:",
                key=f"hist_btn_{real_idx}",
                use_container_width=True,
                on_click=_restore_session,
                args=(real_idx,),
            )


# ── 8. HEADER UTAMA KONTEN ──────────────────────────────────────────────────
mod_info = COURSE_CATALOG[st.session_state.active_module_key]
view_titles = {
    "chat": "Sesi Tanya Jawab",
    "chat_chunks": "Sesi Tanya Jawab (Detail Chunk)",
    "kb": "Basis Pengetahuan",
    "guide": "Panduan Penggunaan & Batasan Sistem",
}
curr_title = view_titles.get(st.session_state.current_view, "Concepta")

h_col1, h_col2 = st.columns([0.75, 0.25])
with h_col1:
    mode_badge = "<span class='badge-grounded' style='font-size:11px;'>Mode Inspeksi Chunk</span>" if st.session_state.current_view == "chat_chunks" else ""
    st.markdown(
        f"""
        <div style="display:flex; align-items:center; gap:10px; margin-bottom:8px;">
            <div style="margin:0; color:#1E293B; font-weight:800; font-size:20px;">{curr_title}</div>
            <span class="badge-domain">{mod_info['domain']}</span>
            {mode_badge}
        </div>
        """,
        unsafe_allow_html=True,
    )

st.divider()


# ── 9. VIEW ROUTER ──────────────────────────────────────────────────────────

# =============================================================================
# VIEW 1 & 2: CHAT SESSIONS (SESI TANYA JAWAB & DETAIL CHUNK)
# =============================================================================
if st.session_state.current_view in ["chat", "chat_chunks"]:
    is_detail_mode = (st.session_state.current_view == "chat_chunks")


    # Render daftar pesan chat dengan st.chat_message (bersih, tanpa raw HTML leak)
    for i, msg in enumerate(st.session_state.messages):
        if msg["role"] == "user":
            with st.chat_message("user", avatar=None):
                st.markdown(f"**{sanitize_chat_markdown(msg['content'])}**")
        else:
            with st.chat_message("assistant", avatar=None):
                # Header status dengan badge teks bersih
                badge_html = ""
                if msg.get("status") == "GUARDRAIL":
                    badge_html = "<span class='badge-guardrail'>Guardrail Terpicu</span>"
                elif msg.get("status") == "FALLBACK" or pipeline._is_fallback_response(msg.get("content", "")):
                    badge_html = "<span class='badge-fallback'>Materi Tidak Tersedia</span>"
                elif msg.get("status") == "WEAK_GROUNDING":
                    badge_html = f"<span class='badge-fallback'>Verifikasi Lemah ({len(msg.get('evidence', []))} Chunk)</span>"
                elif msg.get("evidence"):
                    badge_html = f"<span class='badge-grounded'>Terverifikasi ({len(msg['evidence'])} Chunk)</span>"

                timestamp = msg.get("timestamp", "")
                st.markdown(
                    f"<span style='font-size:13px; font-weight:700; color:#1E293B;'>Concepta</span> &nbsp; {badge_html} &nbsp; <span style='font-size:11px; color:#94A3B8;'>• {timestamp}</span>",
                    unsafe_allow_html=True
                )
                
                # Isi pesan (aman dari kebocoran CSS/HTML global)
                st.markdown(sanitize_chat_markdown(msg["content"]))

                # Guardrail Card jika terpicu
                if msg.get("status") == "GUARDRAIL":
                    if pipeline._is_english(msg.get("content", "")):
                        st.warning("Concepta refuses instant code solutions to protect students' independent learning. Please explore the underlying logic and concepts first.")
                    else:
                        st.warning("Concepta menolak pemberian solusi kode instan untuk menjaga pemahaman mandiri siswa. Silakan pelajari logika dan konsep teorinya terlebih dahulu.")

                # Evidence References (Detail Chunk atau Ringkasan Rujukan)
                evidence = msg.get("evidence") or []
                is_fallback_or_guardrail = (
                    msg.get("status") in ["FALLBACK", "GUARDRAIL"]
                    or pipeline._is_fallback_response(msg.get("content", ""))
                )
                if evidence and not is_fallback_or_guardrail:
                    if is_detail_mode:
                        # ---------------------------------------------------------
                        # Tampilan Detail Chunk Lengkap (Chunk Inspector)
                        # ---------------------------------------------------------
                        with st.expander(f"Detail & Potongan Teks Chunk ({len(evidence)} Chunks)", expanded=True):
                            st.markdown(
                                f"""
                                <div style="font-size:11.5px; color:#475569; margin-bottom:12px; background:#F8FAFC; padding:8px 12px; border-radius:6px; border:1px solid #E2E8F0;">
                                    <strong>Modul Filter:</strong> {st.session_state.active_module_key} &nbsp;|&nbsp;
                                    <strong>Total Chunk Terambil:</strong> {len(evidence)} Chunks &nbsp;|&nbsp;
                                    <strong>Status Grounding:</strong> {'<span style="color:#059669; font-weight:700;">Terverifikasi Lolos Lexical Validation</span>' if msg.get('grounding_quality') == 'LEXICAL' else '<span style="color:#D97706; font-weight:700;">Verifikasi Lemah (Hanya Semantic Distance)</span>' if msg.get('grounding_quality') == 'SEMANTIC' else '<span style="color:#DC2626; font-weight:700;">Grounding Ditolak / Tidak Terverifikasi</span>' if msg.get('status') == 'FALLBACK' or msg.get('grounding_quality') == 'FAILED' else '<span style="color:#059669; font-weight:700;">Terverifikasi</span>'}
                                </div>
                                """,
                                unsafe_allow_html=True
                            )
                            for c_idx, doc in enumerate(evidence, start=1):
                                meta = getattr(doc, "metadata", {}) or {}
                                raw_src = meta.get("source", "")
                                fname = Path(raw_src).name if raw_src else "Modul Silabus"
                                book_title = fname
                                for c_title, c_info in COURSE_CATALOG.items():
                                    if c_info.get("file") and c_info["file"].lower() == fname.lower():
                                        book_title = c_title
                                        break
                                
                                page_val = meta.get("page", "-")
                                lesson_val = meta.get("lesson", "-")
                                section_val = meta.get("section", "-")
                                chunk_id = meta.get("chunk_id", f"chunk-{c_idx}")
                                relevance = meta.get("relevance") or meta.get("hybrid_score")
                                distance = meta.get("distance")
                                content_text = (getattr(doc, "page_content", "") or "").strip()
                                word_count = len(content_text.split())
                                char_count = len(content_text)

                                safe_book_title = html.escape(str(book_title))
                                safe_page_val = html.escape(str(page_val))
                                safe_chunk_id = html.escape(str(chunk_id))
                                safe_lesson_val = html.escape(str(lesson_val))
                                safe_section_val = html.escape(str(section_val))
                                safe_content_text = html.escape(content_text)

                                rel_badge = f"<span style='background:#EFF6FF; color:#1D4ED8; font-weight:700; padding:2px 7px; border-radius:5px; font-size:11px; border:1px solid #BFDBFE;'>Relevance: {relevance:.3f}</span>" if relevance is not None else ""
                                dist_badge = f"<span style='background:#F1F5F9; color:#475569; font-weight:600; padding:2px 7px; border-radius:5px; font-size:11px;'>Dist: {distance:.3f}</span>" if distance is not None else ""

                                st.markdown(
                                    f"""
                                    <div style="background:#FFFFFF; border:1px solid #CBD5E1; border-left:4px solid #4338CA; border-radius:8px; padding:12px 14px; margin-bottom:12px; box-shadow:0 1px 3px rgba(0,0,0,0.03);">
                                        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:6px; margin-bottom:6px;">
                                            <span style="font-weight:800; font-size:13px; color:#1E293B;">Chunk #{c_idx} — {safe_book_title} (Hal. {safe_page_val})</span>
                                            <div>
                                                {rel_badge}
                                                {dist_badge}
                                            </div>
                                        </div>
                                        <div style="font-size:11px; color:#64748B; margin-bottom:8px; display:flex; flex-wrap:wrap; gap:10px;">
                                            <span><strong>ID:</strong> {safe_chunk_id}</span>
                                            <span><strong>Lesson:</strong> {safe_lesson_val}</span>
                                            <span><strong>Section:</strong> {safe_section_val}</span>
                                            <span><strong>Panjang:</strong> {word_count} kata ({char_count} char)</span>
                                        </div>
                                        <div style="background:#F8FAFC; border:1px solid #E2E8F0; border-radius:6px; padding:10px 12px; font-size:12px; line-height:1.55; color:#334155; font-family:'JetBrains Mono', Consolas, monospace; white-space:pre-wrap;">{safe_content_text}</div>
                                    </div>
                                    """,
                                    unsafe_allow_html=True
                                )
                    else:
                        # ---------------------------------------------------------
                        # Tampilan Ringkasan Rujukan Materi (Mode Chat Standar)
                        # ---------------------------------------------------------
                        with st.expander("Rujukan Materi", expanded=False):
                            grouped_sources = {}
                            for doc in evidence:
                                meta = getattr(doc, "metadata", {}) or {}
                                raw_src = meta.get("source", "")
                                fname = Path(raw_src).name if raw_src else "Modul Silabus"

                                # Tampilkan nama modul yang mudah dibaca
                                book_title = fname
                                for c_title, c_info in COURSE_CATALOG.items():
                                    if c_info.get("file") and c_info["file"].lower() == fname.lower():
                                        book_title = c_title
                                        break

                                page_val = meta.get("page")
                                page_str = str(page_val) if page_val is not None else "-"

                                if book_title not in grouped_sources:
                                    grouped_sources[book_title] = []
                                if page_str not in grouped_sources[book_title]:
                                    grouped_sources[book_title].append(page_str)

                            for book, pages in grouped_sources.items():
                                sorted_pages = sorted(pages, key=lambda x: int(x) if x.isdigit() else 9999)
                                page_text = ", ".join(sorted_pages)
                                st.markdown(f"• **Modul:** {book} &nbsp;—&nbsp; **Halaman:** {page_text}")

                # Metrics Latensi
                if i > 0:
                    metrics = msg.get("metrics")
                    if metrics:
                        st.caption(f"Latensi: {metrics.get('latency', 0):.2f}s")

    # Input Bar Bawah
    user_prompt = st.chat_input("Tanyakan konsep, fungsi, atau teori pemrograman...")

    if user_prompt:
        st.session_state.messages.append({
            "role": "user",
            "content": user_prompt,
            "timestamp": datetime.now().strftime("%H:%M"),
        })

        # Tampilkan bubble pengguna secara instan di UI
        with st.chat_message("user", avatar=None):
            st.markdown(f"**{sanitize_chat_markdown(user_prompt)}**")

        t0 = time.perf_counter()

        with st.chat_message("assistant", avatar=None):
            sp_text = "Mencari referensi modul & menyusun jawaban terverifikasi..."
            with st.spinner(sp_text):
                res = pipeline.generate_answer(
                    user_prompt,
                    source_filter=active_file_filter,
                )
                if isinstance(res, (tuple, list)) and len(res) == 5:
                    answer, docs, in_tokens, out_tokens, val_meta = res
                elif isinstance(res, (tuple, list)) and len(res) == 4:
                    answer, docs, in_tokens, out_tokens = res
                    val_meta = {"status": "valid"}
                elif isinstance(res, (tuple, list)) and len(res) >= 2:
                    answer, docs = res[0], res[1]
                    in_tokens, out_tokens, val_meta = 0, 0, {"status": "valid"}
                else:
                    answer, docs, in_tokens, out_tokens, val_meta = str(res), [], 0, 0, {}

            safe_answer = sanitize_chat_markdown(answer)
            st.markdown(safe_answer)

            meta_status = val_meta.get("status", "valid")
            if meta_status == "guardrail_rejected":
                status = "GUARDRAIL"
                mode = "Pedagogical Guardrail"
                grounding_quality = "GUARDRAIL"
            elif meta_status in ["abstained", "abstain_no_candidates"] or pipeline._is_fallback_response(answer):
                status = "FALLBACK"
                mode = "Calibrated Abstain"
                grounding_quality = "NONE"
            elif meta_status == "multi_module_synthesized":
                status = "SUCCESS"
                mode = "Multi-Module Synthesis"
                grounding_quality = "VERIFIED"
            else:
                status = "SUCCESS" if meta_status == "valid" else "WEAK_GROUNDING"
                mode = "Structure Retrieval QA" if (val_meta.get("fallback_to_structure_qa") or val_meta.get("fallback_to_extractive")) else "Generatif LLM (Qwen 1.5B)"
                grounding_quality = "VERIFIED" if meta_status == "valid" else "SEMANTIC"

        latency = time.perf_counter() - t0

        is_fallback_res = (
            status in ["FALLBACK", "GUARDRAIL"]
            or meta_status in ["abstained", "guardrail_rejected", "abstain_no_candidates"]
            or pipeline._is_fallback_response(answer)
        )
        st.session_state.messages.append({
            "role": "assistant",
            "content": safe_answer,
            "evidence": [] if is_fallback_res else docs,
            "status": "FALLBACK" if is_fallback_res and status != "GUARDRAIL" else status,
            "grounding_quality": grounding_quality if 'grounding_quality' in dir() else "UNKNOWN",
            "metrics": {"latency": latency, "mode": mode},
            "timestamp": datetime.now().strftime("%H:%M"),
        })
        st.rerun()

    st.markdown(
        """
        <div style="text-align:center; color:#64748B; font-size:11.5px; margin-top:24px; line-height:1.5;">
            <strong>Concepta can make mistakes.</strong> Pastikan selalu memverifikasi penjelasan melalui rujukan materi modul resmi.<br>
        </div>
        """,
        unsafe_allow_html=True,
    )


# =============================================================================
# VIEW 2: KNOWLEDGE BASE (BASIS PENGETAHUAN)
# =============================================================================
elif st.session_state.current_view == "kb":
    st.caption("Pusat materi kurikulum: 9 modul silabus digital diurai menggunakan metode Structure Chunking berbasis hierarki bab & blok teori.")

    m_cols = st.columns(2)
    for i, (m_name, m_data) in enumerate(COURSE_CATALOG.items()):
        col = m_cols[i % 2]
        with col:
            st.markdown(
                f"""
                <div class="clean-card">
                    <div style="display:flex; align-items:center; justify-content:space-between; margin-bottom:8px;">
                        <div style="font-weight:700; color:#1E293B; font-size:15px;">{m_name}</div>
                        <span class="badge-domain">{m_data['domain']}</span>
                    </div>
                    <div style="font-size:13px; color:#64748B; min-height:40px;">{m_data['desc']}</div>
                    <div style="font-size:12px; font-weight:600; color:#0EA5E9; margin-top:8px;">Dokumen: {m_data['file'] or 'Multi-File 9 Modul'} ({m_data['pages']} Hal)</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            # on_click runs before the sidebar selectbox is rebuilt, so its key can be updated
            st.button(
                f"Fokuskan ke {m_name}",
                key=f"kb_focus_{i}",
                width="stretch",
                on_click=_switch_to_module,
                args=(m_name,),
            )


# =============================================================================
# VIEW 3: USER GUIDE & BOUNDARIES (PANDUAN PENGGUNAAN & BATASAN SISTEM)
# =============================================================================
elif st.session_state.current_view == "guide":
    st.caption("Panduan operasional komprehensif, navigasi fitur antarmuka, dan batasan teknis pedagogis CONCEPTA.")

    # Baris 1: Tata Cara Penggunaan & Mekanisme Modul
    g_col1, g_col2 = st.columns(2)

    with g_col1:
        st.markdown(
            """
            <div class="clean-card">
                <div style="display:flex; align-items:center; gap:8px; margin-bottom:12px;">
                    <span style="font-size:18px;">📘</span>
                    <h4 style="margin:0; color:#3730A3; font-size:16px;">Alur Kerja & Operasional Penggunaan</h4>
                </div>
                <ol style="font-size:13px; line-height:1.75; padding-left:20px; color:#334155; margin-bottom:0;">
                    <li><strong>Pilih Modul Pembelajaran:</strong>
                        <br>Gunakan dropdown <em>FILTER RETRIEVAL MODUL</em> di sidebar atau klik tombol <em>Fokuskan ke Modul</em> pada menu Basis Pengetahuan. Pencarian dapat diarahkan ke modul spesifik atau mode <em>Semua Modul</em> (Global RAG).
                    </li>
                    <li><strong>Reset Obrolan & Sambutan Dinamis:</strong>
                        <br>Saat modul diubah, ruang obrolan otomatis dibersihkan dan dimulai baru. Pesan sambutan Concepta akan menyesuaikan modul yang aktif, sementara percakapan sebelumnya otomatis diarsipkan ke <em>Riwayat Sesi</em>.
                    </li>
                    <li><strong>Ajukan Pertanyaan Konseptual:</strong>
                        <br>Ketikkan pertanyaan teori, alur logika, atau sintaks pemrograman pada kolom chat di bagian bawah. Pertanyaan dapat diajukan dalam Bahasa Indonesia maupun Bahasa Inggris.
                    </li>
                    <li><strong>Sintesis Rangkuman Minim Halusinasi:</strong>
                        <br>Sistem merangkum hingga 3 chunk materi teratas menjadi penjelasan terstruktur yang padat (2–4 kalimat atau bullet list) serta otomatis membersihkan noise teks presentasi slide.
                    </li>
                    <li><strong>Tinjau Rujukan Materi & Halaman:</strong>
                        <br>Buka accordion <em>Rujukan Materi</em> di bawah jawaban terverifikasi untuk melihat daftar modul kurikulum dan nomor halaman fisik sumber referensi.
                    </li>
                </ol>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with g_col2:
        st.markdown(
            """
            <div class="clean-card">
                <div style="display:flex; align-items:center; gap:8px; margin-bottom:12px;">
                    <span style="font-size:18px;">🛡️</span>
                    <h4 style="margin:0; color:#DC2626; font-size:16px;">Batasan Pedagogis & Perlindungan Halusinasi</h4>
                </div>
                <ul style="font-size:13px; line-height:1.75; padding-left:20px; color:#334155; margin-bottom:0;">
                    <li><strong>Pedagogical Guardrail (Bukan Generator Kode Instan):</strong>
                        <br>Sistem menolak permintaan pembuatan kode program siap pakai, pengerjaan tugas/soal ujian instan, dan perbaikan kode otomatis. Tujuannya adalah mendorong pemahaman mandiri dan pemikiran komputasional siswa.
                    </li>
                    <li><strong>Ruang Lingkup Tertutup (9 Buku Kurikulum Resmi):</strong>
                        <br>Sistem hanya memproses informasi dari 9 modul kurikulum resmi (Web Development CSS/HTML/JS, Python, dan AI/OOP). Topik di luar silabus akan memicu respon penolakan resmi (<em>Calibrated Fallback</em>).
                    </li>
                    <li><strong>Verifikasi Relevansi & Keterikatan Konteks (Entailment):</strong>
                        <br>Setiap respon melalui validasi ganda untuk memastikan jawaban didukung secara leksikal dan semantik oleh dokumen materi sebelum ditampilkan ke siswa.
                    </li>
                    <li><strong>Pembersihan Rujukan pada Fallback:</strong>
                        <br>Jika pertanyaan tidak terjawab karena di luar silabus atau terkena guardrail, sistem menyembunyikan accordion rujukan agar tidak menampilkan sitasi yang membingungkan.
                    </li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)

    # Baris 2: Panduan Fitur Navigasi & Indikator Status
    n_col1, n_col2 = st.columns(2)

    with n_col1:
        st.markdown(
            """
            <div class="clean-card">
                <div style="display:flex; align-items:center; gap:8px; margin-bottom:12px;">
                    <span style="font-size:18px;">🧭</span>
                    <h4 style="margin:0; color:#1E293B; font-size:16px;">Navigasi 4 Menu Utama Aplikasi</h4>
                </div>
                <div style="font-size:13px; line-height:1.7; color:#334155;">
                    <div style="margin-bottom:10px;">
                        <strong style="color:#4338CA;">💬 Sesi Tanya Jawab:</strong>
                        <br>Antarmuka obrolan utama untuk siswa belajar konsep pemrograman dengan rangkuman generatif cerdas dan bukti rujukan materi.
                    </div>
                    <div style="margin-bottom:10px;">
                        <strong style="color:#0891B2;">🔍 Sesi Tanya Jawab (Detail Chunk):</strong>
                        <br>Mode transparansi ilmiah untuk meninjau potongan chunk mentah, skor relevansi reranker, jarak vektor, ID chunk, dan metadata hierarki (Lesson & Section).
                    </div>
                    <div style="margin-bottom:10px;">
                        <strong style="color:#059669;">📖 Basis Pengetahuan:</strong>
                        <br>Katalog lengkap 9 modul kurikulum pembelajaran yang berisi ringkasan materi, jumlah halaman, dan tombol fokus cepat.
                    </div>
                    <div>
                        <strong style="color:#6366F1;">❓ Panduan Penggunaan:</strong>
                        <br>Dokumentasi petunjuk interaksi, kebijakan guardrail, dan rincian teknis operasional sistem.
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with n_col2:
        st.markdown(
            """
            <div class="clean-card">
                <div style="display:flex; align-items:center; gap:8px; margin-bottom:12px;">
                    <span style="font-size:18px;">🏷️</span>
                    <h4 style="margin:0; color:#1E293B; font-size:16px;">Memahami Badge Status & Indikator Jawaban</h4>
                </div>
                <div style="font-size:13px; line-height:1.7; color:#334155;">
                    <div style="margin-bottom:10px;">
                        <span class="badge-grounded">Terverifikasi (5 Chunk)</span>
                        <br>Menandakan kueri relevan dengan materi kurikulum dan jawaban berhasil dirangkum berdasarkan bukti teks dokumen yang tervalidasi.
                    </div>
                    <div style="margin-bottom:10px;">
                        <span class="badge-fallback">Materi Tidak Tersedia</span>
                        <br>Menandakan topik yang ditanyakan berada di luar 9 modul kurikulum resmi. Sistem menolak menjawab guna mencegah halusinasi.
                    </div>
                    <div style="margin-bottom:10px;">
                        <span class="badge-guardrail">Guardrail Terpicu</span>
                        <br>Menandakan kueri terdeteksi meminta pembuatan kode instan, script siap pakai, atau pengerjaan otomatis yang melanggar kebijakan pedagogis.
                    </div>
                    <div>
                        <span style="display:inline-block; font-size:11px; background:#F1F5F9; color:#475569; padding:2px 8px; border-radius:4px; font-weight:600;">Latensi: X.XXs</span>
                        <br>Menampilkan waktu respons pemrosesan kueri mulai dari retrieval, reranking, generasi LLM, hingga validasi entailment.
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
