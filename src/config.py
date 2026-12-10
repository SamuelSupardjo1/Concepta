"""
src/config.py
=============
Centralized configuration manager for CONCEPTA RAG.
Reads from config/config.yaml with dynamic fallback and environment variable overrides.
Strictly zero curriculum-specific constants hardcoded here.
"""

import os
from pathlib import Path
from typing import Any, Dict
import yaml
from dotenv import load_dotenv

# ── Base directories ─────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_YAML_PATH = os.path.join(BASE_DIR, "config", "config.yaml")
load_dotenv(os.path.join(BASE_DIR, ".env"))  # optional; values set in the shell still win


def load_yaml_config(path: str = CONFIG_YAML_PATH) -> Dict[str, Any]:
    """Load YAML configuration with fallback defaults."""
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
                if isinstance(data, dict):
                    return data
        except Exception as e:
            print(f"[config.py] Warning: could not parse {path} ({e}). Using defaults.")
    return {}


_CFG = load_yaml_config()

# Helper to retrieve nested keys dynamically
def get_config(key_path: str, default: Any = None) -> Any:
    keys = key_path.split(".")
    curr: Any = _CFG
    for k in keys:
        if isinstance(curr, dict) and k in curr:
            curr = curr[k]
        else:
            return default
    return curr


# ── Paths ────────────────────────────────────────────────────────────
KNOWLEDGE_BASE_DIR = os.path.join(BASE_DIR, get_config("paths.knowledge_base_dir", "knowledge_base"))
CHROMA_DIR = os.path.join(BASE_DIR, get_config("paths.chroma_dir", "data/chroma"))
PROD_DB_DIR = os.path.join(BASE_DIR, get_config("paths.prod_db_dir", "data/chroma/prod"))
PROD_COLLECTION = get_config("paths.prod_collection", "concepta")

BASELINE_DB_DIR = os.path.join(BASE_DIR, get_config("paths.baseline_db_dir", "data/chroma/baseline"))
BASELINE_COLLECTION = get_config("paths.baseline_collection", "baseline")
STRUCTURE_DB_DIR = PROD_DB_DIR
STRUCTURE_COLLECTION = PROD_COLLECTION

GOLDEN_SET_PATH = os.path.join(BASE_DIR, get_config("paths.golden_set_path", "data/golden_set.json"))
EVAL_OUTPUT_DIR = os.path.join(BASE_DIR, get_config("paths.eval_output_dir", "output"))

# ── Models ───────────────────────────────────────────────────────────
EMBEDDING_MODEL_NAME = get_config("models.embedding.name", "intfloat/multilingual-e5-small")
EMBEDDING_DEVICE = get_config("models.embedding.device", "cpu")
EMBEDDING_NORMALIZE = get_config("models.embedding.normalize_embeddings", True)
EMBEDDING_LOCAL_FILES_ONLY = get_config("models.embedding.local_files_only", False)

RERANKER_MODEL_NAME = get_config("models.reranker.name", "BAAI/bge-reranker-v2-m3")
RERANKER_FALLBACK_NAME = get_config("models.reranker.fallback_name", "cross-encoder/ms-marco-MiniLM-L-6-v2")
RERANKER_DEVICE = get_config("models.reranker.device", "cpu")
RERANKER_BATCH_SIZE = int(get_config("models.reranker.batch_size", 16))

LLM_MODEL = os.getenv("LLM_MODEL", get_config("models.llm.model", "qwen2.5:1.5b"))
LLM_BASE_URL = os.getenv("OLLAMA_BASE_URL", get_config("models.llm.base_url", "http://127.0.0.1:11434"))
LLM_TIMEOUT = int(os.getenv("LLM_TIMEOUT", get_config("models.llm.timeout", 120)))
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", get_config("models.llm.temperature", 0.0)))
LLM_NUM_PREDICT = int(os.getenv("LLM_NUM_PREDICT", get_config("models.llm.num_predict", 384)))
LLM_REPEAT_PENALTY = float(os.getenv("LLM_REPEAT_PENALTY", get_config("models.llm.repeat_penalty", 1.2)))
LLM_REPEAT_LAST_N = int(os.getenv("LLM_REPEAT_LAST_N", get_config("models.llm.repeat_last_n", 256)))
LLM_TOP_P = float(os.getenv("LLM_TOP_P", get_config("models.llm.top_p", 0.9)))
LLM_KEEP_ALIVE = os.getenv("LLM_KEEP_ALIVE", get_config("models.llm.keep_alive", "30m"))

# ── Ingestion & Chunking ──────────────────────────────────────────────
BOILERPLATE_FREQ_THRESHOLD = float(get_config("ingestion.boilerplate_frequency_threshold", 0.28))
HEADING_PATTERNS = get_config("ingestion.heading_patterns", [
    r"^(?:meeting|pertemuan)\s+\d+",
    r"^(?:bab|chapter)\s+\d+",
    r"^(?:modul|module)\s+\d+",
    r"^(?:lesson|sesi)\s+\d+",
])
IMPERATIVE_VERBS = get_config("ingestion.imperative_verbs", {})
EXERCISE_MARKERS = get_config("ingestion.exercise_markers", [])
BULLET_MARKERS = get_config("ingestion.bullet_markers", ["-", "*", "•", "+"])
SCREENSHOT_LABEL_MAX_WORDS = int(get_config("ingestion.screenshot_label_max_words", 4))

CHUNK_MIN_WORDS = int(get_config("chunking.min_words", 55))
CHUNK_TARGET_WORDS = int(get_config("chunking.target_words", 160))
CHUNK_MAX_WORDS = int(get_config("chunking.max_words", 350))
SUB_CHUNK_THRESHOLD = int(get_config("chunking.sub_chunk_threshold", 1100))
SUB_CHUNK_SIZE = int(get_config("chunking.sub_chunk_size", 700))
SUB_CHUNK_OVERLAP = int(get_config("chunking.sub_chunk_overlap", 80))
CONTEXT_HEADER_TEMPLATE = get_config("chunking.context_header_template", "{track} > {lesson} > {section}")

# ── Retrieval defaults ────────────────────────────────────────────────
RETRIEVER_CANDIDATE_K = int(get_config("retrieval.candidate_k", 20))
RETRIEVER_TOP_K = int(get_config("retrieval.final_top_k", 5))
RETRIEVER_RRF_K = int(get_config("retrieval.rrf_k", 60))
RETRIEVER_DENSE_WEIGHT = float(get_config("retrieval.dense_weight", 1.0))
RETRIEVER_BM25_WEIGHT = float(get_config("retrieval.bm25_weight", 1.0))

QUERY_EXPANSION_METHOD = get_config("retrieval.query_expansion_method", "corpus_term_expansion")
EXPANSION_TOP_TERMS = int(get_config("retrieval.expansion_top_terms", 3))
EXPANSION_SIMILARITY_THRESHOLD = float(get_config("retrieval.expansion_similarity_threshold", 0.65))

ROUTING_ENABLED = bool(get_config("retrieval.routing.enabled", True))
CENTROID_BOOST_WEIGHT = float(get_config("retrieval.routing.centroid_boost_weight", 0.20))
CONCEPTUAL_EXCLUDE_TYPES = get_config("retrieval.conceptual_exclude_types", ["exercise", "ui_instruction"])

# ── Abstain & Guardrails ──────────────────────────────────────────────
ABSTAIN_RERANKER_THRESHOLD = float(get_config("abstain.reranker_threshold", 0.22))
ABSTAIN_MARGIN_GAP_THRESHOLD = float(get_config("abstain.margin_gap_threshold", 0.04))
ABSTAIN_ENTAILMENT_THRESHOLD = float(get_config("abstain.entailment_threshold", 0.30))

FALLBACK_ANSWER_ID = get_config("abstain.fallback_answer_id", "Informasi tidak ditemukan pada modul pembelajaran kurikulum.")
FALLBACK_ANSWER_EN = get_config("abstain.fallback_answer_en", "Information not found in the curriculum learning modules.")
GUARDRAIL_ANSWER_ID = get_config("abstain.guardrail_answer_id", "Maaf, saya dirancang sebagai asisten teori.")
GUARDRAIL_ANSWER_EN = get_config("abstain.guardrail_answer_en", "Sorry, I am designed as a theory learning assistant.")

# Legacy compatibility constants
RETRIEVER_MAX_DISTANCE = 0.42
RETRIEVER_MIN_RELEVANCE = 0.35

# ── Logging ──────────────────────────────────────────────────────────
LOG_LEVEL = os.getenv("LOG_LEVEL", "WARNING").upper()
