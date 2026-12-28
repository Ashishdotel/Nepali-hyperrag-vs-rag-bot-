"""
config.py — Application Configuration
=======================================
Loads all settings from the .env file using Pydantic BaseSettings.

How it works:
    1. Pydantic reads every field from the .env file automatically.
    2. The @lru_cache() decorator ensures settings are loaded only ONCE
    for the entire lifetime of the server process.
    3. Use `from backend.config import settings` anywhere in the project.

Required environment variables (must be set in .env):
    OLLAMA_API_KEY — Your Ollama API key

Optional environment variables (have defaults):
    OLLAMA_MODEL    — Ollama model to use (default: gemma3:12b)
    DEBUG           — Enable debug mode and auto-reload (default: False)
    PORT            — Server port (default: 8000)
    DATABASE_URL    — SQLite path (default: sqlite:///./data/chatbot.db)
"""

from pydantic_settings import BaseSettings
from pydantic import Field
from functools import lru_cache



class Settings(BaseSettings):

    # --- Ollama ---
    ollama_api_key: str = Field(default="")
    ollama_base_url: str = Field(default="http://127.0.0.1:11434")
    ollama_model: str = Field(default="gemma3:12b")
    ollama_max_tokens: int = Field(default=1024)


    # --- Application ---
    app_name: str = Field(default="Nepali Language Intelligent Chatbot")
    app_version: str = Field(default="1.0.0")
    debug: bool = Field(default=False)

    # --- Server ---
    host: str = Field(default="0.0.0.0")
    port: int = Field(default=8000)

    # --- Memory ---
    max_history_length: int = Field(default=20)

    # --- Database ---
    database_url: str = Field(default="sqlite:///./data/chatbot.db")

    # --- RAG ---
    rag_enabled: bool = Field(default=False)
    rag_chunk_size: int = Field(default=500)
    rag_chunk_overlap: int = Field(default=50)
    rag_top_k: int = Field(default=4)
    rag_embedding_model: str = Field(default="nomic-embed-text")
    documents_dir: str = Field(default="./data/documents")
    vector_store_dir: str = Field(default="./data/vector_store")
    # "sentence": split at the danda (।), ?, ! and ". ", then pack whole
    #             sentences up to rag_chunk_max_words words (Nepali-safe).
    # "token":    the original fixed tiktoken windows (rag_chunk_size and
    #             rag_chunk_overlap); kept for ablation experiments.
    rag_chunk_strategy: str = Field(default="sentence")
    rag_chunk_max_words: int = Field(default=120)
    rag_chunk_overlap_sentences: int = Field(default=1)
    rag_embed_batch_size: int = Field(default=32)
    # Prefix each chunk with its document title before embedding (JSON corpus).
    rag_embed_include_title: bool = Field(default=True)

    # --- Hypergraph retrieval (HyperNepaliRAG) ---
    retrieval_mode: str = Field(default="chunk")   # "chunk" | "hypergraph" | "hybrid"
    hypergraph_top_k: int = Field(default=4)
    hypergraph_expand_hops: int = Field(default=1)
    hypergraph_expand_limit: int = Field(default=2)
    # Where the chatbot's graph is stored. Experiments use their own path.
    hypergraph_path: str = Field(default="./data/hypergraph/hypergraph.json")
    # "basic" (original 11 names + English regex) | "gazetteer" (names from
    # document titles, Nepali endings allowed) | "llm" (fact extraction with
    # gazetteer fallback; slow, used for experiments)
    hypergraph_extractor: str = Field(default="gazetteer")
    # "chunk": an edge reuses its chunk's vector (no extra embedding calls)
    # "edge":  each fact / sentence is embedded on its own (fact-level search)
    hypergraph_edge_vectors: str = Field(default="chunk")
    hypergraph_entity_weight: float = Field(default=0.3)
    # Link each sentence to its document's title entity (JSON corpus)
    hypergraph_link_topic: bool = Field(default=True)
    # LLM extractor only: parallel extraction calls (1 = one at a time, the
    # original behaviour) and optional comma-separated Ollama URLs to spread
    # them over, e.g. one Ollama per GPU. Empty = ollama_base_url.
    hypergraph_extract_workers: int = Field(default=1)
    llm_extract_base_urls: str = Field(default="")
    # LLM extractor only: "raw" keeps entities the corpus does not know (original);
    # "gazetteer" maps fact entities onto corpus titles/aliases and drops the rest.
    hypergraph_llm_entity_mode: str = Field(default="raw")
    # LLM extractor only: also keep each chunk's gazetteer co-occurrence edges.
    hypergraph_llm_add_cooccurrence: bool = Field(default=False)
    # LLM extractor only: when a chunk's facts are unusable (invalid JSON, or no
    # entity found in its evidence), ask once more with a stricter prompt before
    # falling back to co-occurrence. Off by default (earlier indexes unchanged).
    hypergraph_llm_retry_fallback: bool = Field(default=False)

    # --- Hybrid fusion ---
    hybrid_fusion: str = Field(default="rrf")        # "rrf" | "weighted"
    hybrid_rrf_k: int = Field(default=60)
    hybrid_vector_weight: float = Field(default=0.5)  # weighted fusion only

    # --- Generation settings for reproducible experiments ---
    llm_temperature: float = Field(default=0.0)
    llm_seed: int = Field(default=42)

    # --- Experiment storage (kept apart from chatbot data) ---
    eval_store_dir: str = Field(default="./data/eval_store")

    # --- Which document store the chatbot searches ---
    # "eval":   a copy of the experiment index (eval_store/<chatbot_eval_index>),
    #           made once under chatbot_store_dir; uploads are added to the copy,
    #           never to eval_store. Embedding model and RAG=on follow from it.
    # "legacy": the original store (vector_store_dir, hypergraph_path,
    #           rag_embedding_model as set above / in .env).
    chatbot_store: str = Field(default="eval")
    chatbot_eval_index: str = Field(default="bge-m3")
    chatbot_store_dir: str = Field(default="./data/chatbot_store")

    # --- Authentication ---
    secret_key: str = Field(default="change-me-in-production")
    algorithm: str = Field(default="HS256")
    access_token_expire_minutes: int = Field(default=1440)

    # --- Evaluation ---
    eval_output_dir: str = Field(default="./evaluation/eval_results")

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"


def apply_chatbot_store(s: Settings) -> Settings:
    """In "eval" mode point the chatbot at its copy of the experiment index.
    Values set explicitly (in .env or the environment) are left alone."""
    if s.chatbot_store != "eval":
        return s
    import json
    import os
    explicit = s.model_fields_set
    base = os.path.join(s.chatbot_store_dir, s.chatbot_eval_index)
    if "vector_store_dir" not in explicit:
        s.vector_store_dir = base
    if "hypergraph_path" not in explicit:
        s.hypergraph_path = os.path.join(base, "hypergraph.json")
    if "rag_embedding_model" not in explicit:
        stats = os.path.join(s.eval_store_dir, s.chatbot_eval_index, "index_stats.json")
        try:
            with open(stats, encoding="utf-8") as f:
                s.rag_embedding_model = json.load(f)["config"]["embedding_model"]
        except (OSError, KeyError, ValueError):
            s.rag_embedding_model = "bge-m3"
    if "rag_enabled" not in explicit:
        s.rag_enabled = True
    return s


@lru_cache()
def get_settings() -> Settings:
    return apply_chatbot_store(Settings())


settings = get_settings()
