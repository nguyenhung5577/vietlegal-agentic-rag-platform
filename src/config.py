import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# ── Data & Persistence Paths ──
BASE_DIR = Path(__file__).resolve().parents[1]
INPUT_DIR = os.getenv("INPUT_DIR", str(BASE_DIR / "data" / "markdown"))
QDRANT_PATH = os.getenv("QDRANT_PATH", str(BASE_DIR / "qdrant_db"))
QDRANT_URL = os.getenv("QDRANT_URL", "")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", "")
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "vietlegal_hybrid_v2")
LEGAL_GRAPH_PATH = os.getenv("LEGAL_GRAPH_PATH", str(BASE_DIR / "data" / "legal_graph.json"))

# Legacy paths kept for backward compatibility
CHROMA_DB_PATH = os.getenv("CHROMA_DB_PATH", str(BASE_DIR / "chroma_db"))
BM25_INDEX_PATH = os.getenv("BM25_INDEX_PATH", str(BASE_DIR / "bm25_index.json"))
MODEL_CACHE_DIR = os.getenv("MODEL_CACHE_DIR", str(BASE_DIR / ".cache" / "models"))

# ── Embedding & Retrieval ──
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "jasongyn/vietlegal-embed-mrl-v2")
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "512"))  # 512d Matryoshka (2x smaller than 1024d)
TOP_K_RETRIEVE = int(os.getenv("TOP_K_RETRIEVE", "15"))
TOP_K_RERANK = int(os.getenv("TOP_K_RERANK", "10"))
RERANK_POOL_SIZE = int(os.getenv("RERANK_POOL_SIZE", "12"))
RERANK_MAX_LENGTH = int(os.getenv("RERANK_MAX_LENGTH", "256"))
MAX_SEARCH_QUERIES = int(os.getenv("MAX_SEARCH_QUERIES", "2"))
EMBED_BATCH_SIZE = int(os.getenv("EMBED_BATCH_SIZE", "16"))
EXACT_LOOKUP_SHORT_CIRCUIT = os.getenv("EXACT_LOOKUP_SHORT_CIRCUIT", "true").lower() not in {
    "0",
    "false",
    "no",
}

# ── Reranker (GPU: local fine-tuned Cross-Encoder 42ms; CPU: Cohere fast API or fast local fallback) ──
RERANKER_BACKEND = os.getenv("RERANKER_BACKEND", "auto").lower()  # auto | onnx | torch | cohere | none
LOCAL_RERANKER_MODEL = os.getenv("LOCAL_RERANKER_MODEL", "jasongyn/vietlegal-reranker-v2")
COHERE_API_KEY = os.getenv("COHERE_API_KEY", "")
COHERE_RERANK_MODEL = os.getenv("COHERE_RERANK_MODEL", "rerank-v4.0-pro")

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 100
HYBRID_VECTOR_WEIGHT = 0.5
HYBRID_BM25_WEIGHT = 0.5

# ── Agentic LangGraph & Context Budget ──
MAX_CRAG_LOOPS = int(os.getenv("MAX_CRAG_LOOPS", "1"))
ORCHESTRATOR_TIMEOUT_SECONDS = int(os.getenv("ORCHESTRATOR_TIMEOUT_SECONDS", "20"))
GENERATOR_TIMEOUT_SECONDS = int(os.getenv("GENERATOR_TIMEOUT_SECONDS", "25"))
GENERATOR_FIRST_TOKEN_TIMEOUT = int(os.getenv("GENERATOR_FIRST_TOKEN_TIMEOUT", "10"))
GENERATOR_MAX_RETRIES = int(os.getenv("GENERATOR_MAX_RETRIES", "0"))
ENABLE_CITATION_VERIFIER = os.getenv("ENABLE_CITATION_VERIFIER", "true").lower() not in {"0", "false", "no"}
MAX_CONTEXT_ARTICLES = int(os.getenv("MAX_CONTEXT_ARTICLES", "8"))
MAX_REFERENCE_ARTICLES = int(os.getenv("MAX_REFERENCE_ARTICLES", "3"))
MAX_ARTICLE_CHARS = int(os.getenv("MAX_ARTICLE_CHARS", "3500"))
MAX_CONTEXT_CHARS = int(os.getenv("MAX_CONTEXT_CHARS", "18000"))

# ── System ──
MAX_CPU_CORES = int(os.getenv("MAX_CPU_CORES", "12"))

# ── Multi-Agent LLM Config ──
ORCHESTRATOR_PROVIDER = os.getenv("ORCHESTRATOR_PROVIDER", "groq").lower()
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b")
GOOGLE_ORCHESTRATOR_API_KEY = os.getenv("GOOGLE_ORCHESTRATOR_API_KEY", "")
GOOGLE_ORCHESTRATOR_MODEL = os.getenv("GOOGLE_ORCHESTRATOR_MODEL", "gemini-4-hydrogen")

# Generator: Google Gemini or OpenAI-compatible vLLM endpoint
GENERATOR_PROVIDER = os.getenv("GENERATOR_PROVIDER", "google").lower()
GOOGLE_GENERATOR_API_KEY = os.getenv("GOOGLE_GENERATOR_API_KEY", os.getenv("GOOGLE_API_KEY", ""))
GOOGLE_GENERATOR_MODEL = os.getenv("GOOGLE_GENERATOR_MODEL", os.getenv("GOOGLE_MODEL", "gemini-3.8-flash"))
GOOGLE_FALLBACK_MODELS = [
    m.strip()
    for m in os.getenv("GOOGLE_FALLBACK_MODELS", "gemini-3.5-flash,gemini-3.5-flash-lite").split(",")
    if m.strip()
]
GOOGLE_THINKING_BUDGET = int(os.getenv("GOOGLE_THINKING_BUDGET", "0"))

GOOGLE_API_KEY = GOOGLE_GENERATOR_API_KEY
GOOGLE_MODEL = GOOGLE_GENERATOR_MODEL

# vLLM OpenAI-compatible serving config
VLLM_MODEL = os.getenv("VLLM_MODEL", "Qwen/Qwen3-14B")
VLLM_BASE_URL = os.getenv("VLLM_BASE_URL", "http://localhost:8000/v1")
VLLM_API_KEY = os.getenv("VLLM_API_KEY", "EMPTY")

# ── Observability (Langfuse) ──
LANGFUSE_PUBLIC_KEY = os.getenv("LANGFUSE_PUBLIC_KEY", "")
LANGFUSE_SECRET_KEY = os.getenv("LANGFUSE_SECRET_KEY", "")
LANGFUSE_HOST = os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com")
