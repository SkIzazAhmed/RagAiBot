"""All settings in one place. Override any of them in .env."""

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

# --- models -----------------------------------------------------------------
EMBED_MODEL = "Xenova/bge-small-en-v1.5"  # runs inside this process (ONNX, CPU), 384 numbers per text
EMBED_MODEL_PATH = os.getenv("EMBED_MODEL_PATH")  # optional: folder with an already downloaded copy

# Ollama, Groq and Gemini all speak the OpenAI chat format, so one function serves all three.
PROVIDERS = {
    "ollama": ("http://localhost:11434/v1", "llama3.2:3b", None),
    "groq": ("https://api.groq.com/openai/v1", "openai/gpt-oss-20b", "GROQ_API_KEY"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", "gemini-3.8-flash", "GEMINI_API_KEY"),
}
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").lower()
if LLM_PROVIDER not in PROVIDERS:
    raise RuntimeError(f"LLM_PROVIDER must be one of {', '.join(PROVIDERS)}")
_url, _model, _key = PROVIDERS[LLM_PROVIDER]
LLM_BASE_URL = os.getenv("LLM_BASE_URL") or _url
CHAT_MODEL = os.getenv("CHAT_MODEL") or _model
LLM_KEY_NAME = _key
LLM_API_KEY = os.getenv(_key, "") if _key else ""

# --- retrieval (values chosen with scripts/calibrate.py and scripts/experiment.py) ----
CHUNK_WORDS = int(os.getenv("CHUNK_WORDS", "140"))
OVERLAP_WORDS = int(os.getenv("OVERLAP_WORDS", "30"))
TOP_K = int(os.getenv("TOP_K", "4"))
MIN_SIM = float(os.getenv("MIN_SIM", "0.70"))  # best chunk below this -> refuse without calling the LLM
IMG_MIN_SIM = float(os.getenv("IMG_MIN_SIM", "0.75"))  # best image below this -> no image

MIN_SUPPORT = float(os.getenv("MIN_SUPPORT", "0.60"))  # share of the answer's words that must be in the chunks

# --- limits -----------------------------------------------------------------
MAX_PDF_MB = int(os.getenv("MAX_PDF_MB", "20"))
DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / "data"))
STATIC_DIR = ROOT / "static"
