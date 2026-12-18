"""All settings, each overridable by an environment variable of the same name."""
from __future__ import annotations

import ipaddress
import os
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = ROOT / "frontend"

# 100% local: never contact the Hugging Face Hub while serving. Models are
# fetched once, beforehand, by scripts/download_models.py.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")


def _load_dotenv(path: Path = ROOT / ".env") -> None:
    """Read KEY=value lines from .env. Real environment variables win."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("'\""))


_load_dotenv()


def _env(name, default, cast=str):
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    if cast is bool:
        return raw.lower() in ("1", "true", "yes", "on")
    return cast(raw)


SAMPLE_RATE = 16_000

# --- Hosting -------------------------------------------------------------------
# Extra page origins allowed to open the WebSocket, comma separated, for example
# "https://my-app.example.com". The server's own host is always allowed.
ALLOWED_ORIGINS = {o.strip().rstrip("/") for o in _env("ALLOWED_ORIGINS", "").split(",") if o.strip()}

# --- Voice activity detection ---------------------------------------------
VAD_THRESHOLD = _env("VAD_THRESHOLD", 0.5, float)
END_SILENCE_MS = _env("END_SILENCE_MS", 1200, int)      # pause that triggers Stage 2
MIN_SPEECH_MS = _env("MIN_SPEECH_MS", 200, int)         # ignore clicks and coughs
PRE_ROLL_MS = _env("PRE_ROLL_MS", 300, int)             # audio kept before speech onset
MAX_UTTERANCE_S = _env("MAX_UTTERANCE_S", 60, float)    # force a cut on non-stop speech

# --- Stage 1: streaming ASR -------------------------------------------------
ASR_BACKEND = _env("ASR_BACKEND", "faster-whisper")     # faster-whisper | nemo
# Any NeMo CTC / RNNT / TDT FastConformer, e.g. nvidia/parakeet-tdt-0.6b-v2
NEMO_MODEL = _env("NEMO_MODEL", "nvidia/stt_en_fastconformer_transducer_large")
WHISPER_MODEL = _env("WHISPER_MODEL", "base.en")        # tiny.en | base.en | small.en | turbo
WHISPER_DEVICE = _env("WHISPER_DEVICE", "auto")         # auto | cpu | cuda
WHISPER_COMPUTE = _env("WHISPER_COMPUTE", "auto")       # auto -> int8 (CPU) / float16 (GPU)
WHISPER_LANGUAGE = _env("WHISPER_LANGUAGE", "en")
WHISPER_THREADS = _env("WHISPER_THREADS", 0, int)       # 0 = CTranslate2 default
INTERIM_INTERVAL_MS = _env("INTERIM_INTERVAL_MS", 400, int)
FINAL_BEAM_SIZE = _env("FINAL_BEAM_SIZE", 5, int)
BUFFER_TRIM_S = _env("BUFFER_TRIM_S", 15, float)        # re-decode at most about this much
# Biases Whisper towards spelled-out maths words rather than symbols.
WHISPER_PROMPT = _env(
    "WHISPER_PROMPT",
    "A mathematics lecture: sine x, cosine theta, pi r squared, a sub n, "
    "the integral of x squared dx, e to the i pi plus one equals zero.")

# --- Stage 2: MathLM ---------------------------------------------------------
# gemini     Google Gemini API (needs GEMINI_API_KEY; the transcript leaves this machine)
# ollama     local quantized instruction model served by Ollama
# hf-causal  instruction model loaded in-process with transformers
# hf-seq2seq fine-tuned MathBridge / MathSpeech T5 loaded with transformers
# rules      no model at all, only the deterministic parser
MATH_BACKEND = _env("MATH_BACKEND", "gemini")
GEMINI_API_KEY = _env("GEMINI_API_KEY", "")
GEMINI_MODEL = _env("GEMINI_MODEL", "gemini-3.5-flash-lite")
# "minimal" keeps latency low. Models that reject it (gemini-3.8-flash): set it to "low".
GEMINI_THINKING = _env("GEMINI_THINKING", "minimal")
GEMINI_API_BASE = _env("GEMINI_API_BASE", "https://generativelanguage.googleapis.com/v1beta")
OLLAMA_URL = _env("OLLAMA_URL", "http://127.0.0.1:11434")
OLLAMA_MODEL = _env("OLLAMA_MODEL", "hf.co/second-state/Qwen2.5-Math-1.5B-Instruct-GGUF:Q4_K_M")
HF_CAUSAL_MODEL = _env("HF_CAUSAL_MODEL", "Qwen/Qwen2.5-Math-1.5B-Instruct")
HF_SEQ2SEQ_MODEL = _env(
    "HF_SEQ2SEQ_MODEL", "AAAI2025/MathSpeech_Ablation_Study_1stage_fine-tuned_with_errors_T5_small")
# The published checkpoints do not document an input prefix. Set one if yours needs it.
HF_SEQ2SEQ_PREFIX = _env("HF_SEQ2SEQ_PREFIX", "")
MATH_TIMEOUT_S = _env("MATH_TIMEOUT_S", 30, float)
MATH_MAX_NEW_TOKENS = _env("MATH_MAX_NEW_TOKENS", 256, int)


def check_local_ollama(url: str = OLLAMA_URL, model: str = OLLAMA_MODEL) -> None:
    """Refuse anything that would send transcripts off this machine."""
    host = urlparse(url).hostname or ""
    try:
        local = ipaddress.ip_address(host).is_loopback
    except ValueError:
        local = host == "localhost"
    if not local:
        raise ValueError(f"OLLAMA_URL must point at this machine, got {url!r}")
    if model.rsplit(":", 1)[-1].endswith("cloud"):
        raise ValueError(f"{model!r} is an Ollama cloud model. Use a locally stored one.")
