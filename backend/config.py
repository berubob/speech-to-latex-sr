"""Fixed settings of the app. Only the Gemini API key comes from the .env file."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = ROOT / "frontend"

# Models are loaded from disk only; nothing is downloaded while serving.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")


def _read_dotenv(path: Path = ROOT / ".env") -> dict[str, str]:
    """KEY=value lines of the .env file."""
    if not path.is_file():
        return {}
    values = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip().strip("'\"")
    return values


SAMPLE_RATE = 16_000

# --- Voice activity detection (Silero VAD) -------------------------------------
VAD_MODEL = ROOT / "backend" / "assets" / "silero_vad_v6.onnx"
VAD_THRESHOLD = 0.5
END_SILENCE_MS = 1200       # pause that ends an utterance and starts Stage 2
MIN_SPEECH_MS = 200         # shorter sounds (clicks, coughs) are ignored
PRE_ROLL_MS = 300           # audio kept from before the detected speech onset
MAX_UTTERANCE_S = 60        # force a cut on non-stop speech

# --- Stage 1: NVIDIA FastConformer through NeMo ------------------------------
ASR_MODEL = ROOT / "models" / "stt_en_fastconformer_transducer_large.nemo"
ASR_MODEL_NAME = "nvidia/stt_en_fastconformer_transducer_large"     # used to download it
INTERIM_INTERVAL_MS = 400   # re-decode the growing utterance this often
BUFFER_TRIM_S = 15          # never re-decode much more than this

# --- Stage 2: Google Gemini, with the rule-based parser as fallback ------------
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY") or _read_dotenv().get("GEMINI_API_KEY", "")
GEMINI_MODEL = "gemini-3.5-flash-lite"
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"
GEMINI_THINKING = "minimal"     # lowest latency
GEMINI_TIMEOUT_S = 30
GEMINI_MAX_TOKENS = 512
