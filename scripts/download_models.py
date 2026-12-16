"""Fetch the open-weight models once. After this the app runs without internet.

    python scripts/download_models.py                 # Whisper (Stage 1) only
    python scripts/download_models.py --hf-seq2seq    # + MathSpeech / MathBridge T5
    python scripts/download_models.py --hf-causal     # + Qwen2.5-Math for transformers

The default Stage 2 model is pulled by Ollama instead (see README.md).
Model names come from backend/config.py, so environment overrides apply here too.
"""
import argparse
import os
import sys
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "0"          # must precede the huggingface imports
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend import config  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hf-seq2seq", action="store_true")
    ap.add_argument("--hf-causal", action="store_true")
    args = ap.parse_args()

    from faster_whisper import download_model
    from huggingface_hub import snapshot_download

    print(f"Stage 1: {config.WHISPER_MODEL}")
    print("  ->", download_model(config.WHISPER_MODEL))
    for wanted, repo in ((args.hf_seq2seq, config.HF_SEQ2SEQ_MODEL),
                         (args.hf_causal, config.HF_CAUSAL_MODEL)):
        if wanted:
            print(f"Stage 2: {repo}")
            print("  ->", snapshot_download(repo, ignore_patterns=["*.bin", "*.h5", "*.msgpack"]))


if __name__ == "__main__":
    main()
