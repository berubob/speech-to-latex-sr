"""Fetch the open-weight models once. After this the app runs without internet.

    python scripts/download_models.py                 # Whisper (Stage 1) only
    python scripts/download_models.py --nemo models/asr.nemo --no-whisper
                                                      # NeMo FastConformer saved as one file
    python scripts/download_models.py --hf-seq2seq    # + MathSpeech / MathBridge T5
    python scripts/download_models.py --hf-causal     # + Qwen2.5-Math for transformers

The default Stage 2 model is pulled by Ollama instead (see README.md).
Model names come from backend/config.py, so environment overrides apply here too.
For NeMo, start the server with NEMO_MODEL set to the saved .nemo file.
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
    ap.add_argument("--nemo", metavar="PATH",
                    help="download NEMO_MODEL and save it to this .nemo file")
    ap.add_argument("--no-whisper", action="store_true", help="skip the Whisper download")
    ap.add_argument("--hf-seq2seq", action="store_true")
    ap.add_argument("--hf-causal", action="store_true")
    args = ap.parse_args()

    from huggingface_hub import snapshot_download

    if not args.no_whisper:
        from faster_whisper import download_model
        print(f"Stage 1: {config.WHISPER_MODEL}")
        print("  ->", download_model(config.WHISPER_MODEL))
    if args.nemo:
        from nemo.collections.asr.models import ASRModel
        out = Path(args.nemo)
        out.parent.mkdir(parents=True, exist_ok=True)
        print(f"Stage 1: {config.NEMO_MODEL}")
        ASRModel.from_pretrained(config.NEMO_MODEL, map_location="cpu").save_to(str(out))
        print("  ->", out)
    for wanted, repo in ((args.hf_seq2seq, config.HF_SEQ2SEQ_MODEL),
                         (args.hf_causal, config.HF_CAUSAL_MODEL)):
        if wanted:
            print(f"Stage 2: {repo}")
            print("  ->", snapshot_download(repo, ignore_patterns=["*.bin", "*.h5", "*.msgpack"]))


if __name__ == "__main__":
    main()
