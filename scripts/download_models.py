"""Download the NeMo FastConformer once and save it as one file in models/.

    python scripts/download_models.py

After this the speech model loads without internet.
"""
import os
import sys
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "0"          # must precede the NeMo import
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend import config  # noqa: E402


def main() -> None:
    from nemo.collections.asr.models import ASRModel

    out = config.ASR_MODEL
    if out.is_file():
        print(f"Already there: {out}")
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {config.ASR_MODEL_NAME} ...")
    ASRModel.from_pretrained(config.ASR_MODEL_NAME, map_location="cpu").save_to(str(out))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
