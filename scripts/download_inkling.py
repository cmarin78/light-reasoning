#!/usr/bin/env python3
"""Download Inkling-2-Mini GGUF model from Hugging Face into models/."""

import os
import sys
from pathlib import Path

# Enable high-speed Rust-based multi-connection downloader if available
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")

from huggingface_hub import hf_hub_download

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = REPO_ROOT / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_REPO = "unsloth/Inkling-2-Mini-GGUF"
MODEL_FILE = os.environ.get("INKLING_MODEL_FILE", "Inkling-2-Mini-UD-IQ3_XXS.gguf")

print(f"Downloading {MODEL_FILE} from {MODEL_REPO} into {MODELS_DIR}...")
target_path = hf_hub_download(
    repo_id=MODEL_REPO,
    filename=MODEL_FILE,
    local_dir=str(MODELS_DIR),
    local_dir_use_symlinks=False,
)
print(f"Downloaded successfully: {target_path}")
