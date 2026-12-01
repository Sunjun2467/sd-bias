"""SD 2.1 base (512px) 다운로드. 프로젝트 루트에서: python followup\\scripts\\download_sd21.py
SD 1.5와 판정용 CLIP은 scripts/download_models.py로 이미 받았다고 가정한다."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT))
os.environ.setdefault("HF_HOME", str(ROOT / "models" / "hf_cache"))

from huggingface_hub import snapshot_download  # noqa: E402

from followup.fu_config import MODELS  # noqa: E402

cfg = MODELS["sd21"]
snapshot_download(cfg["repo"], local_dir=str(cfg["path"]),
                  allow_patterns=["*.json", "*.txt", "*fp16.safetensors"])
print("done:", cfg["path"])
