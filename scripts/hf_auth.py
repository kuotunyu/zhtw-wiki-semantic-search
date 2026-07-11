"""HF token 取得：環境變數 → 專案根目錄 .env → hf CLI 快取登入。"""

from __future__ import annotations

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def get_token() -> str:
    token = os.environ.get("HF_TOKEN")
    if not token:
        try:
            from dotenv import load_dotenv

            load_dotenv(PROJECT_ROOT / ".env")
            token = os.environ.get("HF_TOKEN")
        except ImportError:
            pass
    if not token:
        from huggingface_hub import get_token as hf_get_token

        token = hf_get_token()
    if not token:
        sys.exit(
            "錯誤：找不到 HF_TOKEN。請在專案根目錄建立 .env（內容 HF_TOKEN=hf_...），"
            "或 $env:HF_TOKEN = 'hf_...'，或執行 hf auth login。token 需要 write 權限。"
        )
    return token
