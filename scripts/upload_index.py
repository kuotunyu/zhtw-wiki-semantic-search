"""把 index.faiss + metadata.parquet 上傳到 HF dataset repo，附 CC BY-SA 4.0 dataset card。

repo id = <whoami>/zhtw-wiki-semsearch-index（執行期查 username，不寫死）。
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

from hf_auth import PROJECT_ROOT, get_token


def make_readme(repo_id: str, stats: dict) -> str:
    username = repo_id.split("/")[0]
    return f"""---
license: cc-by-sa-4.0
language:
- zh
pretty_name: Traditional-Chinese Wikipedia Semantic Search Index (bge-m3 + FAISS)
size_categories:
- 10K<n<100K
tags:
- faiss
- semantic-search
- wikipedia
- traditional-chinese
- bge-m3
---

# 繁體中文維基百科語意搜尋索引（bge-m3 + FAISS）

這個 repo 存放 [zhtw-wiki-semantic-search](https://github.com/kuotunyu/zhtw-wiki-semantic-search)
專案預先建好的索引，供
[Gradio demo Space](https://huggingface.co/spaces/{username}/zhtw-wiki-semantic-search)
啟動時下載使用。

## 檔案

| 檔案 | 內容 |
|---|---|
| `index.faiss` | FAISS `IndexFlatIP`，{stats.get("num_paragraphs", 50000):,} × {stats.get("dim", 1024)} 維、L2-normalized 的 [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3) dense embedding（內積 = cosine 相似度） |
| `metadata.parquet` | 每列對應一個 FAISS vector id：`id`（= 向量位置）、`pageid`、`title`、`text`（段落全文）、`url`（維基原文連結） |

## 建置方式

- 來源：[zetavg/zh-tw-wikipedia](https://huggingface.co/datasets/zetavg/zh-tw-wikipedia)
  （中文維基百科的 zh-tw 變體快照）
- 清理：去除 markdown 標記/表格/列表/註腳/尾部參考章節後，切成 100–500 字的段落
- 抽樣：page 層級 deterministic 抽樣（seed=42）→ 每頁最多 4 段 → 隨機取 {stats.get("num_paragraphs", 50000):,} 段
- Embedding：{stats.get("gpu", "RTX 4090")} 上以 fp16 批次編碼，
  {stats.get("encode_seconds", "?")} 秒完成（約 {stats.get("sentences_per_sec", "?")} 段/秒）

## 使用範例

```python
import faiss, numpy as np, pandas as pd
from huggingface_hub import hf_hub_download
from sentence_transformers import SentenceTransformer

repo = "{repo_id}"
index = faiss.deserialize_index(np.frombuffer(bytearray(open(
    hf_hub_download(repo, "index.faiss", repo_type="dataset"), "rb").read()), dtype=np.uint8))
df = pd.read_parquet(hf_hub_download(repo, "metadata.parquet", repo_type="dataset"))

model = SentenceTransformer("BAAI/bge-m3")  # 查詢不需要任何 instruction prefix
q = model.encode(["天空為什麼藍藍的"], normalize_embeddings=True)
scores, ids = index.search(q.astype("float32"), 5)
print(df.iloc[ids[0]][["title", "url"]])
```

## 授權與署名

- `metadata.parquet` 中的段落文字取自[中文維基百科](https://zh.wikipedia.org/)，
  © Wikipedia 貢獻者，依 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/deed.zh-hant)
  授權（維基媒體自 2023 年 6 月起採 4.0 版）。每列的 `url` 欄位即該段落的來源條目，供逐條署名。
- 由文字衍生的 embedding 與索引同樣依 CC BY-SA 4.0 之相同方式分享條款發布。
- 上游整理版本：[zetavg/zh-tw-wikipedia](https://huggingface.co/datasets/zetavg/zh-tw-wikipedia)。
"""


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if stream and hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    print(f"python: {sys.executable}")

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo-name", default="zhtw-wiki-semsearch-index")
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    from huggingface_hub import HfApi

    data_dir = PROJECT_ROOT / "data"
    index_path = data_dir / "index.faiss"
    meta_path = data_dir / "metadata.parquet"
    for p in (index_path, meta_path):
        if not p.exists():
            sys.exit(f"錯誤：{p} 不存在，請先跑 scripts/build_index.py")
    stats_path = data_dir / "build_stats.json"
    stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {}

    api = HfApi(token=get_token())
    user = api.whoami()["name"]
    repo_id = f"{user}/{args.repo_name}"
    readme = make_readme(repo_id, stats)

    print(f"repo: {repo_id}")
    print(f"  index.faiss       {index_path.stat().st_size/1e6:.1f} MB")
    print(f"  metadata.parquet  {meta_path.stat().st_size/1e6:.1f} MB")
    if args.dry_run:
        print("\n--dry-run：以下是 dataset card 內容\n" + "=" * 60)
        print(readme)
        return

    api.create_repo(repo_id, repo_type="dataset", exist_ok=True, private=args.private)
    api.upload_file(
        path_or_fileobj=str(index_path), path_in_repo="index.faiss",
        repo_id=repo_id, repo_type="dataset",
    )
    api.upload_file(
        path_or_fileobj=str(meta_path), path_in_repo="metadata.parquet",
        repo_id=repo_id, repo_type="dataset",
    )
    api.upload_file(
        path_or_fileobj=io.BytesIO(readme.encode("utf-8")), path_in_repo="README.md",
        repo_id=repo_id, repo_type="dataset",
    )

    files = set(api.list_repo_files(repo_id, repo_type="dataset"))
    missing = {"index.faiss", "metadata.parquet", "README.md"} - files
    if missing:
        sys.exit(f"錯誤：上傳後 repo 缺少 {missing}")
    print(f"\n上傳完成並驗證 3 個檔案都在:https://huggingface.co/datasets/{repo_id}")
    print(f"請把 app.py 的 DATASET_REPO 預設值改成 {repo_id}")


if __name__ == "__main__":
    main()
