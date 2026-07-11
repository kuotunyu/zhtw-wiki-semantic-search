"""在本機 GPU（RTX 4090）用 BAAI/bge-m3 對 50k 段落算 embedding，建 FAISS 索引。

輸出：
  data/index.faiss       — IndexFlatIP，1024 維、L2-normalized（內積 = cosine）
  data/metadata.parquet  — id(=FAISS vector id)、pageid、title、text、url
  data/build_stats.json  — 耗時/速度等統計（給 dataset card 用）

注意：faiss 檔案 I/O 走 serialize_index + Python byte I/O，
因為 faiss.write_index 用窄字元 fopen，在含中文的專案路徑上會失敗。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SELF_TEST_QUERIES = [
    "台灣最高的山是哪一座?",
    "量子力學的基本原理",
    "日本動漫產業的歷史",
]


def ensure_utf8_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        if stream and hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def save_index(index, path: Path) -> None:
    import faiss

    path.write_bytes(bytes(faiss.serialize_index(index)))


def load_index(path: Path):
    import faiss
    import numpy as np

    return faiss.deserialize_index(
        np.frombuffer(bytearray(path.read_bytes()), dtype=np.uint8)
    )


def main() -> None:
    ensure_utf8_console()
    print(f"python: {sys.executable}")

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, default=PROJECT_ROOT / "data" / "paragraphs.parquet")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "data")
    args = ap.parse_args()

    import faiss
    import numpy as np
    import pyarrow.parquet as pq
    import torch
    from sentence_transformers import SentenceTransformer

    if not torch.cuda.is_available():
        sys.exit(
            "錯誤：偵測不到 CUDA。請確認是在 .venv 內執行"
            "（PATH 上的 Anaconda python 只有 CPU 版 torch 1.12）。"
        )
    print(f"GPU: {torch.cuda.get_device_name(0)} | torch {torch.__version__}")

    with open(args.input, "rb") as f:
        table = pq.read_table(f)
    df = table.to_pandas()
    n = len(df)
    print(f"載入 {args.input.name}：{n:,} 段落")
    assert list(df["id"]) == list(range(n)), "id 欄必須等於列位置（= FAISS vector id）"

    print("載入 BAAI/bge-m3（fp16，首次會下載 ~2.3GB）…")
    model = SentenceTransformer(
        "BAAI/bge-m3", device="cuda", model_kwargs={"torch_dtype": torch.float16}
    )
    model.max_seq_length = 512  # 段落 ≤500 中文字 ≈ ≤510 tokens，預設 8192 太浪費

    texts = df["text"].tolist()
    t0 = time.perf_counter()
    emb = model.encode(
        texts,
        batch_size=args.batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    ).astype("float32")
    elapsed = time.perf_counter() - t0
    speed = n / elapsed
    print(f"\nEmbedding 完成：{n:,} 段 / {elapsed:.1f} 秒 = {speed:.0f} 段/秒")
    print(f"shape={emb.shape} dtype={emb.dtype}")

    dim = emb.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(emb)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    index_path = args.out_dir / "index.faiss"
    meta_path = args.out_dir / "metadata.parquet"
    save_index(index, index_path)
    with open(meta_path, "wb") as f:
        pq.write_table(table, f, compression="zstd")
    stats = {
        "num_paragraphs": n,
        "dim": dim,
        "model": "BAAI/bge-m3",
        "precision": "fp16 encode, fp32 index",
        "encode_seconds": round(elapsed, 1),
        "sentences_per_sec": round(speed),
        "gpu": torch.cuda.get_device_name(0),
        "batch_size": args.batch_size,
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (args.out_dir / "build_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"已寫入 {index_path}（{index_path.stat().st_size/1e6:.1f} MB）與 {meta_path.name}")

    # ---------- self-test ----------
    print("\n===== Self-test =====")
    index2 = load_index(index_path)
    assert index2.ntotal == n, f"ntotal {index2.ntotal} != {n}"
    assert index2.d == dim, f"d {index2.d} != {dim}"
    scores, ids = index2.search(emb[:1], 1)
    assert ids[0][0] == 0 and scores[0][0] > 0.99, f"round-trip 失敗: {ids[0][0]}, {scores[0][0]}"
    print(f"round-trip OK（ntotal={n:,}, d={dim}, 自身相似度={scores[0][0]:.4f}）")

    for q in SELF_TEST_QUERIES:
        qv = model.encode([q], normalize_embeddings=True, convert_to_numpy=True).astype("float32")
        scores, ids = index2.search(qv, 5)
        print(f"\n查詢：{q}")
        for rank, (i, s) in enumerate(zip(ids[0], scores[0]), 1):
            row = df.iloc[int(i)]
            print(f"  {rank}. [{s:.3f}] {row['title']} — {row['text'][:60]}")


if __name__ == "__main__":
    main()
