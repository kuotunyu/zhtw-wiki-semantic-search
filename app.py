"""繁中維基語意搜尋 demo:bge-m3 + FAISS(語意)vs BM25 + jieba(關鍵字)並排對照。

本機測試與 HF Space 共用這一份程式。啟動時(module top-level、eager)從公開
dataset repo 下載 index 與 metadata——在 Space 上這段時間就是 Building/Starting
畫面,使用者不會看到半載入的介面。設環境變數 DATA_DIR 可改讀本機 data/
目錄(dataset repo 建立之前的測試用)。

部署環境是 ZeroGPU Space(2026 起 HF 免費帳號的 Gradio Space 只有這種硬體,
且平台要求至少一個 @spaces.GPU 函式):查詢編碼走隨需 GPU。本機沒裝 spaces
套件時自動退回純 CPU,行為等價。
"""

from __future__ import annotations

import html
import os
import re
import sys
import time
from functools import partial
from pathlib import Path

try:  # ZeroGPU 環境才有;要在 torch 之前 import
    import spaces

    _HAS_SPACES = True
except ImportError:
    _HAS_SPACES = False

import faiss
import gradio as gr
import numpy as np
import pyarrow.parquet as pq
import torch

for _s in (sys.stdout, sys.stderr):
    if _s and hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

torch.set_num_threads(2)  # Space 免費機是 2 vCPU,避免 thread 過度訂閱

DATASET_REPO = os.environ.get("DATASET_REPO", "steven0226/zhtw-wiki-semsearch-index")
TOP_K = 10
MAX_QUERY_LEN = 500

# 示範查詢:刻意用與維基原文用詞不同的口語問法,凸顯語意搜尋的改寫韌性
EXAMPLES = [
    "天空為什麼藍藍的",
    "為什麼感冒好了之後比較不容易再中一次",
    "月亮為什麼有時候圓有時候只剩彎彎的一條",
    "夏天很熱冬天很冷到底是怎麼來的",
    "海水喝起來為什麼鹹鹹的",
]


def _log(msg: str) -> None:
    print(f"[app] {msg}", flush=True)


_log(f"python: {sys.executable}")
_startup: dict[str, float] = {}

# ---------- 1. 取得資料檔 ----------
_t = time.perf_counter()
_data_dir = os.environ.get("DATA_DIR")
if _data_dir:
    index_path = Path(_data_dir) / "index.faiss"
    meta_path = Path(_data_dir) / "metadata.parquet"
    _log(f"DATA_DIR={_data_dir},讀取本機檔案")
else:
    from huggingface_hub import hf_hub_download

    _log(f"從 {DATASET_REPO} 下載 index 與 metadata(公開 repo,免 token)…")
    index_path = Path(hf_hub_download(DATASET_REPO, "index.faiss", repo_type="dataset"))
    meta_path = Path(hf_hub_download(DATASET_REPO, "metadata.parquet", repo_type="dataset"))
_startup["下載/定位資料"] = time.perf_counter() - _t

# ---------- 2. metadata + FAISS ----------
_t = time.perf_counter()
with open(meta_path, "rb") as f:
    df = pq.read_table(f).to_pandas()
# bytearray 讓 buffer 可寫,且全程 Python I/O(faiss 窄字元 fopen 在 CJK 路徑會失敗)
index = faiss.deserialize_index(
    np.frombuffer(bytearray(index_path.read_bytes()), dtype=np.uint8)
)
assert index.ntotal == len(df), f"index {index.ntotal} 筆 != metadata {len(df)} 筆"
_startup["載入 metadata+FAISS"] = time.perf_counter() - _t
_log(f"FAISS: {index.ntotal:,} 向量 × {index.d} 維")

# ---------- 3. BM25(jieba 斷詞)----------
_t = time.perf_counter()
import jieba
from rank_bm25 import BM25Okapi

_TOKEN_RE = re.compile(r"[0-9A-Za-z㐀-䶿一-鿿]")


def tokenize(text: str) -> list[str]:
    return [t for t in jieba.lcut(text.lower()) if _TOKEN_RE.search(t)]


jieba.initialize()
_corpus_texts = df["text"].tolist()
bm25 = BM25Okapi([tokenize(t) for t in _corpus_texts])
_startup["建 BM25(jieba)"] = time.perf_counter() - _t

# ---------- 4. bge-m3(只載一次)----------
_t = time.perf_counter()
from sentence_transformers import SentenceTransformer

# ZeroGPU:模型要在 module level 放上 cuda(平台以 CUDA 模擬模式支撐,
# 真 GPU 只在 @spaces.GPU 函式內出現);本機/無 spaces 環境則用 CPU。
DEVICE = "cuda" if _HAS_SPACES else "cpu"
_log(f"載入 BAAI/bge-m3(device={DEVICE},首次會下載 ~2.3GB)…")
model = SentenceTransformer("BAAI/bge-m3", device=DEVICE)
model.max_seq_length = 512


def _encode(texts: list[str]) -> np.ndarray:
    return model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)


if _HAS_SPACES:
    # ZeroGPU 平台要求至少一個 @spaces.GPU 函式;查詢編碼就是唯一的 GPU 工作
    _encode = spaces.GPU(duration=30)(_encode)
else:
    _encode(["暖身"])  # CPU 模式先吸收首次 forward 的 lazy 成本
_startup[f"載入 bge-m3({DEVICE})"] = time.perf_counter() - _t

STARTUP_STATUS = (
    f"✅ 已載入 {len(df):,} 段維基段落 · BAAI/bge-m3"
    f"({'ZeroGPU' if _HAS_SPACES else 'CPU'})· "
    + " · ".join(f"{k} {v:.1f}s" for k, v in _startup.items())
)
_log(STARTUP_STATUS)


# ---------- 搜尋 ----------
def semantic_search(query: str, k: int = TOP_K) -> list[tuple[int, float]]:
    q = _encode([query]).astype("float32")
    scores, ids = index.search(q, k)
    return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i != -1]


def bm25_search(query: str, k: int = TOP_K) -> list[tuple[int, float]]:
    toks = tokenize(query)
    if not toks:
        return []
    scores = bm25.get_scores(toks)
    top = np.argsort(scores)[::-1][:k]
    return [(int(i), float(scores[i])) for i in top if scores[i] > 0]


def render_results(hits: list[tuple[int, float]], highlight: set[int]) -> str:
    if not hits:
        return "<p class='empty'>(這個查詢在關鍵字比對下沒有任何結果)</p>"
    cards = []
    for rank, (i, score) in enumerate(hits, 1):
        row = df.iloc[i]
        title = html.escape(str(row["title"]))
        url = html.escape(str(row["url"]), quote=True)
        text = str(row["text"])
        snippet = html.escape(text[:120]) + ("…" if len(text) > 120 else "")
        badge = (
            "<span class='badge'>關鍵字搜尋沒找到</span>" if i in highlight else ""
        )
        cls = "card sem-only" if i in highlight else "card"
        cards.append(
            f"<div class='{cls}'><div class='card-head'>"
            f"<span class='rank'>#{rank}</span> "
            f"<a href='{url}' target='_blank' rel='noopener'>{title}</a>"
            f"<span class='score'>{score:.3f}</span>{badge}</div>"
            f"<p>{snippet}</p></div>"
        )
    return "\n".join(cards)


def search(query: str) -> tuple[str, str, str]:
    query = (query or "").strip()[:MAX_QUERY_LEN]
    if not query:
        return "", "", "請輸入查詢句(口語問法也可以,試試下面的示範按鈕)"
    t0 = time.perf_counter()
    sem = semantic_search(query)
    t_sem = time.perf_counter() - t0
    t1 = time.perf_counter()
    bm = bm25_search(query)
    t_bm = time.perf_counter() - t1
    sem_only = {i for i, _ in sem} - {i for i, _ in bm}
    status = (
        f"「{query}」 · 語意(編碼+檢索){t_sem:.2f}s · BM25 {t_bm:.2f}s · "
        f"語意獨有結果 {len(sem_only)}/{len(sem)}"
    )
    return render_results(sem, sem_only), render_results(bm, set()), status


def run_example(query: str) -> tuple[str, str, str, str]:
    return (query, *search(query))


# ---------- UI ----------
CSS = """
.card { border: 1px solid var(--border-color-primary, #ddd); border-radius: 8px;
        padding: 10px 12px; margin-bottom: 8px; }
.card.sem-only { border-left: 4px solid #f97316; }
.card-head { font-weight: 600; margin-bottom: 4px; line-height: 1.6; }
.card-head a { text-decoration: none; }
.card p { margin: 0; font-size: 0.88em; opacity: 0.75; }
.rank { opacity: 0.55; font-size: 0.85em; }
.score { opacity: 0.55; font-size: 0.82em; margin-left: 6px; }
.badge { background: #f97316; color: #fff; border-radius: 10px; padding: 1px 8px;
         font-size: 0.72em; margin-left: 8px; white-space: nowrap; vertical-align: middle; }
.empty { opacity: 0.6; }
"""

HEADER_MD = f"""# 🔍 繁中維基語意搜尋:bge-m3 vs 關鍵字

對繁體中文維基百科隨機抽出的 **{len(df):,} 個段落**,左邊用
[BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3) 語意向量 + FAISS,右邊用
BM25 + jieba 關鍵字比對。**用口語、換句話說的方式問**,就能看出語意搜尋
「同義改寫也搜得到」的差異——橘色標記是關鍵字搜尋找不到的結果。

<small>索引在本機 GPU 預先建好,存於
[dataset repo](https://huggingface.co/datasets/{DATASET_REPO});本 Space 只做
查詢句編碼(ZeroGPU 隨需 GPU,每次查詢約 1–3 秒,會使用訪客的每日 ZeroGPU
配額)。Space 冷啟動需數分鐘,請耐心等候。</small>
"""

with gr.Blocks(title="繁中維基語意搜尋") as demo:
    gr.Markdown(HEADER_MD)
    with gr.Row():
        query_box = gr.Textbox(
            label="查詢",
            placeholder="用口語問問題,例如:天空為什麼藍藍的",
            scale=4,
            autofocus=True,
        )
        search_btn = gr.Button("搜尋", variant="primary", scale=1)
    with gr.Row():
        example_btns = [gr.Button(q, size="sm") for q in EXAMPLES]
    status_md = gr.Markdown()
    with gr.Row():
        with gr.Column():
            gr.Markdown("### 🧠 語意搜尋(bge-m3 + FAISS)")
            sem_out = gr.HTML()
        with gr.Column():
            gr.Markdown("### 🔤 關鍵字搜尋(BM25 + jieba)")
            bm_out = gr.HTML()

    outputs3 = [sem_out, bm_out, status_md]
    search_btn.click(search, inputs=query_box, outputs=outputs3)
    query_box.submit(search, inputs=query_box, outputs=outputs3)
    for btn, q in zip(example_btns, EXAMPLES):
        btn.click(partial(run_example, q), inputs=None, outputs=[query_box, *outputs3])
    demo.load(lambda: STARTUP_STATUS, inputs=None, outputs=status_md)

demo.queue(default_concurrency_limit=1, max_size=20)

if __name__ == "__main__":
    # 頁面不收檔案,但 Gradio 一律提供上傳端點;超過 1 byte 的檔案都拒收
    demo.launch(css=CSS, run_history=False, max_file_size=1)
