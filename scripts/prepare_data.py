"""下載繁體中文維基資料、清理、抽樣 50,000 個段落存成 parquet。

預設來源 zetavg/zh-tw-wikipedia（已是繁體、含 markdown 欄位）；
若 schema 不符可用 --source wikimedia 走 wikimedia/wikipedia zh dump + OpenCC s2twp。

抽樣設計（完全可重現）：
  page 層級 deterministic Bernoulli（hash(seed:pageid)，與掃描順序無關）
  → 每頁最多 --max-paras-per-page 段（避免長文偏差）
  → 最後 seeded sample 到剛好 --target 段。
"""

from __future__ import annotations

import argparse
import hashlib
import random
import re
import sys
import unicodedata
import urllib.parse
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = PROJECT_ROOT / "data" / "paragraphs.parquet"

ZETAVG_REPO = "zetavg/zh-tw-wikipedia"
WIKIMEDIA_CONFIG = "20231101.zh"
REQUIRED_COLUMNS = {"pageid", "original_title", "markdown", "length"}

# ---------- 清理規則 ----------

# Stage A：從尾部 boilerplate 章節標題起整段截斷
TAIL_RE = re.compile(
    r"^#{1,6}\s*(參見|参见|參考資料|参考资料|參考文獻|参考文献|外部連結|外部链接|"
    r"延伸閱讀|延伸阅读|註釋|注釋|注释|腳註|脚注|相關條目|相关条目|參考來源|参考来源|"
    r"資料來源|资料来源|書目|书目|擴展閱讀|扩展阅读|另見|另见|注解|參考|参考)\s*$",
    re.MULTILINE,
)

SKIP_TITLE_RE = re.compile(
    r"^(Wikipedia|Template|Category|Portal|Help|File|Module|Draft|"
    r"模板|分類|主題|維基百科|檔案|幫助|草稿)[:：]"
)
DISAMBIG_HEAD_RE = re.compile(r"(消歧義|可以指|可指下列|可能是指|可能指)")
LIST_BLOCK_RE = re.compile(r"^\s*(?:[-*+•]|\d+[.、)])\s")

# Stage C：block 內逐條套用
INLINE_RULES = [
    (re.compile(r"!\[[^\]]*\]\([^)]*\)"), ""),          # 圖片
    (re.compile(r"\[([^\]]*)\]\([^)]*\)"), r"\1"),      # [text](url) -> text
    (re.compile(r"\[(\d{1,3})\]"), ""),                  # [12] 註腳
    (re.compile(r"\[([^\]]+)\]"), r"\1"),                # 殘留 [text] -> text
    (re.compile(r"\*\*([^*]+)\*\*"), r"\1"),             # 粗體
    (re.compile(r"\*([^*\n]+)\*"), r"\1"),               # 斜體
    (re.compile(r"\$[^$\n]{1,80}\$"), ""),               # 行內數學
    (re.compile(r"</?[a-zA-Z][^>]*>"), ""),              # 殘留 HTML tag
    (re.compile(r"[​‎‏﻿]"), ""),     # 零寬/雙向控制字元
    (re.compile(r"\s*\n\s*"), " "),                       # block 內換行 -> 空白
    (re.compile(r"(?<=[一-鿿])\s+(?=[一-鿿])"), ""),  # CJK 間空白
    (re.compile(r"\s{2,}"), " "),                         # 空白收斂
]

CJK_RE = re.compile(r"[㐀-䶿一-鿿]")
SENT_SPLIT_RE = re.compile(r"(?<=[。！？；])")


def ensure_utf8_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        if stream and hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def page_included(pageid: int, seed: int, rate: float) -> bool:
    """Deterministic Bernoulli：只依 seed 與 pageid，與掃描順序無關。"""
    return random.Random(f"{seed}:{pageid}").random() < rate


def skip_title(title: str) -> bool:
    return (
        bool(SKIP_TITLE_RE.match(title))
        or "消歧義" in title
        or "消歧义" in title
        or "列表" in title
    )


def clean_markdown(md: str) -> list[str]:
    m = TAIL_RE.search(md)
    if m:
        md = md[: m.start()]
    blocks = re.split(r"\n\s*\n", md)
    out: list[str] = []
    for b in blocks:
        s = b.strip()
        if not s:
            continue
        if s.startswith(("#", "|", "{|", ">", "![")) or s.count("|") >= 3:
            continue
        if LIST_BLOCK_RE.match(s) or "$$" in s:
            continue
        for rx, rep in INLINE_RULES:
            s = rx.sub(rep, s)
        s = unicodedata.normalize("NFC", s).strip()
        if s:
            out.append(s)
    return out


def cjk_ok(s: str) -> bool:
    n = len(CJK_RE.findall(s))
    return n >= 50 and n / max(len(s), 1) >= 0.5


def accept_paragraphs(blocks: list[str], min_len: int, max_len: int) -> list[str]:
    paras: list[str] = []

    def flush(chunk: str) -> None:
        if min_len <= len(chunk) <= max_len and cjk_ok(chunk):
            paras.append(chunk)

    for s in blocks:
        if len(s) < min_len:
            continue
        if len(s) <= max_len:
            flush(s)
            continue
        # 超長 block：以句號類斷句貪婪聚合
        chunk = ""
        for part in (p for p in SENT_SPLIT_RE.split(s) if p):
            if chunk and len(chunk) + len(part) > max_len:
                flush(chunk)
                chunk = part
            else:
                chunk += part
        flush(chunk)
    return paras


def build_url(title: str) -> str:
    return "https://zh.wikipedia.org/zh-tw/" + urllib.parse.quote(
        title.replace(" ", "_")
    )


# ---------- 資料來源 ----------

def iter_pages_zetavg(progress_cb):
    """yield (pageid, title, raw_text, url)；raw_text 為 markdown。"""
    import pyarrow.dataset as pads
    from huggingface_hub import snapshot_download

    print(f"下載 {ZETAVG_REPO}（~8.2GB，可斷點續傳）…", flush=True)
    snap = snapshot_download(ZETAVG_REPO, repo_type="dataset", allow_patterns=["*.parquet"])
    files = sorted(str(p) for p in Path(snap).rglob("*.parquet"))
    if not files:
        sys.exit(f"錯誤：{snap} 下沒有 parquet 檔")
    ds = pads.dataset(files)
    missing = REQUIRED_COLUMNS - set(ds.schema.names)
    if missing:
        sys.exit(
            f"錯誤：{ZETAVG_REPO} schema 缺少欄位 {missing}，"
            f"請改用 --source wikimedia fallback"
        )
    total = ds.count_rows()
    print(f"共 {total:,} 頁，開始掃描…", flush=True)
    scanner = ds.scanner(
        columns=["pageid", "original_title", "markdown", "length"], batch_size=512
    )
    done = 0
    for batch in scanner.to_batches():
        pageids = batch.column("pageid")
        titles = batch.column("original_title")
        lengths = batch.column("length")
        mds = batch.column("markdown")
        for i in range(batch.num_rows):
            # 先做便宜的 metadata 過濾，抽中的頁才 materialize markdown 字串
            length = lengths[i].as_py() or 0
            title = titles[i].as_py() or ""
            pageid = pageids[i].as_py()
            yield pageid, title, length, (lambda i=i: mds[i].as_py() or ""), build_url(title)
        done += batch.num_rows
        progress_cb(done, total)


def iter_pages_wikimedia(progress_cb):
    """fallback：wikimedia/wikipedia zh + OpenCC s2twp。raw_text 為純文字。"""
    from datasets import load_dataset
    from opencc import OpenCC

    cc = OpenCC("s2twp")
    print(f"下載 wikimedia/wikipedia {WIKIMEDIA_CONFIG}（數 GB）…", flush=True)
    dset = load_dataset("wikimedia/wikipedia", WIKIMEDIA_CONFIG, split="train")
    total = len(dset)
    for done, row in enumerate(dset, 1):
        text = row["text"] or ""
        title = cc.convert(row["title"] or "")
        yield int(row["id"]), title, len(text), (
            lambda t=text: cc.convert(t)
        ), row["url"]
        if done % 10000 == 0:
            progress_cb(done, total)


def main() -> None:
    ensure_utf8_console()
    print(f"python: {sys.executable}")

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", choices=["zetavg", "wikimedia"], default="zetavg")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--target", type=int, default=50_000)
    ap.add_argument("--page-sample-rate", type=float, default=0.04)
    ap.add_argument("--max-paras-per-page", type=int, default=4)
    ap.add_argument("--min-len", type=int, default=100)
    ap.add_argument("--max-len", type=int, default=500)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    import pyarrow as pa
    import pyarrow.parquet as pq
    from tqdm import tqdm

    bar = tqdm(total=None, unit="頁", desc="掃描")

    def progress_cb(done: int, total: int) -> None:
        bar.total = total
        bar.n = done
        bar.refresh()

    n_scanned = n_eligible = n_pages_sampled = n_pages_kept = n_paras = n_dupe = 0
    seen: set[bytes] = set()
    candidates: list[tuple[int, int, str, str, str]] = []

    if args.source == "zetavg":
        pages = iter_pages_zetavg(progress_cb)
        clean_fn = clean_markdown
        # original_title 是條目原始標題,可能是簡體(內文已是 zh-tw 變體)——
        # 顯示用標題以 OpenCC 轉繁,URL 仍用原始標題(兩者維基都解析得到)
        from opencc import OpenCC

        _cc = OpenCC("s2twp")
        convert_title = _cc.convert
    else:
        pages = iter_pages_wikimedia(progress_cb)
        clean_fn = lambda t: [b.strip() for b in re.split(r"\n+", t) if b.strip()]
        convert_title = lambda t: t  # wikimedia 路徑在 iterator 內已轉繁

    for pageid, title, length, get_text, url in pages:
        n_scanned += 1
        if length < 600 or not title or skip_title(title):
            continue
        n_eligible += 1
        if not page_included(pageid, args.seed, args.page_sample_rate):
            continue
        n_pages_sampled += 1
        raw = get_text()
        if DISAMBIG_HEAD_RE.search(raw[:300]):
            continue
        paras = accept_paragraphs(clean_fn(raw), args.min_len, args.max_len)
        if not paras:
            continue
        n_pages_kept += 1
        title = convert_title(title)
        if len(paras) > args.max_paras_per_page:
            rng = random.Random(f"{args.seed}:para:{pageid}")
            idxs = sorted(rng.sample(range(len(paras)), args.max_paras_per_page))
            paras = [paras[j] for j in idxs]
        for j, text in enumerate(paras):
            h = hashlib.md5(text.encode("utf-8")).digest()
            if h in seen:
                n_dupe += 1
                continue
            seen.add(h)
            n_paras += 1
            candidates.append((pageid, j, title, text, url))
    bar.close()

    if len(candidates) < args.target:
        sys.exit(
            f"錯誤：只收集到 {len(candidates):,} 段 < 目標 {args.target:,}。"
            f"請調高 --page-sample-rate（例如 {args.page_sample_rate * 1.5:.3f}）重跑。"
        )

    # 與掃描順序完全無關的最終抽樣
    candidates.sort(key=lambda r: (r[0], r[1]))
    rng = random.Random(args.seed)
    sample = rng.sample(candidates, args.target)
    rng.shuffle(sample)

    table = pa.table(
        {
            "id": pa.array(range(len(sample)), type=pa.int32()),
            "pageid": pa.array([r[0] for r in sample], type=pa.int64()),
            "title": [r[2] for r in sample],
            "text": [r[3] for r in sample],
            "url": [r[4] for r in sample],
        }
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    # 用已開啟的 binary handle 寫，迴避 CJK 路徑的窄字元 I/O 問題
    with open(args.out, "wb") as f:
        pq.write_table(table, f, compression="zstd")

    lens = sorted(len(r[3]) for r in sample)
    print("\n===== Funnel =====")
    print(f"掃描頁數           : {n_scanned:,}")
    print(f"合格頁（長度/標題）: {n_eligible:,}")
    print(f"抽中頁             : {n_pages_sampled:,}")
    print(f"產出段落的頁       : {n_pages_kept:,}")
    print(f"候選段落（去重後） : {n_paras:,}（重複丟棄 {n_dupe:,}）")
    print(f"最終輸出           : {len(sample):,}")
    print("\n===== 段落長度 =====")
    print(
        f"min={lens[0]} p25={lens[len(lens)//4]} median={lens[len(lens)//2]} "
        f"p75={lens[3*len(lens)//4]} max={lens[-1]} "
        f"mean={sum(lens)/len(lens):.0f}"
    )
    print("\n===== 隨機 5 筆樣本 =====")
    for r in random.Random(args.seed + 1).sample(sample, 5):
        print(f"\n【{r[2]}】 {r[4]}")
        print(r[3])
    size_mb = args.out.stat().st_size / 1e6
    print(f"\n已寫入 {args.out}（{size_mb:.1f} MB）")


if __name__ == "__main__":
    main()
