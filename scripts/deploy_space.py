"""建立/更新 HF Space（Gradio SDK、免費 cpu-basic），只推 app.py + requirements.txt + README.md。

用 allow_patterns 白名單上傳，保證 .env / data/ 絕不外洩。重跑即重新部署。
推送後輪詢 build 狀態直到 RUNNING 或失敗。
"""

from __future__ import annotations

import argparse
import sys
import time

from hf_auth import PROJECT_ROOT, get_token

SPACE_FILES = ["app.py", "requirements.txt", "README.md"]
OK_STAGES = {"RUNNING", "RUNNING_BUILDING"}
FAIL_STAGES = {"BUILD_ERROR", "RUNTIME_ERROR", "CONFIG_ERROR", "NO_APP_FILE"}


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if stream and hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    print(f"python: {sys.executable}")

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--space-name", default="zhtw-wiki-semantic-search")
    # 2026 起 HF 政策:免費帳號建 Gradio Space 只能選 ZeroGPU,cpu-basic 要 PRO。
    # 本 app 全程 CPU 程式碼,跑在 ZeroGPU 硬體的 host CPU 上即可(不呼叫 GPU)。
    ap.add_argument("--hardware", default="zero-a10g",
                    help="cpu-basic 需 PRO 訂閱;免費帳號用 zero-a10g(ZeroGPU)")
    ap.add_argument("--poll-minutes", type=int, default=20)
    ap.add_argument("--no-poll", action="store_true")
    args = ap.parse_args()

    # 推送前 sanity check：不得殘留 placeholder
    for name in SPACE_FILES:
        p = PROJECT_ROOT / name
        if not p.exists():
            sys.exit(f"錯誤：{p} 不存在")
        if "<HF_USERNAME>" in p.read_text(encoding="utf-8"):
            sys.exit(f"錯誤：{name} 內還有 <HF_USERNAME> placeholder，請先回填真實 repo id")

    from huggingface_hub import HfApi

    api = HfApi(token=get_token())
    user = api.whoami()["name"]
    space_id = f"{user}/{args.space_name}"
    url = f"https://huggingface.co/spaces/{space_id}"

    try:
        api.create_repo(
            space_id,
            repo_type="space",
            space_sdk="gradio",
            space_hardware=args.hardware,
            exist_ok=True,
        )
    except Exception as e:
        if "402" in str(e):
            sys.exit(
                f"錯誤:HF 回應 402 Payment Required(hardware={args.hardware})。"
                "免費帳號目前只能建 ZeroGPU Gradio Space(--hardware zero-a10g);"
                "cpu-basic 需要 PRO 訂閱(https://huggingface.co/pro)。"
            )
        raise
    api.upload_folder(
        folder_path=str(PROJECT_ROOT),
        repo_id=space_id,
        repo_type="space",
        allow_patterns=SPACE_FILES,
        commit_message="deploy zhtw-wiki-semantic-search",
    )
    print(f"已推送 {SPACE_FILES} → {url}")

    if args.no_poll:
        return
    print("輪詢 build 狀態(每 15 秒)…")
    deadline = time.monotonic() + args.poll_minutes * 60
    last_stage = None
    while time.monotonic() < deadline:
        stage = api.get_space_runtime(space_id).stage
        if stage != last_stage:
            print(f"  [{time.strftime('%H:%M:%S')}] {stage}", flush=True)
            last_stage = stage
        if stage in OK_STAGES:
            print(f"\nSpace 已上線:{url}")
            return
        if stage in FAIL_STAGES:
            print(f"\n部署失敗（{stage}）,build log:{url}?logs=build")
            sys.exit(1)
        time.sleep(15)
    print(f"\n超過 {args.poll_minutes} 分鐘仍未 RUNNING,請看 {url}?logs=build")
    sys.exit(1)


if __name__ == "__main__":
    main()
