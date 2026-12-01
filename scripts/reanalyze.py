"""
Vision 프롬프트(VISION_PROMPT)를 바꾼 뒤, 이미 등록된 사진을 다시 분석합니다.
저장된 JPEG 로 다시 분석해 설명·키워드·사진 속 글자·요약만 바꿉니다 (카테고리·직접 수정 여부는 그대로).
⚠️ 실제 OpenAI Vision 을 부릅니다 (1장 약 1원, 사진이 OpenAI 로 전송됨).

기본은 검색 문서가 있는 사진(AI 모드로 등록한 사진)만 다시 분석합니다. Mock 사진은 건너뜁니다.

    python scripts/reanalyze.py           # 다시 분석만
    python scripts/reanalyze.py --sync    # 검색 문서(Vector Store)도 교체 (.env 필요)
"""
import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from system.data_manager import analyzer, config, storage, vector_store  # noqa: E402
from system.data_manager.api import list_photos  # noqa: E402


def connect_search() -> None:
    """--sync: 실제 Vector Store 에 연결합니다."""
    from dotenv import load_dotenv
    from openai import OpenAI
    from system.search import configure_search

    load_dotenv(config.PROJECT_ROOT / ".env")
    store_id = os.getenv("VECTOR_STORE_ID", "").strip()
    if not store_id:
        sys.exit(".env 에 VECTOR_STORE_ID 가 없습니다.")
    configure_search(OpenAI(), store_id)
    config.USE_MOCK_VECTOR_STORE = False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sync", action="store_true", help="검색 문서(Vector Store)도 교체")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if args.sync:
        connect_search()

    targets = [storage.load_record(p["photo_id"]) for p in list_photos()]
    # 실제 검색 문서가 있는 사진만 (Mock 등록은 vector_file_id 가 "mock_file_..." 이라 제외)
    targets = [r for r in targets if r and str(r.get("vector_file_id") or "").startswith("file-")]
    print(f"다시 분석할 사진 {len(targets)}장 (약 {len(targets) * config.EST_KRW_PER_PHOTO:.0f}원)\n")

    done = failed = 0
    tokens = 0
    started = time.time()
    for record in targets:
        image_path = config.PROJECT_ROOT / record["image_path"]
        try:
            analysis, usage = analyzer.analyze_image_with_usage(image_path.read_bytes())
        except Exception as e:  # 한 장 실패해도 나머지는 계속
            print(f"[실패] {record['file_name']}: {e}")
            failed += 1
            continue
        record.update(analysis)
        tokens += usage.get("total_tokens", 0)
        if args.sync:
            try:
                record["vector_file_id"] = vector_store.update_vector_store(record)
            except Exception as e:  # 분석 결과는 저장하고 넘어감
                print(f"[warn] 검색 문서 교체 실패 ({record['photo_id']}): {e}")
        storage.save_record(record)
        done += 1
        file_name, keywords = record["file_name"], ", ".join(record["keywords"])
        print(f"{file_name}: {keywords}")
    seconds = time.time() - started
    print(f"\n다시 분석 {done}장 / 실패 {failed}장 / 토큰 {tokens:,} / {seconds:.0f}초")


if __name__ == "__main__":
    main()
