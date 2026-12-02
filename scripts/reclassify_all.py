"""
카테고리나 분류 모델이 바뀌었을 때 전체 사진을 다시 분류합니다.
Vision 결과는 저장된 것을 쓰므로 API 비용이 들지 않습니다.
사용자가 화면에서 직접 고친 카테고리는 바꾸지 않습니다.

    python scripts/reclassify_all.py                 # config 의 분류기(기본 Mock)로
    python scripts/reclassify_all.py --real          # 실제 분류 모델로 (Mock 사진은 건너뜀)
    python scripts/reclassify_all.py --real --sync   # 카테고리가 바뀐 사진의 검색 문서(Vector Store)도 교체 (.env 필요)
"""
import argparse
import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from system.data_manager import config, storage  # noqa: E402
from system.data_manager.api import apply_classification, classify_photo, list_photos  # noqa: E402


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
    ap.add_argument("--real", action="store_true", help="실제 분류 모델 사용 (Mock 사진은 건너뜀)")
    ap.add_argument("--sync", action="store_true", help="카테고리가 바뀐 사진의 검색 문서도 교체")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if args.real:
        config.USE_MOCK_CLASSIFIER = False
    if args.sync:
        connect_search()

    counts: Counter[str] = Counter()
    changed = skipped = mock = 0
    for photo in list_photos():
        record = storage.load_record(photo["photo_id"])
        if args.real and str(record.get("vector_file_id") or "").startswith("mock_file_"):
            mock += 1   # 색 배경 가짜 사진은 실제 모델로 분류할 의미가 없음
            continue
        before = record["category"]
        result = classify_photo(photo["photo_id"])
        if apply_classification(photo["photo_id"], result):
            counts[result["category"]] += 1
            if result["category"] != before:
                changed += 1
                print(f"{record['file_name']}: {before} → {result['category']} ({result['confidence']:.2f})")
        else:
            skipped += 1
    print("\n재분류 완료:", dict(counts), f"/ 카테고리 바뀜 {changed}장 / 직접 수정이라 건너뜀 {skipped}장"
          + (f" / Mock 사진 건너뜀 {mock}장" if mock else ""))


if __name__ == "__main__":
    main()
