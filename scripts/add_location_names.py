"""
이미 등록된 사진 중 GPS 좌표는 있는데 주소가 없는 사진에 촬영 위치 주소를 채웁니다.
좌표만 OpenStreetMap 으로 전송됩니다 (사진은 안 보냄). 1초에 1곳씩, 같은 장소는 한 번만 묻습니다.

    python scripts/add_location_names.py           # 주소만 채움
    python scripts/add_location_names.py --sync    # Vector Store 검색 문서도 새 주소로 교체 (.env 필요)
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from system.data_manager import config, geocode, storage, vector_store  # noqa: E402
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
    ap.add_argument("--sync", action="store_true", help="검색 문서(Vector Store)도 새 주소로 교체")
    args = ap.parse_args()
    # 해외 주소의 한자 등이 윈도우 콘솔(cp949)에서 오류 나지 않게
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    config.USE_REVERSE_GEOCODE = True
    if args.sync:
        connect_search()

    updated = synced = 0
    for item in list_photos():
        record = storage.load_record(item["photo_id"])
        if record is None or not geocode.add_location_name(record.get("location")):
            continue
        if args.sync and record.get("vector_file_id"):
            try:
                record["vector_file_id"] = vector_store.update_vector_store(record)
                synced += 1
            except Exception as e:  # 검색 문서 교체 실패해도 주소는 저장
                print(f"[warn] 검색 문서 교체 실패 ({record['photo_id']}): {e}")
        storage.save_record(record)
        updated += 1
        file_name, place = record["file_name"], record["location"]["name"]
        print(f"{file_name}: {place}")
    print(f"\n주소 추가 {updated}장 / 검색 문서 교체 {synced}장")


if __name__ == "__main__":
    main()
