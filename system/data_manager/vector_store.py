"""
Vector Store 연동 지점 (검색 담당 김서현님과 합의, 2026-11-29)

역할 분담
- 데이터 쪽(이 파일): PhotoRecord → 검색 문서(TXT 내용 + attributes) 생성, 등록·삭제·재분류 시 호출
- 검색 쪽(system/search/vector_store.py, 김서현님): 문서를 Vector Store 에 올리고 지우고 갱신

검색 쪽 함수 규격 (document 는 build_search_document() 결과)
    add_to_vector_store(document: dict) -> str               # file_id
    update_vector_store(file_id: str, document: dict) -> str  # 재등록 후 새 file_id
    remove_from_vector_store(file_id: str) -> None
"""
from __future__ import annotations

from datetime import datetime
from typing import Any

from . import config


def _to_ts(iso_text: str) -> int:
    """ISO 8601 → 유닉스 시간(초). 시간대 없는 값은 config.LOCAL_TZ(한국 시간)로 봅니다."""
    dt = datetime.fromisoformat(iso_text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=config.LOCAL_TZ)
    return int(dt.timestamp())


def build_search_document(record: dict[str, Any]) -> dict[str, Any]:
    """
    PhotoRecord 로 Vector Store 에 올릴 문서를 만듭니다.
    반환: {"photo_id": str, "text": str, "attributes": dict}  (파일 이름 {photo_id}.txt 는 검색 쪽에서 만듦)
    attributes 값은 str / int / bool 만 씁니다 (Vector Store 제약). 촬영일이 없으면 taken_ts 는 넣지 않습니다.
    """
    taken_at = record.get("taken_at")
    location = record.get("location")
    photo_id = record["photo_id"]
    category = record["category"]
    registered_at = record["registered_at"]
    taken_day = taken_at[:10] if taken_at else "없음"
    registered_day = registered_at[:10]
    keywords = ", ".join(record.get("keywords", []))
    lines = [
        f"photo_id: {photo_id}",
        f"카테고리: {category}",
        f"촬영일: {taken_day}",
        f"등록일: {registered_day}",
    ]
    if location:
        lat, lon = location["lat"], location["lon"]
        name, country = location.get("name"), location.get("country")
        if name:
            # 주소를 글로 넣어야 "일본에서 찍은 사진" 같은 검색이 됨 (한국 주소는 나라 이름이 빠져 있어 덧붙임)
            place = name if not country or country in name else f"{name} ({country})"
            lines.append(f"촬영 위치: {place} (위도 {lat:.5f}, 경도 {lon:.5f})")
        else:
            lines.append(f"촬영 위치: 위도 {lat:.5f}, 경도 {lon:.5f}")
    summary, description, ocr_text = record["summary"], record["description"], record["ocr_text"]
    lines += [
        f"요약: {summary}",
        f"설명: {description}",
        f"키워드: {keywords}",
        f"사진 속 글자: {ocr_text}",
    ]

    attributes: dict[str, Any] = {
        "photo_id": photo_id,
        "category": category,
        "has_taken_at": bool(taken_at),
        "registered_ts": _to_ts(registered_at),
        "is_screenshot": bool(record["is_screenshot"]),
    }
    if taken_at:
        attributes["taken_ts"] = _to_ts(taken_at)
    return {"photo_id": photo_id, "text": "\n".join(lines), "attributes": attributes}


def add_to_vector_store(record: dict[str, Any]) -> str | None:
    """사진 정보를 Vector Store 에 올리고 file_id 를 돌려줍니다."""
    document = build_search_document(record)
    if config.USE_MOCK_VECTOR_STORE:
        photo_id = record["photo_id"]
        return f"mock_file_{photo_id}"
    from system.search import vector_store as search_store  # 검색 쪽 구현 (최종 연동 시)
    return search_store.add_to_vector_store(document)


def update_vector_store(record: dict[str, Any]) -> str | None:
    """카테고리 등이 바뀐 사진의 문서·attributes 를 함께 갱신하고 새 file_id 를 돌려줍니다."""
    file_id = record.get("vector_file_id")
    if not file_id:
        return add_to_vector_store(record)
    document = build_search_document(record)
    if config.USE_MOCK_VECTOR_STORE:
        return file_id
    from system.search import vector_store as search_store
    return search_store.update_vector_store(file_id, document)


def remove_from_vector_store(vector_file_id: str | None) -> None:
    if not vector_file_id or config.USE_MOCK_VECTOR_STORE:
        return
    from system.search import vector_store as search_store
    search_store.remove_from_vector_store(vector_file_id)
