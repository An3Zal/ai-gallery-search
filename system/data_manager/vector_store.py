"""
Vector Store 연동 지점 (검색 담당 김서현님과 협의)

데이터 시스템은 등록/삭제 시 아래 두 함수를 호출만 합니다.
실제 구현은 검색 쪽에서 만들어 주시면 이 파일 내용을 교체하거나 import 를 바꿉니다.
"""
from __future__ import annotations

from typing import Any

from . import config


def add_to_vector_store(record: dict[str, Any]) -> str | None:
    """사진 정보를 Vector Store 에 올리고 file_id 를 돌려줍니다."""
    if config.USE_MOCK_VECTOR_STORE:
        photo_id = record["photo_id"]
        return f"mock_file_{photo_id}"
    raise NotImplementedError("검색 팀 Vector Store 등록 함수와 연결 필요")


def remove_from_vector_store(vector_file_id: str | None) -> None:
    if not vector_file_id or config.USE_MOCK_VECTOR_STORE:
        return
    raise NotImplementedError("검색 팀 Vector Store 삭제 함수와 연결 필요")
