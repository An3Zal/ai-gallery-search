"""외부 API 없이 실제 분류·등록과 기존 갤러리 조회를 연결한다."""
from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from system import data_manager
from system.data_manager import PhotoError, config
from system.web_ui.local_gallery_service import MAX_FOLDER_IMAGES, run_local_operation

from system.web_ui.ai_connection import (
    is_ai_configured,
    initialize_ai,
    search_with_ai,
)

@dataclass(frozen=True)
class ServiceStatus:
    model_exists: bool
    registration_blockers: tuple[str, ...]
    review_items: tuple[str, ...]
    search_ready: bool = False
    local_only: bool = True


def initialize_services() -> ServiceStatus:
    """상태만 읽는다. API 키·클라이언트·외부 검색을 초기화하지 않는다."""
    exists = config.CLASSIFIER_MODEL_PATH.is_file()
    blockers = () if exists else ("수동 검토 필요: photo_siglip.joblib 파일이 없습니다.",)
    return ServiceStatus(exists, blockers, (
        "실제 분류는 로컬 SigLIP 2와 joblib을 사용합니다. 가중치·실행 환경이 준비되지 않으면 저장 전에 중단합니다.",
        "Vision 설명·키워드·OCR과 Vector Store·챗봇은 사용하지 않습니다.",
        "이전에 Mock으로 등록한 사진은 자동 재분류하지 않습니다. 기존 데이터의 전환 방식은 수동 검토 필요입니다.",
        "선택 폴더는 등록 대상입니다. 갤러리는 등록된 전체 사진을 조회합니다.",
    ))


def format_error(error: Exception) -> str:
    """사용자에게 보여줄 오류에서 환경에 설정된 비밀값을 제거한다."""
    message = str(error) or "요청을 처리하지 못했습니다. 다시 시도해 주세요."
    for name in ("OPENAI_API_KEY", "VECTOR_STORE_ID"):
        secret = os.getenv(name, "").strip()
        if secret:
            message = message.replace(secret, "[비공개]")
    return message


def validate_folder(raw: str | Path) -> Path:
    raw = str(raw)
    if not raw.strip():
        raise PhotoError("사진 폴더 경로를 입력해 주세요.")
    folder = Path(raw.strip().strip("\"'")).expanduser()
    if not folder.is_absolute():
        folder = config.PROJECT_ROOT / folder
    folder = folder.resolve()
    if not folder.is_dir():
        raise PhotoError("존재하지 않는 폴더입니다.")
    output = config.DATA_DIR.resolve()
    if folder == output or output in folder.parents or folder in output.parents:
        raise PhotoError("앱 저장 폴더(data/recall)를 포함하지 않는 원본 사진 폴더를 선택해 주세요.")
    return folder


def scan_folder(folder: str | Path) -> dict[str, Any]:
    return data_manager.scan_folder(validate_folder(str(folder)))


def register_folder(folder: str | Path, limit: int | None = None, on_progress=None) -> dict[str, Any]:
    status = initialize_services()
    if status.registration_blockers:
        raise PhotoError(" ".join(status.registration_blockers))
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 1):
        raise ValueError("등록 장수는 1 이상의 정수여야 합니다.")
    limit = min(limit or MAX_FOLDER_IMAGES, MAX_FOLDER_IMAGES)
    return run_local_operation({
        "action": "register_folder", "folder": str(validate_folder(folder)), "limit": limit,
    }, on_progress=on_progress)


def _date_text(value: str | date | None) -> str | None:
    if isinstance(value, date):
        return value.isoformat()
    return value or None


def list_photos(category: str | None = None, date_from=None, date_to=None) -> list[dict[str, Any]]:
    start, end = _date_text(date_from), _date_text(date_to)
    if start and end and start > end:
        raise ValueError("시작일은 종료일보다 늦을 수 없습니다.")
    return data_manager.list_photos(category=category, date_from=start, date_to=end)


def get_photo(photo_id: str) -> dict[str, Any] | None:
    return data_manager.get_photo(photo_id)


def delete_photo(photo_id: str) -> bool:
    return run_local_operation({"action": "delete_photo", "photo_id": photo_id}, timeout=30)


def update_category(photo_id: str, category: str) -> dict[str, Any]:
    return run_local_operation({"action": "update_category", "photo_id": photo_id, "category": category}, timeout=30)


def ask_chatbot(
    message: str,
    history: list[dict],
    category: str | None = None,
) -> dict:

    if not is_ai_configured():
        raise RuntimeError(
            "AI 검색 설정이 아직 준비되지 않았습니다."
        )

    return search_with_ai(
        message=message,
        history=history,
        category=category,
    )

def resolve_photos(photo_ids: list[str]) -> list[dict[str, Any]]:
    """응답 순서를 유지하고, 중복되거나 이미 삭제된 사진은 제외한다."""
    photos = []
    for photo_id in dict.fromkeys(photo_ids):
        photo = get_photo(photo_id)
        if photo is not None:
            photos.append(photo)
    return photos
