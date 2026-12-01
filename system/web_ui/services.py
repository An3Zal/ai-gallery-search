"""로컬 사진 등록, 조회 및 AI 검색 연결."""
from __future__ import annotations
import os
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any
from system import data_manager
from system.data_manager import PhotoError, config
from system.web_ui.local_gallery_service import MAX_FOLDER_IMAGES, run_local_operation, start_background_operation
from system.web_ui.ai_connection import is_ai_configured, initialize_ai, search_with_ai

KOREAN_CATEGORIES = list(config.CATEGORIES)

@dataclass(frozen=True)
class ServiceStatus:
    model_exists: bool
    registration_blockers: tuple[str, ...]
    review_items: tuple[str, ...]
    search_ready: bool = False
    local_only: bool = True


AI_SECONDS_PER_PHOTO = 45   # Vision + Vector Store 색인 대기 (실측 1장 약 15초, 여유 3배)


def initialize_services() -> ServiceStatus:
    exists = config.CLASSIFIER_MODEL_PATH.is_file()
    blockers = () if exists else ("수동 검토 필요: photo_siglip.joblib 파일이 없습니다.",)
    use_ai = is_ai_configured()
    analysis_note = (
        "AI 모드: 등록 시 Vision 설명·키워드·OCR을 만들고 Vector Store에 올립니다 (사진 1장 약 1원, 약 15초)."
        if use_ai else
        "로컬 모드: .env에 API 키가 없어 Vision 설명·키워드·OCR 및 Vector Store를 사용하지 않습니다."
    )
    return ServiceStatus(exists, blockers, (
        "실제 분류는 로컬 SigLIP 2와 joblib을 사용합니다.",
        analysis_note,
        "기존 Mock 사진은 자동 재분류하지 않습니다.",
        "갤러리는 선택 폴더와 개별 선택 사진을 표시합니다.",
    ), search_ready=use_ai, local_only=not use_ai)


def format_error(error: Exception) -> str:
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
    return data_manager.scan_folder(validate_folder(folder))


def list_selected_images(paths) -> list[dict[str, Any]]:
    """개별 선택 파일의 정보를 반환하고 동일 경로를 제거한다."""
    photos = []
    seen = set()
    output = config.DATA_DIR.resolve()
    for raw in paths:
        try:
            path = Path(raw).expanduser().resolve()
            if path in seen or output in path.parents or not path.is_file():
                continue
            if path.suffix.lower() not in config.SUPPORTED_EXTENSIONS:
                continue
            size = path.stat().st_size
            seen.add(path)
            photos.append(dict(file_name=path.name, source_path=str(path),
                               abs_image_path=str(path), extension=path.suffix.lower(), file_size=size))
        except (OSError, ValueError, RuntimeError):
            continue
    return photos


def list_folder_images(folder: str | Path) -> list[dict[str, Any]]:
    folder = validate_folder(folder)
    paths = []
    for path in sorted(folder.rglob("*")):
        try:
            if path.is_file() and path.resolve().is_relative_to(folder):
                paths.append(path)
        except (OSError, RuntimeError):
            continue
    return list_selected_images(paths)


def register_folder(folder: str | Path, limit: int | None = None, on_progress=None) -> dict[str, Any]:
    status = initialize_services()
    if status.registration_blockers:
        raise PhotoError(" ".join(status.registration_blockers))
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 1):
        raise ValueError("등록 장수는 1 이상의 정수여야 합니다.")
    limit = min(limit or MAX_FOLDER_IMAGES, MAX_FOLDER_IMAGES)
    use_ai = is_ai_configured()
    timeout = max(300, limit * AI_SECONDS_PER_PHOTO) if use_ai else 300
    return run_local_operation({"action": "register_folder", "folder": str(validate_folder(folder)), "limit": limit,
                                "use_ai": use_ai}, on_progress=on_progress, timeout=timeout)


def _date_text(value: str | date | None) -> str | None:
    return value.isoformat() if isinstance(value, date) else value or None


def list_photos(category: str | None = None, date_from=None, date_to=None) -> list[dict[str, Any]]:
    start, end = _date_text(date_from), _date_text(date_to)
    if start and end and start > end:
        raise ValueError("시작일은 종료일보다 늦을 수 없습니다.")
    return data_manager.list_photos(category=category, date_from=start, date_to=end)


def get_photo(photo_id: str) -> dict[str, Any] | None:
    return data_manager.get_photo(photo_id)


def delete_photo(photo_id: str) -> bool:
    # AI 모드면 Vector Store 문서·TXT 파일도 함께 삭제
    return run_local_operation({"action": "delete_photo", "photo_id": photo_id,
                                "use_ai": is_ai_configured()}, timeout=60)


def update_category(photo_id: str, category: str) -> dict[str, Any]:
    # 카테고리는 바로 저장하고, AI 모드면 검색 문서 교체(약 10초)는 뒤에서 처리해 화면이 기다리지 않게 함
    use_ai = is_ai_configured()
    result = run_local_operation({"action": "update_category", "photo_id": photo_id, "category": category,
                                  "use_ai": False, "defer_vector": use_ai}, timeout=30)
    if use_ai:
        start_background_operation({"action": "sync_vector", "photo_id": photo_id, "use_ai": True})
    return result


def ask_chatbot(message: str, history: list[dict], category: str | None = None) -> dict:
    if not is_ai_configured():
        raise RuntimeError("AI 검색 설정이 아직 준비되지 않았습니다.")
    return search_with_ai(message=message, history=history, category=category)


def resolve_photos(photo_ids: list[str]) -> list[dict[str, Any]]:
    photos = []
    for photo_id in dict.fromkeys(photo_ids):
        photo = get_photo(photo_id)
        if photo is not None:
            photos.append(photo)
    return photos
