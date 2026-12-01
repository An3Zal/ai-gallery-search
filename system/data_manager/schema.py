"""
사진 정보(PhotoRecord) 공통 데이터 형식

팀 전체가 이 형식을 기준으로 개발합니다. 필드를 추가/변경할 때는 팀 합의 후
SCHEMA_VERSION 을 올리고 README 의 표도 함께 고쳐 주세요.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any

from . import config

# 필드 이름: (타입, 필수 여부, 설명)
FIELDS: dict[str, tuple[tuple[type, ...], bool, str]] = {
    "photo_id":       ((str,), True,  "파일 해시 앞 12자리. 사진 고유 ID"),
    "file_name":      ((str,), True,  "사용자가 올린 원래 파일명"),
    "source_path":    ((str, type(None)), False, "원본 사진의 절대 경로 (폴더 등록). 업로드·bytes 면 null. 1.1 이하 데이터엔 없음"),
    "image_path":     ((str,), True,  "저장된 이미지 경로 (프로젝트 루트 기준 상대경로)"),
    "file_hash":      ((str,), True,  "원본 파일 SHA-256 (중복 확인용)"),
    "width":          ((int,), True,  "저장된 이미지 가로(px)"),
    "height":         ((int,), True,  "저장된 이미지 세로(px)"),
    "registered_at":  ((str,), True,  "등록 시각 ISO 8601"),
    "taken_at":       ((str, type(None)), False, "촬영 시각 ISO 8601. EXIF 없으면 null"),
    "location":       ((dict, type(None)), False, "{'lat': float, 'lon': float, 'name'?: str, 'country'?: str} 또는 null. name·country 는 주소 변환을 켰을 때만 (1.3)"),
    "is_screenshot":  ((bool,), True,  "스크린샷 여부 추정값"),
    "description":    ((str,), True,  "Vision이 만든 사진 설명 (검색용 문장)"),
    "keywords":       ((list,), True,  "Vision이 뽑은 키워드 목록"),
    "ocr_text":       ((str,), True,  "사진 속 글자. 없으면 빈 문자열"),
    "summary":        ((str,), True,  "화면에 보여줄 한 줄 요약"),
    "category":       ((str,), True,  f"{config.ALL_CATEGORIES} 중 하나"),
    "confidence":     ((float, int), True, "분류 신뢰도 0~1"),
    "is_manual_category": ((bool,), False, "사용자가 직접 고친 카테고리면 True (재분류에서 제외). 1.0 데이터엔 없음"),
    "vector_file_id": ((str, type(None)), False, "Vector Store 파일 ID. 등록 전이면 null"),
    "schema_version": ((str,), True,  "데이터 형식 버전"),
}


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def classification_text(record: dict[str, Any]) -> str:
    """Mock 분류기(키워드 규칙)에 넣을 텍스트. 실제 분류 모델은 사진을 입력으로 씁니다."""
    return " ".join([
        record.get("description", ""),
        " ".join(record.get("keywords", [])),
        record.get("ocr_text", ""),
    ]).strip()


def validate_record(record: dict[str, Any]) -> list[str]:
    """형식 오류 목록을 돌려줍니다. 빈 리스트면 정상."""
    errors = []
    for name, (types, required, _) in FIELDS.items():
        if name not in record:
            if required:
                errors.append(f"필수 필드 누락: {name}")
            continue
        if not isinstance(record[name], types):
            errors.append(f"{name} 타입 오류: {type(record[name]).__name__}")
    if record.get("category") not in config.ALL_CATEGORIES:
        category = record.get("category")
        errors.append(f"알 수 없는 카테고리: {category}")
    conf = record.get("confidence")
    if isinstance(conf, (int, float)) and not 0 <= conf <= 1:
        errors.append(f"confidence 범위 오류: {conf}")
    return errors
