"""
팀원에게 제공하는 함수 (이 파일만 import 해서 쓰면 됩니다)

    from system.data_manager.api import (
        register_photo, get_photo, list_photos, delete_photo, update_category,
        classify_photo, get_photo_detail)
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, BinaryIO

from . import analyzer, classifier, config, preprocess, schema, storage, vector_store


class PhotoError(Exception):
    """화면에 그대로 보여줘도 되는 메시지를 담은 오류."""


def _read_input(file: Any) -> tuple[bytes, str]:
    """Streamlit UploadedFile / 파일 경로 / 열린 파일 / bytes 모두 지원."""
    if isinstance(file, (str, Path)):
        p = Path(file)
        return p.read_bytes(), p.name
    if isinstance(file, (bytes, bytearray)):
        return bytes(file), "upload.jpg"
    if hasattr(file, "getvalue"):           # Streamlit UploadedFile
        return file.getvalue(), getattr(file, "name", "upload.jpg")
    if hasattr(file, "read"):
        return file.read(), Path(getattr(file, "name", "upload.jpg")).name
    raise PhotoError("지원하지 않는 입력 형식입니다.")


def register_photo(file: str | Path | bytes | BinaryIO, *, mock_hint: str | None = None) -> dict[str, Any]:
    """
    사진 1장을 등록합니다. 전처리 → 중복 확인 → EXIF → Vision → 분류 → 저장 → Vector Store.

    입력: Streamlit UploadedFile, 파일 경로, bytes 중 하나
    반환: {"photo_id": str, "is_duplicate": bool, "record": dict}
          is_duplicate=True 면 이미 등록된 사진이라 분석을 건너뛴 것
    오류: PhotoError (지원하지 않는 형식, 분석 실패 등)
    """
    data, file_name = _read_input(file)
    if Path(file_name).suffix.lower() not in config.SUPPORTED_EXTENSIONS:
        raise PhotoError(f"지원하지 않는 파일 형식입니다: {file_name}")

    fhash = preprocess.file_hash(data)
    photo_id = fhash[:12]
    if storage.exists(photo_id):
        return {"photo_id": photo_id, "is_duplicate": True, "record": storage.load_record(photo_id)}

    try:
        raw = preprocess.load_image(data)
    except ValueError as e:
        raise PhotoError(str(e)) from e
    exif = preprocess.extract_exif(data)
    screenshot = preprocess.is_screenshot(file_name, raw, exif)
    img = preprocess.normalize(raw)
    jpeg = preprocess.to_jpeg_bytes(img)

    try:
        analysis = analyzer.analyze_image(jpeg, hint=mock_hint)
    except Exception as e:
        raise PhotoError(f"이미지 분석에 실패했습니다: {e}") from e

    record: dict[str, Any] = {
        "photo_id": photo_id,
        "file_name": file_name,
        "image_path": str(storage.image_path_for(photo_id).relative_to(config.PROJECT_ROOT)),
        "file_hash": fhash,
        "width": img.width,
        "height": img.height,
        "registered_at": schema.now_iso(),
        "taken_at": exif["taken_at"],
        "location": exif["location"],
        "is_screenshot": screenshot,
        **analysis,
        "is_manual_category": False,
        "vector_file_id": None,
        "schema_version": config.SCHEMA_VERSION,
    }
    record.update(classifier.classify_text(schema.classification_text(record)))

    errors = schema.validate_record(record)
    if errors:
        raise PhotoError("데이터 형식 오류: " + ", ".join(errors))

    storage.save_image(photo_id, jpeg)
    storage.save_record(record)

    try:
        record["vector_file_id"] = vector_store.add_to_vector_store(record)
        storage.save_record(record)
    except Exception as e:  # 검색 등록 실패해도 사진 등록은 유지
        print(f"[warn] Vector Store 등록 실패 ({photo_id}): {e}")

    return {"photo_id": photo_id, "is_duplicate": False, "record": record}


def get_photo(photo_id: str) -> dict[str, Any] | None:
    """
    사진 1장의 전체 정보를 돌려줍니다. 없으면 None.
    반환 dict 에 "abs_image_path"(절대경로) 를 추가로 넣어 st.image() 에 바로 쓸 수 있게 합니다.
    """
    record = storage.load_record(photo_id)
    if record is None:
        return None
    record["abs_image_path"] = str(config.PROJECT_ROOT / record["image_path"])
    return record


def list_photos(category: str | None = None,
                date_from: str | None = None,
                date_to: str | None = None) -> list[dict[str, Any]]:
    """
    조건에 맞는 사진 요약 목록 (최신 등록순).
    - category: config.ALL_CATEGORIES 중 하나. None 또는 "전체" 면 전체
    - date_from / date_to: "YYYY-MM-DD". 촬영일(taken_at) 기준, 없으면 등록일 기준
    반환 항목: photo_id, file_name, image_path, abs_image_path, category, confidence,
               summary, taken_at, registered_at, is_screenshot
    """
    def day(item: dict[str, Any]) -> str:
        return (item.get("taken_at") or item["registered_at"])[:10]

    items = list(storage.load_index().values())
    if category and category != "전체":
        items = [i for i in items if i["category"] == category]
    if date_from:
        items = [i for i in items if day(i) >= date_from]
    if date_to:
        items = [i for i in items if day(i) <= date_to]
    items.sort(key=lambda i: i["registered_at"], reverse=True)
    for i in items:
        i["abs_image_path"] = str(config.PROJECT_ROOT / i["image_path"])
    return items


def delete_photo(photo_id: str) -> bool:
    """이미지 파일, JSON, index, Vector Store 를 함께 지웁니다. 없던 사진이면 False."""
    record = storage.load_record(photo_id)
    if record is None:
        return False
    vector_store.remove_from_vector_store(record.get("vector_file_id"))
    storage.delete_files(photo_id)
    return True


def classify_photo(photo_id: str) -> dict[str, Any]:
    """
    저장된 분석 결과로 다시 분류합니다. Vision 을 다시 부르지 않아 비용이 들지 않습니다.
    Function Calling 용 반환: {"photo_id", "category", "confidence"}
    오류: PhotoError (없는 photo_id)
    """
    record = storage.load_record(photo_id)
    if record is None:
        raise PhotoError(f"사진을 찾을 수 없습니다: {photo_id}")
    result = classifier.classify_text(schema.classification_text(record))
    return {"photo_id": photo_id, **result}


def _save_category(record: dict[str, Any], category: str, confidence: float, is_manual: bool) -> None:
    """카테고리 저장. 바뀌었으면 Vector Store 문서·attributes 도 함께 갱신합니다 (새 file_id 저장)."""
    changed = record["category"] != category
    record["category"] = category
    record["confidence"] = confidence
    record["is_manual_category"] = is_manual
    storage.save_record(record)
    if not changed:
        return
    photo_id = record["photo_id"]
    try:
        record["vector_file_id"] = vector_store.update_vector_store(record)
        storage.save_record(record)
    except Exception as e:  # 검색 갱신 실패해도 카테고리 저장은 유지
        print(f"[warn] Vector Store 갱신 실패 ({photo_id}): {e}")


def update_category(photo_id: str, category: str) -> dict[str, Any]:
    """
    사용자가 화면에서 카테고리를 직접 고칠 때 씁니다 (박종완님).
    confidence 는 1.0, is_manual_category 는 True 로 저장되고, 이후 재분류에서 바뀌지 않습니다.
    반환: 바뀐 PhotoRecord + abs_image_path (get_photo 와 같은 형식)
    오류: PhotoError (없는 photo_id, config.ALL_CATEGORIES 에 없는 카테고리)
    """
    record = storage.load_record(photo_id)
    if record is None:
        raise PhotoError(f"사진을 찾을 수 없습니다: {photo_id}")
    if category not in config.ALL_CATEGORIES:
        raise PhotoError(f"알 수 없는 카테고리입니다: {category}")
    _save_category(record, category, 1.0, is_manual=True)
    record["abs_image_path"] = str(config.PROJECT_ROOT / record["image_path"])
    return record


def apply_classification(photo_id: str, result: dict[str, Any]) -> bool:
    """
    재분류 결과 저장 (scripts/reclassify_all.py 에서 사용).
    사용자가 직접 고친 사진(is_manual_category=True)은 건너뜁니다. 저장했으면 True.
    """
    record = storage.load_record(photo_id)
    if record is None or record.get("is_manual_category"):
        return False
    _save_category(record, result["category"], result["confidence"], is_manual=False)
    return True


DETAIL_FIELDS = ("photo_id", "category", "taken_at", "location", "summary", "description", "ocr_text")


def get_photo_detail(photo_id: str) -> dict[str, Any]:
    """
    챗봇용 사진 상세 정보 (Function Calling).
    반환: {"photo_id", "category", "taken_at", "location", "summary", "description", "ocr_text"}
    오류: PhotoError (없는 photo_id)
    """
    record = storage.load_record(photo_id)
    if record is None:
        raise PhotoError(f"사진을 찾을 수 없습니다: {photo_id}")
    return {k: record.get(k) for k in DETAIL_FIELDS}


# Function Calling 등록용 스키마 (김서현님 사용)
CLASSIFY_PHOTO_TOOL = {
    "type": "function",
    "name": "classify_photo",
    "description": "저장된 사진의 카테고리와 신뢰도를 분류 모델로 예측합니다.",
    "parameters": {
        "type": "object",
        "properties": {"photo_id": {"type": "string", "description": "사진 ID"}},
        "required": ["photo_id"],
        "additionalProperties": False,
    },
    "strict": True,
}

GET_PHOTO_DETAIL_TOOL = {
    "type": "function",
    "name": "get_photo_detail",
    "description": "사진 1장의 촬영일, 촬영 위치, 카테고리, 요약, 설명, 사진 속 글자(OCR)를 조회합니다. "
                   "특정 사진에 대한 질문이나 후속 질문에 답할 때 사용합니다.",
    "parameters": {
        "type": "object",
        "properties": {"photo_id": {"type": "string", "description": "사진 ID"}},
        "required": ["photo_id"],
        "additionalProperties": False,
    },
    "strict": True,
}
