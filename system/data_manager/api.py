"""
팀원에게 제공하는 함수 (이 파일만 import 해서 쓰면 됩니다)

    from system.data_manager.api import (
        scan_folder, register_folder, register_photo, get_photo, list_photos, delete_photo,
        update_category, classify_photo, get_photo_detail)
"""
from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any, BinaryIO

from . import analyzer, classifier, config, geocode, preprocess, schema, storage, vector_store


class PhotoError(Exception):
    """화면에 그대로 보여줘도 되는 메시지를 담은 오류."""


def _read_input(file: Any) -> tuple[bytes, str, str | None]:
    """Streamlit UploadedFile / 파일 경로 / 열린 파일 / bytes 모두 지원. 반환: (내용, 파일명, 원본 절대경로 또는 None)"""
    if isinstance(file, (str, Path)):
        p = Path(file).resolve()
        try:
            return p.read_bytes(), p.name, str(p)
        except OSError as e:
            raise PhotoError(f"파일을 읽을 수 없습니다: {p.name}") from e
    if isinstance(file, (bytes, bytearray)):
        return bytes(file), "upload.jpg", None
    if hasattr(file, "getvalue"):           # Streamlit UploadedFile
        return file.getvalue(), getattr(file, "name", "upload.jpg"), None
    if hasattr(file, "read"):
        return file.read(), Path(getattr(file, "name", "upload.jpg")).name, None
    raise PhotoError("지원하지 않는 입력 형식입니다.")


def register_photo(file: str | Path | bytes | BinaryIO, *, mock_hint: str | None = None) -> dict[str, Any]:
    """
    사진 1장을 등록합니다. 전처리 → 중복 확인 → EXIF → Vision → 분류 → 저장 → Vector Store.

    입력: 파일 경로(원본 위치를 source_path 로 저장), Streamlit UploadedFile, bytes 중 하나
    반환: {"photo_id": str, "is_duplicate": bool, "record": dict}
          is_duplicate=True 면 이미 등록된 사진이라 분석을 건너뛴 것
    오류: PhotoError (지원하지 않는 형식, 분석 실패 등)
    """
    data, file_name, source_path = _read_input(file)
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
    geocode.add_location_name(exif["location"])   # 켜져 있을 때만 좌표 → 주소 (실패해도 등록 진행)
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
        "source_path": source_path,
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
    # 재분류(classify_photo)와 같은 결과가 나오도록 저장할 JPEG 로 분류
    record.update(_classify(preprocess.load_image(jpeg), record))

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


def _new_images(folder: str | Path) -> tuple[list[Path], list[Path]]:
    """폴더(하위 폴더 포함)의 사진 전체와, 그중 아직 등록 안 된 사진. 등록 여부는 원본 경로(source_path)로 빠르게 판단."""
    folder_path = Path(str(folder).strip().strip("\"'")).expanduser()   # 탐색기 "경로로 복사"의 따옴표 제거
    if not folder_path.is_dir():
        raise PhotoError(f"폴더를 찾을 수 없습니다: {folder}")
    images = sorted(p.resolve() for p in folder_path.rglob("*")
                    if p.is_file() and p.suffix.lower() in config.SUPPORTED_EXTENSIONS)
    known = {item.get("source_path") for item in storage.load_index().values()}
    return images, [p for p in images if str(p) not in known]


def scan_folder(folder: str | Path) -> dict[str, Any]:
    """
    등록 전 미리 보기 (Vision 호출 없음). 화면에서 "새 사진 N장, 약 M분, 약 K원" 안내용.
    반환: {"total", "new", "registered", "est_seconds", "est_cost_won"}
          new 는 원본 경로 기준이라, 다른 경로에 있는 같은 사진도 new 로 셉니다 (등록 때 중복 처리되어 비용 없음).
    오류: PhotoError (폴더 없음)
    """
    images, new = _new_images(folder)
    return {
        "total": len(images),
        "new": len(new),
        "registered": len(images) - len(new),
        "est_seconds": round(len(new) * config.EST_SECONDS_PER_PHOTO),
        "est_cost_won": round(len(new) * config.EST_KRW_PER_PHOTO),
    }


def register_folder(folder: str | Path,
                    limit: int | None = None,
                    on_progress: Callable[[int, int, str], None] | None = None) -> dict[str, Any]:
    """
    폴더(하위 폴더 포함)의 새 사진을 등록·분류합니다. 이미 등록된 사진은 건너뜁니다.
    limit: 이번에 처리할 최대 장수. None 이면 config.FOLDER_REGISTER_LIMIT (기본 폴더 전체)
    on_progress(처리한 수, 이번에 처리할 수, 파일명): 1장 끝날 때마다 호출 (st.progress 연결용)
    반환: {"registered", "duplicates", "failed": [{"file", "error"}], "remaining"}
          한 장이 실패해도 멈추지 않고 failed 에 담고 계속합니다. remaining 은 limit 때문에 남은 장수
    오류: PhotoError (폴더 없음)
    """
    _, new = _new_images(folder)
    limit = config.FOLDER_REGISTER_LIMIT if limit is None else limit
    todo = new if limit is None else new[:limit]
    result: dict[str, Any] = {"registered": 0, "duplicates": 0, "failed": [], "remaining": len(new) - len(todo)}
    for done, path in enumerate(todo, 1):
        try:
            res = register_photo(path)
            result["duplicates" if res["is_duplicate"] else "registered"] += 1
        except PhotoError as e:
            result["failed"].append({"file": str(path), "error": str(e)})
        if on_progress:
            on_progress(done, len(todo), path.name)
    return result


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


def _classify(img: Any, record: dict[str, Any]) -> dict[str, Any]:
    try:
        return classifier.classify(img, record)
    except Exception as e:  # 모델 파일 없음, 카테고리 불일치, torch 미설치 등
        raise PhotoError(f"사진 분류에 실패했습니다: {e}") from e


def classify_photo(photo_id: str) -> dict[str, Any]:
    """
    저장된 이미지로 다시 분류합니다 (저장은 하지 않음). Vision 을 다시 부르지 않아 API 비용이 들지 않습니다.
    Function Calling 용 반환: {"photo_id", "category", "confidence"}
    오류: PhotoError (없는 photo_id, 분류 실패)
    """
    record = storage.load_record(photo_id)
    if record is None:
        raise PhotoError(f"사진을 찾을 수 없습니다: {photo_id}")
    image_path = config.PROJECT_ROOT / record["image_path"]
    try:
        img = preprocess.load_image(image_path.read_bytes())
    except (OSError, ValueError) as e:
        raise PhotoError(f"저장된 사진을 열 수 없습니다: {photo_id}") from e
    result = _classify(img, record)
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


DETAIL_FIELDS = ("photo_id", "category", "confidence", "taken_at", "location", "summary", "description",
                 "keywords", "ocr_text", "is_screenshot")


def get_photo_detail(photo_id: str) -> dict[str, Any]:
    """
    챗봇용 사진 상세 정보 (Function Calling). keywords·is_screenshot·confidence 는 김서현님 검색 쪽에 맞춰 추가 (11-30).
    반환: {"photo_id", "category", "confidence", "taken_at", "location", "summary", "description", "keywords",
           "ocr_text", "is_screenshot"}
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
    "description": "사진 1장의 촬영일, 촬영 위치, 카테고리와 분류 신뢰도, 요약, 설명, 키워드, 사진 속 글자(OCR), "
                   "스크린샷 여부를 조회합니다. "
                   "특정 사진에 대한 질문이나 후속 질문에 답할 때 사용합니다.",
    "parameters": {
        "type": "object",
        "properties": {"photo_id": {"type": "string", "description": "사진 ID"}},
        "required": ["photo_id"],
        "additionalProperties": False,
    },
    "strict": True,
}
