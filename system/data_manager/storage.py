"""
저장소: 이미지 파일 + 사진별 JSON + 전체 index.json
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from . import config

_INDEX_FIELDS = ("photo_id", "file_name", "source_path", "image_path", "category", "confidence",
                 "summary", "taken_at", "registered_at", "is_screenshot", "is_manual_category")


def ensure_dirs() -> None:
    for d in (config.IMAGE_DIR, config.METADATA_DIR):
        d.mkdir(parents=True, exist_ok=True)


def _meta_path(photo_id: str) -> Path:
    return config.METADATA_DIR / f"{photo_id}.json"


def image_path_for(photo_id: str) -> Path:
    return config.IMAGE_DIR / f"{photo_id}.jpg"


def exists(photo_id: str) -> bool:
    return _meta_path(photo_id).exists()


def load_record(photo_id: str) -> dict[str, Any] | None:
    p = _meta_path(photo_id)
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def save_record(record: dict[str, Any]) -> None:
    ensure_dirs()
    _meta_path(record["photo_id"]).write_text(
        json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    index = load_index()
    index[record["photo_id"]] = {k: record.get(k) for k in _INDEX_FIELDS}
    _write_index(index)


def save_image(photo_id: str, jpeg_bytes: bytes) -> None:
    ensure_dirs()
    image_path_for(photo_id).write_bytes(jpeg_bytes)


def delete_files(photo_id: str) -> None:
    for p in (_meta_path(photo_id), image_path_for(photo_id)):
        if p.exists():
            p.unlink()
    index = load_index()
    if index.pop(photo_id, None) is not None:
        _write_index(index)


def load_index() -> dict[str, dict[str, Any]]:
    if not config.INDEX_PATH.exists():
        return {}
    return json.loads(config.INDEX_PATH.read_text(encoding="utf-8"))


def _write_index(index: dict[str, Any]) -> None:
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    tmp = config.INDEX_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(config.INDEX_PATH)
