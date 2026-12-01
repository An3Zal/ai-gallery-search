"""백엔드 원본을 변경하지 않고 격리된 프로세스에서 로컬 등록·수정·삭제한다."""
from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path
import re
import sys
import time

from system.web_ui.model_test_worker import _load_runtime

MAX_FOLDER_IMAGES = 20


def emit(event: dict) -> None:
    sys.__stdout__.write(json.dumps(event, ensure_ascii=True) + "\n")
    sys.__stdout__.flush()


def no_analysis(*args, **kwargs) -> dict:
    return {"description": "", "keywords": [], "ocr_text": "", "summary": ""}


def no_vector_store(*args, **kwargs) -> None:
    return None


def connect_search() -> None:
    """AI 모드: 이 작업 프로세스에서 검색 모듈(Vector Store)을 연결한다."""
    from dotenv import load_dotenv
    from openai import OpenAI
    from system.data_manager import config
    from system.search import configure_search

    load_dotenv(config.PROJECT_ROOT / ".env")
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    store_id = os.getenv("VECTOR_STORE_ID", "").strip()
    if not api_key or not store_id:
        raise RuntimeError("AI 모드에는 .env의 OPENAI_API_KEY와 VECTOR_STORE_ID가 필요합니다.")
    configure_search(OpenAI(api_key=api_key, timeout=60.0, max_retries=2), store_id)


@contextlib.contextmanager
def local_backend(data_dir: str, use_ai: bool = False):
    """이 작업 프로세스 안에서만 설정·연결을 교체하고 종료 시 복원한다.
    use_ai=True 이면 Vision 분석과 Vector Store 등록을 실제로 사용한다 (API 비용 발생)."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    from system.data_manager import analyzer, config, vector_store

    output = Path(data_dir).resolve()
    if not output.is_relative_to(config.PROJECT_ROOT) or output == config.PROJECT_ROOT:
        raise ValueError("저장 폴더는 프로젝트 내부의 별도 데이터 폴더여야 합니다.")
    settings = {
        "DATA_DIR": output, "IMAGE_DIR": output / "images",
        "METADATA_DIR": output / "metadata", "INDEX_PATH": output / "index.json",
        "USE_MOCK_CLASSIFIER": False,
    }
    if use_ai:
        settings.update({"USE_MOCK_VISION": False, "USE_MOCK_VECTOR_STORE": False, "USE_REVERSE_GEOCODE": True})
    previous = {key: getattr(config, key) for key in settings}
    analyze = analyzer.analyze_image
    vector_functions = {name: getattr(vector_store, name) for name in (
        "add_to_vector_store", "update_vector_store", "remove_from_vector_store",
    )}
    try:
        for key, value in settings.items():
            setattr(config, key, value)
        if use_ai:
            connect_search()
        else:
            analyzer.analyze_image = no_analysis
            for name in vector_functions:
                setattr(vector_store, name, no_vector_store)
        yield output
    finally:
        for key, value in previous.items():
            setattr(config, key, value)
        analyzer.analyze_image = analyze
        for name, function in vector_functions.items():
            setattr(vector_store, name, function)


@contextlib.contextmanager
def gallery_lock(output: Path, lock_name: str = ".gallery-ui.lock"):
    """여러 UI 세션·프로세스의 JSON 쓰기가 겹치지 않도록 직렬화한다."""
    output.mkdir(parents=True, exist_ok=True)
    with (output / lock_name).open("a+b") as handle:
        handle.seek(0, 2)
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError("다른 사진 저장 작업이 진행 중입니다. 완료 후 다시 시도해 주세요.") from error
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == "nt":
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


VECTOR_SYNC_LOCK = ".vector-sync.lock"   # 검색 데이터 동기화는 한 번에 하나씩, 순서대로


def acquire_lock(output: Path, lock_name: str, timeout: float):
    """잠금을 얻을 때까지 기다린다 (최대 timeout초). 반환한 객체로 __exit__ 해서 푼다."""
    deadline = time.monotonic() + timeout
    while True:
        lock = gallery_lock(output, lock_name)
        try:
            lock.__enter__()
            return lock
        except RuntimeError:
            if time.monotonic() > deadline:
                raise
            time.sleep(0.5)


def sync_vector(output: Path, photo_id: str):
    """카테고리를 바꾼 사진의 검색 문서를 뒤에서 교체한다 (화면은 기다리지 않음)."""
    from system.data_manager import storage, vector_store

    sync_lock = acquire_lock(output, VECTOR_SYNC_LOCK, 600)
    try:
        record = storage.load_record(photo_id)   # 잠금을 얻은 뒤의 최신 카테고리로 교체
        if record is None:
            return None
        new_id = vector_store.update_vector_store(record)
        write_lock = acquire_lock(output, ".gallery-ui.lock", 120)
        try:
            latest = storage.load_record(photo_id)
            if latest is None:   # 교체하는 사이 사진이 삭제됨 → 방금 올린 문서도 지움
                vector_store.remove_from_vector_store(new_id)
                return None
            latest["vector_file_id"] = new_id
            storage.save_record(latest)
            return new_id
        finally:
            write_lock.__exit__(None, None, None)
    finally:
        sync_lock.__exit__(None, None, None)


def run_request(request: dict, on_progress=None):
    from system import data_manager

    action = request.get("action")
    if action not in ("register_folder", "update_category", "delete_photo", "sync_vector"):
        raise ValueError("지원하지 않는 로컬 갤러리 요청입니다.")
    with local_backend(request["data_dir"], use_ai=request.get("use_ai") is True) as output:
        if request.get("defer_vector"):
            # 카테고리만 먼저 저장하고 검색 문서 교체는 sync_vector 가 뒤에서 함 (기존 file_id 유지)
            from system.data_manager import vector_store
            vector_store.update_vector_store = lambda record: record.get("vector_file_id")
        if action == "register_folder":
            limit = request.get("limit", MAX_FOLDER_IMAGES)
            if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= MAX_FOLDER_IMAGES:
                raise ValueError("한 번에 처리할 최대 장수는 1~20장이어야 합니다.")
            folder = Path(request["folder"]).resolve()
            if folder == output or folder.is_relative_to(output) or output.is_relative_to(folder):
                raise ValueError("앱 저장 폴더를 포함하지 않는 원본 사진 폴더를 선택해 주세요.")
            if not folder.is_dir():
                raise ValueError("사진 폴더를 찾을 수 없습니다.")
            # 준비 실패는 이미지나 메타데이터를 저장하기 전에 중단한다.
            _load_runtime()
            with gallery_lock(output):
                return data_manager.register_folder(folder, limit=limit, on_progress=on_progress)
        photo_id = request.get("photo_id", "")
        if not re.fullmatch(r"[0-9a-f]{12}", photo_id):
            raise ValueError("사진 ID 형식을 확인해 주세요.")
        if action == "sync_vector":
            return sync_vector(output, photo_id)
        if action == "delete_photo" and request.get("use_ai") is True:
            # 뒤에서 진행 중인 검색 문서 교체가 끝난 뒤에 지워야 문서가 남지 않음
            sync_lock = acquire_lock(output, VECTOR_SYNC_LOCK, 60)
            try:
                with gallery_lock(output):
                    return data_manager.delete_photo(photo_id)
            finally:
                sync_lock.__exit__(None, None, None)
        with gallery_lock(output):
            if action == "update_category":
                return data_manager.update_category(photo_id, request["category"])
            return data_manager.delete_photo(photo_id)


def main() -> None:
    try:
        request = json.loads(sys.stdin.read())
        with contextlib.redirect_stdout(sys.stderr):
            result = run_request(request, on_progress=lambda done, todo, name: emit({
                "event": "progress", "done": done, "todo": todo, "name": name,
            }))
        emit({"event": "result", "result": result})
    except Exception as error:
        emit({"event": "error", "error": str(error) or "로컬 갤러리 작업에 실패했습니다."})


if __name__ == "__main__":
    main()
