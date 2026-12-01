"""로컬 작업 프로세스의 진행률·결과를 UI 스레드에 전달한다."""
from __future__ import annotations

from collections import deque
import json
import os
import queue
import subprocess
import sys
import threading
import time

from system.data_manager import PhotoError, config

MAX_FOLDER_IMAGES = 20


def _worker_environment(request: dict) -> dict:
    environment = os.environ.copy()
    environment.update({
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1", "PYTHONIOENCODING": "utf-8",
    })
    # AI 모드가 아니면 작업 프로세스에 API 키를 넘기지 않는다
    if request.get("use_ai") is not True:
        for key in ("OPENAI_API_KEY", "VECTOR_STORE_ID"):
            environment.pop(key, None)
    return environment


def start_background_operation(request: dict) -> None:
    """결과를 기다리지 않는 작업 (예: 검색 문서 교체). 화면은 바로 다음으로 넘어간다."""
    request = {**request, "data_dir": str(config.DATA_DIR.resolve())}
    process = subprocess.Popen(
        [sys.executable, "-B", "-u", "-m", "system.web_ui.local_gallery_worker"],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        text=True, encoding="utf-8", cwd=str(config.PROJECT_ROOT),
        env=_worker_environment(request), creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    process.stdin.write(json.dumps(request, ensure_ascii=True))
    process.stdin.close()


def run_local_operation(request: dict, on_progress=None, timeout: int = 300):
    request = {**request, "data_dir": str(config.DATA_DIR.resolve())}
    environment = _worker_environment(request)
    events: queue.Queue = queue.Queue()
    diagnostics: deque = deque(maxlen=40)
    process = None
    readers = []
    deadline = time.monotonic() + timeout
    try:
        process = subprocess.Popen(
            [sys.executable, "-B", "-u", "-m", "system.web_ui.local_gallery_worker"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace", cwd=str(config.PROJECT_ROOT),
            env=environment, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )

        def read_stdout():
            try:
                for line in process.stdout:
                    events.put(line)
            finally:
                events.put(None)

        def read_stderr():
            for line in process.stderr:
                diagnostics.append(line)

        for target in (read_stdout, read_stderr):
            reader = threading.Thread(target=target, daemon=True)
            reader.start()
            readers.append(reader)
        process.stdin.write(json.dumps(request, ensure_ascii=True))
        process.stdin.close()
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise PhotoError("수동 검토 필요: 로컬 작업 시간이 초과되었습니다. 이미 저장된 사진은 유지되며, 갤러리와 남은 장수를 확인한 뒤 다시 시도해 주세요.")
            try:
                line = events.get(timeout=min(remaining, 0.2))
            except queue.Empty:
                continue
            if line is None:
                raise PhotoError("로컬 작업 프로세스가 결과 없이 종료되었습니다. 이미 저장된 사진은 갤러리에서 확인해 주세요.")
            event = json.loads(line)
            if event["event"] == "progress":
                if on_progress:
                    on_progress(event["done"], event["todo"], event["name"])
            elif event["event"] == "error":
                raise PhotoError(event["error"])
            elif event["event"] == "result":
                process.wait(timeout=max(0.1, deadline - time.monotonic()))
                if process.returncode != 0:
                    raise PhotoError("로컬 작업이 정상 종료되지 않았습니다. 갤러리를 확인해 주세요.")
                return event["result"]
    except (OSError, json.JSONDecodeError, subprocess.TimeoutExpired) as error:
        raise PhotoError("로컬 갤러리 작업을 완료하지 못했습니다. 이미 저장된 사진은 유지되며 실행 환경과 갤러리를 확인해 주세요.") from error
    finally:
        if process is not None:
            if process.poll() is None:
                process.kill()
            process.wait()
            for reader in readers:
                reader.join(timeout=2)
            for stream in (process.stdin, process.stdout, process.stderr):
                if stream and not stream.closed:
                    stream.close()
