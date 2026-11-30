"""모델 테스트 전용 로컬 프로세스 연결. 서버의 백엔드 설정을 변경하지 않는다."""
from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

from system.data_manager import config

PREPARE_TIMEOUT_SECONDS = 60
BATCH_TIMEOUT_SECONDS = 300


class ModelPreparationError(RuntimeError):
    """로컬 모델 준비나 실행 환경에 수동 검토가 필요한 경우."""


def _run_worker(request: dict[str, Any], timeout: int) -> dict[str, Any]:
    environment = os.environ.copy()
    environment.update({
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1", "PYTHONIOENCODING": "utf-8",
    })
    for key in ("OPENAI_API_KEY", "VECTOR_STORE_ID"):
        environment.pop(key, None)
    try:
        completed = subprocess.run(
            [sys.executable, "-B", "-u", "-m", "system.web_ui.model_test_worker"],
            input=json.dumps(request, ensure_ascii=True), capture_output=True,
            text=True, encoding="utf-8", errors="replace", env=environment,
            cwd=str(config.PROJECT_ROOT), timeout=timeout,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except subprocess.TimeoutExpired as error:
        raise ModelPreparationError(
            f"수동 검토 필요: 로컬 모델 처리가 {timeout}초 안에 완료되지 않았습니다. "
            "joblib·SciPy·PyTorch 실행 환경과 SigLIP 가중치 준비 상태를 확인해 주세요. "
            "시간 초과로 테스트 프로세스를 종료했으며 Mock 결과로 대체하지 않았습니다."
        ) from error
    except OSError as error:
        raise ModelPreparationError("수동 검토 필요: 로컬 모델 테스트 프로세스를 실행할 수 없습니다.") from error
    if completed.returncode != 0:
        raise ModelPreparationError(
            "수동 검토 필요: 로컬 모델 프로세스가 정상 종료되지 않았습니다. "
            "현재 가상환경의 모델 관련 패키지와 메모리를 확인해 주세요."
        )
    try:
        response = json.loads(completed.stdout)
    except (json.JSONDecodeError, TypeError) as error:
        raise ModelPreparationError("수동 검토 필요: 로컬 모델의 응답 형식을 확인할 수 없습니다.") from error
    if not isinstance(response, dict) or not response.get("ok"):
        message = response.get("error") if isinstance(response, dict) else None
        raise ModelPreparationError(message or "수동 검토 필요: 로컬 모델을 준비하지 못했습니다.")
    return response


def prepare_model() -> dict[str, Any]:
    """로컬 joblib과 캐시된 SigLIP만 읽어 확인한다. 다운로드는 금지한다."""
    if not config.CLASSIFIER_MODEL_PATH.is_file():
        raise ModelPreparationError(f"수동 검토 필요: {config.CLASSIFIER_MODEL_PATH.name} 파일이 없습니다.")
    return _run_worker({"action": "prepare"}, PREPARE_TIMEOUT_SECONDS)


def classify_uploads(files: list[tuple[str, bytes]]) -> dict[str, Any]:
    if not files:
        raise ValueError("분류할 사진을 한 장 이상 업로드해 주세요.")
    # 파일명은 표시용이며, 파일 내용은 표준 입력을 통해서만 자식 프로세스에 전달한다.
    request = {"action": "classify", "files": [
        {"file_name": Path(name).name, "data": base64.b64encode(data).decode("ascii")}
        for name, data in files
    ]}
    return _run_worker(request, BATCH_TIMEOUT_SECONDS)
