"""업로드 분류 전용 프로세스. Vision·검색·저장 함수를 호출하지 않는다."""
from __future__ import annotations

import base64
import contextlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any


def _load_runtime():
    # 새 프로세스에서 라이브러리를 import하기 전에 오프라인 모드를 고정한다.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    from system.data_manager import classifier, config

    config.USE_MOCK_CLASSIFIER = False
    try:
        bundle = classifier._load_bundle()
    except Exception as error:
        raise RuntimeError(
            "수동 검토 필요: joblib 파일을 읽거나 백엔드와의 호환성을 확인하지 못했습니다. "
            "모델의 형식·카테고리 순서와 scikit-learn/SciPy 설치를 확인해 주세요."
        ) from error
    if bundle.get("use_ocr"):
        raise RuntimeError(
            "수동 검토 필요: 이 모델은 OCR 입력을 사용합니다. "
            "외부 API 없는 OCR 준비 방식이 확정되지 않아 분류를 실행하지 않습니다."
        )
    try:
        threshold = float(bundle.get("threshold", config.CONFIDENCE_THRESHOLD))
        if not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("invalid threshold")
        # 백엔드의 캐시를 그대로 사용한다. 위 오프라인 설정으로 HTTP 확인도 하지 않는다.
        classifier._load_siglip(bundle["model_name"])
    except (OSError, FileNotFoundError) as error:
        raise RuntimeError(
            f"수동 검토 필요: SigLIP 가중치 또는 이미지 처리 설정을 로컬에서 불러오지 못했습니다 "
            f"({bundle['model_name']}). 해당 모델의 가중치와 processor 설정을 로컬 캐시에 "
            "준비한 뒤 다시 확인해 주세요. 자동 다운로드는 하지 않았습니다."
        ) from error
    except Exception as error:
        raise RuntimeError(
            "수동 검토 필요: SigLIP 실행 환경을 준비하지 못했습니다. "
            "PyTorch·transformers 버전과 모델 설정을 확인해 주세요."
        ) from error
    metadata = {
        "model_file": config.CLASSIFIER_MODEL_PATH.name,
        "model_name": bundle["model_name"], "threshold": threshold,
        "categories": list(bundle["categories"]), "use_ocr": bool(bundle["use_ocr"]),
    }
    return classifier, metadata


def run_request(request: dict[str, Any]) -> dict[str, Any]:
    action = request.get("action")
    if action not in ("prepare", "classify"):
        raise ValueError("지원하지 않는 테스트 요청입니다.")
    classifier, metadata = _load_runtime()
    if action == "prepare":
        return {"ok": True, "model": metadata}

    from system.data_manager import config, preprocess

    results = []
    for index, item in enumerate(request.get("files", [])):
        start = time.perf_counter()
        result: dict[str, Any] = {"file_index": index, "file_name": item["file_name"]}
        try:
            if Path(item["file_name"]).suffix.lower() not in config.SUPPORTED_EXTENSIONS:
                raise ValueError("지원하지 않는 이미지 형식입니다.")
            data = base64.b64decode(item["data"], validate=True)
            if not data:
                raise ValueError("빈 이미지 파일입니다.")
            image = preprocess.normalize(preprocess.load_image(data))
            # 등록 경로와 동일한 1024px JPEG 입력으로 기존 분류 함수를 호출한다.
            jpeg = preprocess.to_jpeg_bytes(image)
            image = preprocess.load_image(jpeg)
            prediction = classifier.classify(image, {"ocr_text": ""})
            result.update({
                "category": prediction["category"],
                "confidence": float(prediction["confidence"]), "error": None,
            })
        except Exception as error:
            result.update({"category": None, "confidence": None, "error": str(error) or "분류하지 못했습니다."})
        result["elapsed_seconds"] = round(time.perf_counter() - start, 3)
        results.append(result)
    return {"ok": True, "model": metadata, "results": results}


def main() -> None:
    try:
        request = json.loads(sys.stdin.read())
        # 라이브러리의 일반 출력이 JSON 응답에 섞이지 않도록 분리한다.
        with contextlib.redirect_stdout(sys.stderr):
            response = run_request(request)
    except Exception as error:
        response = {"ok": False, "error": str(error) or "수동 검토 필요: 모델 테스트를 실행하지 못했습니다."}
    print(json.dumps(response, ensure_ascii=True))


if __name__ == "__main__":
    main()
