"""여러 업로드 이미지의 실제 모델 분류를 확인하는 독립 화면."""
from __future__ import annotations

import io
from pathlib import Path

import streamlit as st
from PIL import Image, ImageOps

from system.data_manager import config
from system.web_ui import model_test_service, services

UI_DIR = Path(__file__).resolve().parent


def build_previews(files: list[tuple[str, bytes]]) -> dict[int, bytes]:
    previews = {}
    for index, (_, data) in enumerate(files):
        try:
            with Image.open(io.BytesIO(data)) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
                image.thumbnail((360, 360))
                buffer = io.BytesIO()
                image.save(buffer, format="JPEG", quality=80)
                previews[index] = buffer.getvalue()
        except Exception:
            continue
    return previews


def render_results(batch: dict) -> None:
    results = batch["response"]["results"]
    metadata = batch["response"]["model"]
    succeeded = sum(item["error"] is None for item in results)
    a, b, c = st.columns(3)
    a.metric("테스트 사진", f"{len(results)}장")
    b.metric("분류 성공", f"{succeeded}장")
    c.metric("처리 실패", f"{len(results) - succeeded}장")
    st.subheader("분류 결과")
    st.caption(f"{metadata['model_file']} · 미분류 기준 {metadata['threshold']:.0%} 미만. 신뢰도는 예측 점수이며 검증된 정확도가 아닙니다.")
    st.caption("가장 최근 실행한 묶음의 결과입니다. 업로드 목록을 바꿨다면 분류 시작을 눌러 새로 확인하세요.")
    st.dataframe([
        {"파일명": item["file_name"], "분류 결과": item["category"] or "실패",
         "신뢰도(%)": round(item["confidence"] * 100, 1) if item["confidence"] is not None else None,
         "처리 시간(초)": item["elapsed_seconds"], "오류": item["error"] or ""}
        for item in results
    ], hide_index=True, width="stretch", column_config={
        "신뢰도(%)": st.column_config.NumberColumn(format="%.1f%%"),
    })
    with st.expander("사진별 결과 보기", expanded=True):
        for offset in range(0, len(results), 3):
            columns = st.columns(3)
            for column, item in zip(columns, results[offset:offset + 3]):
                with column, st.container(border=True):
                    preview = batch["previews"].get(item["file_index"])
                    if preview:
                        st.image(preview, width="stretch")
                    st.write(item["file_name"])
                    if item["error"]:
                        st.error(services.format_error(RuntimeError(item["error"])))
                    else:
                        st.write(f"**{item['category']}** · {item['confidence']:.1%}")
                        if item["category"] == config.UNCLASSIFIED:
                            st.caption("모델의 신뢰도 기준에 따라 미분류로 처리했습니다.")


def render_model_test() -> None:
    title, back = st.columns([8, 2], vertical_alignment="center")
    with title:
        st.html('<div class="brand-name">Gallery AI · 모델 테스트</div>')
    with back:
        if st.button("대시보드로", width="stretch", key="model_test_back"):
            st.switch_page(str(UI_DIR / "dashboard.py"))
    st.divider()
    st.html('<h1 class="search-heading">사진 분류를 직접 확인하세요.</h1><p class="search-description">여러 장의 사진을 업로드하면 실제 joblib 모델의 분류 결과와 신뢰도를 비교할 수 있습니다.</p>')
    st.info("이 화면은 외부 API를 사용하지 않습니다. 사진과 결과는 현재 세션 메모리에만 보관하며 갤러리에 등록하지 않습니다.")
    st.caption("원본 백엔드의 Mock 설정은 유지됩니다. 실제 분류는 별도 로컬 프로세스에서만 실행합니다.")

    with st.expander("로컬 모델 준비 상태", expanded=True):
        st.write("분류 모델: " + config.CLASSIFIER_MODEL_PATH.name)
        st.caption("SigLIP 가중치와 processor 설정을 로컬에 미리 준비해야 합니다. 없으면 수동 검토 필요로 안내하며 자동 다운로드하지 않습니다.")
        if st.button("모델 준비 상태 확인", key="check_local_model"):
            try:
                with st.spinner("로컬 모델 파일과 SigLIP 가중치를 확인합니다..."):
                    st.session_state.model_test_prepared = model_test_service.prepare_model()["model"]
                st.session_state.pop("model_test_prepare_error", None)
            except Exception as error:
                st.session_state.pop("model_test_prepared", None)
                st.session_state.model_test_prepare_error = services.format_error(error)
        if st.session_state.get("model_test_prepare_error"):
            st.warning(st.session_state.model_test_prepare_error)
        if st.session_state.get("model_test_prepared"):
            metadata = st.session_state.model_test_prepared
            st.success("실제 모델을 로컬에서 불러올 수 있습니다.")
            st.caption(f"{metadata['model_name']} · OCR 사용 안 함 · 분류 기준 {metadata['threshold']:.0%}")

    files = st.file_uploader(
        "테스트할 사진 여러 장 선택", type=sorted(extension.lstrip(".") for extension in config.SUPPORTED_EXTENSIONS),
        accept_multiple_files=True, key="model_test_uploads",
    )
    st.caption(f"선택한 사진: {len(files)}장. 손상된 사진이 있어도 나머지 사진의 분류 결과를 확인할 수 있습니다.")
    start, clear = st.columns([3, 1])
    with start:
        submitted = st.button("실제 모델로 분류 시작", type="primary", key="run_model_test", disabled=not files, width="stretch")
    with clear:
        if st.button("결과 지우기", key="clear_model_test", width="stretch"):
            st.session_state.pop("model_test_batch", None)
            st.session_state.pop("model_test_run_error", None)
    if submitted:
        st.session_state.pop("model_test_run_error", None)
        try:
            inputs = [(file.name, file.getvalue()) for file in files]
            with st.spinner(f"실제 모델로 {len(inputs)}장의 사진을 분류합니다. 최초 모델 로딩에는 시간이 걸릴 수 있습니다..."):
                response = model_test_service.classify_uploads(inputs)
            st.session_state.model_test_batch = {"response": response, "previews": build_previews(inputs)}
            st.session_state.model_test_prepared = response["model"]
            st.session_state.pop("model_test_prepare_error", None)
        except Exception as error:
            st.session_state.model_test_run_error = services.format_error(error)
    if st.session_state.get("model_test_run_error"):
        st.error(st.session_state.model_test_run_error)
    if st.session_state.get("model_test_batch"):
        render_results(st.session_state.model_test_batch)


if __name__ == "__main__":
    render_model_test()
