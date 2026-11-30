"""사진 폴더 등록 화면."""
from pathlib import Path

import streamlit as st

from system.web_ui import services

UI_DIR = Path(__file__).resolve().parent


def render_review(status: services.ServiceStatus) -> None:
    with st.expander("연동 상태 · 수동 검토 필요"):
        st.write("자동 분류: 실제 SigLIP 2 + joblib 모델")
        st.write("설명·키워드·OCR 생성: 사용 안 함")
        st.write("외부 API·Vector Store·챗봇: 사용 안 함")
        for item in status.review_items:
            st.caption("• " + item)


def render_folder_settings(status: services.ServiceStatus) -> None:
    with st.container(key="photo_folder_panel"):
        st.subheader("사진 폴더 경로 설정")
        st.caption("등록할 사진 폴더를 입력하세요. 하위 폴더를 포함해 한 번에 최대 20장을 실제 모델로 분류·저장합니다.")
        if "photo_folder_input" not in st.session_state:
            st.session_state.photo_folder_input = st.session_state.photo_path
        with st.form("folder_form"):
            raw = st.text_input("사진 폴더 경로", key="photo_folder_input", placeholder=r"C:\Users\사용자\Pictures", label_visibility="collapsed")
            submitted = st.form_submit_button("경로 확인")
        if submitted:
            try:
                folder = services.validate_folder(raw)
                st.session_state.folder_scan = services.scan_folder(folder)
                st.session_state.photo_path = str(folder)
                st.session_state.scanned_input = raw
                st.session_state.pop("registration_result", None)
            except Exception as error:
                st.session_state.pop("folder_scan", None)
                st.error(services.format_error(error))

        scan = st.session_state.get("folder_scan")
        if scan and raw == st.session_state.get("scanned_input"):
            a, b, c = st.columns(3)
            a.metric("폴더의 사진", f"{scan['total']:,}장")
            b.metric("새 사진", f"{scan['new']:,}장")
            c.metric("이미 등록된 경로", f"{scan['registered']:,}장")
            st.info("실제 joblib 모델로 분류합니다. 사진은 외부로 전송하지 않으며, 설명·키워드·OCR은 생성하지 않습니다.")
            limit = int(st.number_input("이번에 등록할 최대 장수 (최대 20장)", min_value=1, max_value=20, value=20, step=1, key="folder_register_limit"))
            st.caption(f"이번 처리 대상: 최대 {min(scan['new'], limit)}개. 미등록 경로를 파일명·경로순으로 선택합니다. 중복·손상 파일은 새 등록 장수에서 제외됩니다.")
            st.caption("모델을 먼저 준비한 뒤 등록합니다. 첫 로딩에는 시간이 걸릴 수 있으며 외부 API 비용은 발생하지 않습니다.")
            if status.registration_blockers:
                st.warning("수동 검토 필요: " + " ".join(status.registration_blockers))
            if st.button("새 사진 등록", type="primary", key="register_folder", disabled=not scan["new"] or bool(status.registration_blockers)):
                bar = st.progress(0.0, text="로컬 SigLIP·joblib 모델을 준비합니다. 사진은 아직 저장하지 않습니다.")
                try:
                    result = services.register_folder(
                        st.session_state.photo_path, limit=limit,
                        on_progress=lambda done, todo, name: bar.progress(done / max(todo, 1), text=f"{done}/{todo} · {name}"),
                    )
                    st.session_state.registration_result = result
                    st.session_state.folder_scan = services.scan_folder(st.session_state.photo_path)
                    st.session_state.gallery_page = 1
                    st.rerun()
                except Exception as error:
                    try:
                        st.session_state.folder_scan = services.scan_folder(st.session_state.photo_path)
                    except Exception:
                        pass
                    st.error(services.format_error(error))
                finally:
                    bar.empty()
            if scan["total"] == 0:
                st.info("지원하는 사진이 없습니다. JPG, PNG, WEBP, BMP, HEIC/HEIF 등을 확인해 주세요.")
            elif scan["new"] == 0:
                st.success("이 폴더 경로의 사진은 모두 등록되어 있습니다.")
        elif scan:
            st.caption("입력한 경로를 다시 확인한 뒤 등록해 주세요.")

        result = st.session_state.get("registration_result")
        if result:
            st.success(f"등록 {result['registered']}장 · 중복 {result['duplicates']}장 · 실패 {len(result['failed'])}장 · 남음 {result['remaining']}장")
            for failed in result["failed"]:
                st.warning(f"{failed['file']}: {services.format_error(RuntimeError(failed['error']))}")
        st.caption("현재 등록 대상: " + (st.session_state.photo_path or "선택한 폴더 없음"))
        st.caption("이미 등록한 사진은 건너뜁니다. 기존 Mock 사진은 자동 재분류하지 않습니다.")


def render_dashboard() -> None:
    status = services.initialize_services()
    with st.container(key="dashboard_body"):
        st.html('<div class="dashboard-welcome"><h1>당신의 일상을 더 스마트하게.</h1><p>Gallery AI와 함께 소중한 순간을 다시 발견하세요.</p></div>')
        with st.container(key="dashboard_hero"):
            left, right = st.columns([1.8, 1], vertical_alignment="center")
            with left:
                st.html('<div class="hero-eyebrow">INTELLIGENT PHOTO SEARCH</div><div class="hero-heading">기억은 그대로,<br>검색은 더 간편하게.</div><p class="hero-description">분류된 카테고리와 촬영 기간으로 원하는 사진을 찾아보세요.</p>')
                if st.button("사진 갤러리 보기 →", key="start_search"):
                    st.switch_page(str(UI_DIR / "app.py"))
            with right:
                st.html('<div class="hero-art" aria-hidden="true"><div class="art-circle"></div><div class="art-photo art-photo-one"><i></i><b></b></div><div class="art-photo art-photo-two"><i></i><b></b></div><div class="art-search"></div></div>')
        render_folder_settings(status)
        with st.container(border=True):
            st.write("**joblib 모델 테스트**")
            st.caption("갤러리 등록 없이 여러 사진의 실제 분류 결과와 신뢰도를 확인합니다. 외부 API는 사용하지 않습니다.")
            if st.button("사진 업로드 · 모델 테스트", key="open_model_test"):
                st.switch_page(str(UI_DIR / "model_test.py"))
        render_review(status)


if __name__ == "__main__":
    render_dashboard()
