
"""사진 폴더 설정 및 메인 대시보드 화면."""

from pathlib import Path
import tkinter as tk
from tkinter import filedialog

import streamlit as st

from system.web_ui import services

UI_DIR = Path(__file__).resolve().parent


# ==================================================
# 윈도우 폴더 선택 창
# ==================================================
def select_folder() -> str:
    root = tk.Tk()

    try:
        root.withdraw()
        root.attributes("-topmost", True)

        current_path = st.session_state.get("photo_path", "")
        initial_dir = Path.home() / "Pictures"

        if current_path and Path(current_path).is_dir():
            initial_dir = Path(current_path)

        if not initial_dir.is_dir():
            initial_dir = Path.home()

        folder = filedialog.askdirectory(
            parent=root,
            title="사진이 저장된 폴더를 선택하세요",
            initialdir=str(initial_dir),
            mustexist=True,
        )

        return folder or ""

    finally:
        root.destroy()


# ==================================================
# 사진 폴더 경로 설정
# ==================================================
def set_photo_folder(raw: str) -> None:
    folder = services.validate_folder(raw)
    scan = services.scan_folder(folder)

    # 공통 사진 폴더 경로 저장
    st.session_state.photo_path = str(folder)
    st.session_state.photo_folder_input = str(folder)
    st.session_state.scanned_input = str(folder)
    st.session_state.folder_scan = scan

    # 갤러리 상태 초기화
    st.session_state.gallery_page = 1
    st.session_state.search_page = 1
    st.session_state.selected_photo_id = None
    st.session_state.has_searched = False

    # 검색 상태 초기화
    st.session_state.search_photo_ids = []
    st.session_state.search_answer = ""
    st.session_state.search_history = []
    st.session_state.browse_category = "전체"

    # 이전 필터 및 등록 결과 초기화
    for key in (
        "browse_date_from",
        "browse_date_to",
        "browse_category_filter",
        "ai_search_category",
        "ai_search_query",
        "registration_result",
        "folder_error",
    ):
        st.session_state.pop(key, None)

    st.session_state.folder_message = (
        "사진 폴더 경로가 설정되었습니다."
    )


# ==================================================
# 직접 입력한 경로 확인
# ==================================================
def confirm_folder() -> None:
    try:
        raw = st.session_state.get(
            "photo_folder_input", ""
        )

        set_photo_folder(raw)

    except Exception as error:
        st.session_state.folder_error = (
            services.format_error(error)
        )

        st.session_state.pop("folder_message", None)


# ==================================================
# 폴더 선택 버튼
# ==================================================
def browse_folder() -> None:
    try:
        folder = select_folder()

        # 선택 취소 시 기존 상태 유지
        if not folder:
            return

        set_photo_folder(folder)

    except Exception as error:
        st.session_state.folder_error = (
            services.format_error(error)
        )

        st.session_state.pop("folder_message", None)


# ==================================================
# 갤러리 검색 화면 이동
# ==================================================
def open_gallery() -> None:

    # 폴더 지정 여부와 관계없이 검색 화면으로 이동
    st.session_state.gallery_page = 1
    st.session_state.search_page = 1
    st.session_state.selected_photo_id = None
    st.session_state.has_searched = False

    st.switch_page(str(UI_DIR / "app.py"))


# ==================================================
# 시스템 연동 상태
# ==================================================
def render_review(status: services.ServiceStatus) -> None:

    with st.expander("연동 상태 · 수동 검토 필요"):

        st.write(
            "자동 분류: 실제 SigLIP 2 + joblib 모델"
        )

        st.write(
            "설명·키워드·OCR 생성: 아직 연동 전"
        )

        st.write(
            "사진 등록 시 외부 API·Vector Store: 사용 안 함"
        )

        for item in status.review_items:
            st.caption("• " + item)


# ==================================================
# 사진 폴더 설정 화면
# ==================================================
def render_folder_settings(
    status: services.ServiceStatus,
) -> None:

    with st.container(key="photo_folder_panel"):

        st.subheader("사진 폴더 경로 설정")

        st.caption(
            "갤러리에서 불러올 사진 폴더를 선택하세요. "
            "경로를 직접 입력할 수도 있습니다."
        )

        # 기존에 선택한 폴더 경로 유지
        if "photo_folder_input" not in st.session_state:

            st.session_state.photo_folder_input = (
                st.session_state.get("photo_path", "")
            )

        # ------------------------------------------
        # 경로 입력 및 폴더 선택
        # ------------------------------------------
        left, right = st.columns(
            [5, 1.4],
            vertical_alignment="bottom",
        )

        with left:

            st.text_input(
                "사진 폴더 경로",
                key="photo_folder_input",
                placeholder=r"C:\Users\사용자\Pictures",
                label_visibility="collapsed",
            )

        with right:

            st.button(
                "📂 폴더 선택",
                key="browse_photo_folder",
                on_click=browse_folder,
                use_container_width=True,
            )

        st.button(
            "경로 확인",
            key="confirm_photo_folder",
            on_click=confirm_folder,
        )

        # ------------------------------------------
        # 경로 설정 결과
        # ------------------------------------------
        error_message = st.session_state.pop(
            "folder_error", None
        )

        if error_message:
            st.error(error_message)

        success_message = st.session_state.pop(
            "folder_message", None
        )

        if success_message:
            st.success(success_message)

        # ------------------------------------------
        # 사진 폴더 현황
        # ------------------------------------------
        scan = st.session_state.get("folder_scan")

        raw = st.session_state.get(
            "photo_folder_input", ""
        )

        confirmed = (
            raw == st.session_state.get("scanned_input")
        )

        if scan and confirmed:

            a, b, c = st.columns(3)

            a.metric(
                "폴더의 사진",
                f"{scan['total']:,}장",
            )

            b.metric(
                "새 사진",
                f"{scan['new']:,}장",
            )

            c.metric(
                "이미 등록된 경로",
                f"{scan['registered']:,}장",
            )

            st.info(
                "폴더 선택과 사진 등록은 별개의 기능입니다. "
                "새 사진 등록 시 실제 joblib 모델로 분류합니다. "
                "사진은 외부로 전송하지 않습니다."
            )

            # --------------------------------------
            # 등록할 사진 장수 설정
            # --------------------------------------
            limit = int(
                st.number_input(
                    "이번에 등록할 최대 장수 (최대 20장)",
                    min_value=1,
                    max_value=20,
                    value=20,
                    step=1,
                    key="folder_register_limit",
                )
            )

            st.caption(
                f"이번 처리 대상: 최대 "
                f"{min(scan['new'], limit)}개"
            )

            st.caption(
                "모델을 먼저 준비한 뒤 등록합니다. "
                "첫 로딩에는 시간이 걸릴 수 있습니다."
            )

            if status.registration_blockers:

                st.warning(
                    " ".join(status.registration_blockers)
                )

            # --------------------------------------
            # 실제 모델을 이용한 사진 등록
            # --------------------------------------
            if st.button(
                "새 사진 등록",
                type="primary",
                key="register_folder",
                disabled=(
                    not scan["new"]
                    or bool(status.registration_blockers)
                ),
            ):

                bar = st.progress(
                    0.0,
                    text="로컬 SigLIP·joblib 모델을 준비합니다.",
                )

                try:

                    result = services.register_folder(
                        st.session_state.photo_path,
                        limit=limit,
                        on_progress=lambda done, todo, name:
                            bar.progress(
                                done / max(todo, 1),
                                text=f"{done}/{todo} · {name}",
                            ),
                    )

                    st.session_state.registration_result = (
                        result
                    )

                    st.session_state.folder_scan = (
                        services.scan_folder(
                            st.session_state.photo_path
                        )
                    )

                    st.session_state.gallery_page = 1

                    st.rerun()

                except Exception as error:

                    try:
                        st.session_state.folder_scan = (
                            services.scan_folder(
                                st.session_state.photo_path
                            )
                        )

                    except Exception:
                        pass

                    st.error(
                        services.format_error(error)
                    )

                finally:
                    bar.empty()

            # --------------------------------------
            # 사진 폴더 상태 안내
            # --------------------------------------
            if scan["total"] == 0:

                st.info(
                    "지원하는 사진이 없습니다. "
                    "JPG, PNG, WEBP, BMP, HEIC/HEIF 등을 "
                    "확인해 주세요."
                )

            elif scan["new"] == 0:

                st.success(
                    "이 폴더 경로의 사진은 모두 등록되어 있습니다."
                )

        elif scan:

            st.caption(
                "변경한 경로를 적용하려면 "
                "경로 확인 버튼을 눌러 주세요."
            )

        # ------------------------------------------
        # 사진 등록 결과
        # ------------------------------------------
        result = st.session_state.get(
            "registration_result"
        )

        if result and confirmed:

            st.success(
                f"등록 {result['registered']}장 · "
                f"중복 {result['duplicates']}장 · "
                f"실패 {len(result['failed'])}장 · "
                f"남음 {result['remaining']}장"
            )

            for failed in result["failed"]:

                st.warning(
                    f"{failed['file']}: "
                    f"{services.format_error(RuntimeError(failed['error']))}"
                )

        # ------------------------------------------
        # 현재 선택된 사진 폴더
        # ------------------------------------------
        st.caption(
            "현재 선택한 사진 폴더: "
            + (
                st.session_state.get("photo_path", "")
                or "선택한 폴더 없음"
            )
        )

        st.caption(
            "이미 등록한 사진은 건너뜁니다. "
            "기존 Mock 사진은 자동 재분류하지 않습니다."
        )


# ==================================================
# 메인 대시보드
# ==================================================
def render_dashboard() -> None:

    status = services.initialize_services()

    with st.container(key="dashboard_body"):

        # ------------------------------------------
        # 상단 소개
        # ------------------------------------------
        st.html(
            '<div class="dashboard-welcome">'
            '<h1>당신의 일상을 더 스마트하게.</h1>'
            '<p>Gallery AI와 함께 소중한 순간을 다시 발견하세요.</p>'
            '</div>'
        )

        # ------------------------------------------
        # 메인 배너
        # ------------------------------------------
        with st.container(key="dashboard_hero"):

            left, right = st.columns(
                [1.8, 1],
                vertical_alignment="center",
            )

            with left:

                st.html(
                    '<div class="hero-eyebrow">'
                    'INTELLIGENT PHOTO SEARCH'
                    '</div>'
                    '<div class="hero-heading">'
                    '기억은 그대로,<br>검색은 더 간편하게.'
                    '</div>'
                    '<p class="hero-description">'
                    '분류된 카테고리와 촬영 기간으로 '
                    '원하는 사진을 찾아보세요.'
                    '</p>'
                )

                # 기존 검색 화면으로 바로 이동
                if st.button(
                    "사진 갤러리 보기 →",
                    key="start_search",
                ):
                    open_gallery()

            with right:

                st.html(
                    '<div class="hero-art" aria-hidden="true">'
                    '<div class="art-circle"></div>'
                    '<div class="art-photo art-photo-one">'
                    '<i></i><b></b></div>'
                    '<div class="art-photo art-photo-two">'
                    '<i></i><b></b></div>'
                    '<div class="art-search"></div>'
                    '</div>'
                )

        # ------------------------------------------
        # 사진 폴더 설정
        # ------------------------------------------
        render_folder_settings(status)

        # ------------------------------------------
        # 독립 joblib 모델 테스트
        # ------------------------------------------
        with st.container(border=True):

            st.write("**joblib 모델 테스트**")

            st.caption(
                "갤러리 등록 없이 여러 사진의 실제 분류 결과와 "
                "신뢰도를 확인합니다. 외부 API는 사용하지 않습니다."
            )

            if st.button(
                "사진 업로드 · 모델 테스트",
                key="open_model_test",
            ):

                st.switch_page(
                    str(UI_DIR / "model_test.py")
                )

        # ------------------------------------------
        # 시스템 연동 상태
        # ------------------------------------------
        render_review(status)


if __name__ == "__main__":
    render_dashboard()
