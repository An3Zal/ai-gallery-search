

"""사진 폴더 설정 및 메인 대시보드 화면."""

from pathlib import Path
import os
import tkinter as tk
from tkinter import filedialog

import streamlit as st

from system.data_manager import config
from system.web_ui import services

UI_DIR = Path(__file__).resolve().parent


# ==================================================
# 윈도우 폴더 선택 창
# ==================================================
def get_default_photo_path() -> str:
    """현재 Windows 사용자의 사진 폴더를 탐색한다."""
    home = Path.home()
    # Windows에서 실제로 지정된 사진 폴더(OneDrive 리디렉션 포함)를 우선 사용.
    if os.name == "nt":
        try:
            import winreg
            with winreg.OpenKey(
                winreg.HKEY_CURRENT_USER,
                r"Software\Microsoft\Windows\CurrentVersion\Explorer\User Shell Folders",
            ) as key:
                value, _ = winreg.QueryValueEx(key, "My Pictures")
            folder = Path(os.path.expandvars(value))
            if folder.is_dir():
                return str(folder)
        except (OSError, ValueError):
            pass

    onedrive = Path(os.getenv("OneDrive") or home / "OneDrive")
    for folder in (
        onedrive / "사진", onedrive / "Pictures",
        home / "Pictures", home / "사진",
    ):
        if folder.is_dir():
            return str(folder)
    return ""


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

    # 이미 모두 분석된 폴더면 화면을 그릴 때 바로 갤러리로 이동 (콜백 안에서는 페이지를 바꿀 수 없음)
    st.session_state.pop("go_gallery", None)
    if scan["total"] and not scan["new"]:
        st.session_state.go_gallery = True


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

def start_gallery() -> None:
    """기본 사진 폴더를 자동 설정하고 갤러리로 이동한다."""
    try:
        current_path = st.session_state.get("photo_path", "")

        if not current_path or not Path(current_path).is_dir():
            current_path = get_default_photo_path()

        if not current_path:
            st.session_state.folder_error = (
               "기본 사진 폴더를 찾을 수 없습니다. 폴더를 직접 선택해 주세요."
            )
            return

        set_photo_folder(current_path)

        # 사진 분석 여부와 관계없이 갤러리로 바로 이동
        st.session_state.go_gallery = True

    except Exception as error:
        st.session_state.folder_error = services.format_error(error)
        st.session_state.pop("folder_message", None)

# 사진 1장 처리 예상 시간(초): AI 모드는 Vision + Vector Store 색인 실측 약 15초, 로컬 모드는 분류만 약 2초
SECONDS_PER_PHOTO_AI = 15
SECONDS_PER_PHOTO_LOCAL = 2
BATCH_SIZE = 20   # 작업 프로세스 한 번에 처리할 장수 (시간 초과 방지)


def register_all(path: str, total: int, bar) -> dict:
    """새 사진을 BATCH_SIZE장씩 나눠 끝까지 등록하고 결과를 합친다."""
    summary = {"registered": 0, "duplicates": 0, "failed": [], "remaining": total}
    for _ in range(total // BATCH_SIZE + 2):
        before = summary["registered"] + summary["duplicates"]

        def on_progress(done, todo, name, before=before):
            current = min(before + done, total)
            bar.progress(current / max(total, 1), text=f"{current}/{total}장 분석 중 · {name}")

        result = services.register_folder(path, limit=BATCH_SIZE, on_progress=on_progress)
        summary["registered"] += result["registered"]
        summary["duplicates"] += result["duplicates"]
        summary["failed"] = result["failed"]
        summary["remaining"] = result["remaining"]
        # 남은 사진이 없거나, 이번 묶음에서 새로 처리된 사진이 없으면 (실패만 남음) 멈춘다
        if not result["remaining"] or not (result["registered"] or result["duplicates"]):
            break
    return summary


# ==================================================
# 사진 폴더 설정 화면
# ==================================================
def render_folder_settings(
    status: services.ServiceStatus,
) -> None:

    with st.container(key="photo_folder_panel"):

        st.html('<p class="folder-title">사진 폴더 경로</p>')

        # 기존에 선택한 폴더 경로 유지
        if "photo_folder_input" not in st.session_state:

            st.session_state.photo_folder_input = (
                st.session_state.get("photo_path", "")
            )

        # ------------------------------------------
        # 경로 입력(Enter로 확인) · 폴더 선택을 한 줄로
        # ------------------------------------------
        path_col, browse_col = st.columns(
            [5, 1.7],
            vertical_alignment="bottom",
        )

        with path_col:

            st.text_input(
                "사진 폴더 경로",
                key="photo_folder_input",
                placeholder=r"경로 입력 후 Enter (예: C:\Users\사용자\Pictures)",
                label_visibility="collapsed",
                on_change=confirm_folder,
            )

        with browse_col:

            st.button(
                "📂 폴더 선택",
                key="browse_photo_folder",
                on_click=browse_folder,
                type="primary",
                use_container_width=True,
            )

        # ------------------------------------------
        # 경로 설정 결과
        # ------------------------------------------
        error_message = st.session_state.pop(
            "folder_error", None
        )

        if error_message:
            st.error(error_message)

        # 경로 설정 성공 알림은 사진 수가 바로 보이므로 표시하지 않는다
        st.session_state.pop("folder_message", None)

        # ------------------------------------------
        # 사진 폴더 현황 (한 줄 요약)
        # ------------------------------------------
        scan = st.session_state.get("folder_scan")

        raw = st.session_state.get(
            "photo_folder_input", ""
        )

        confirmed = (
            raw == st.session_state.get("scanned_input")
        )

        if scan and confirmed:

            if scan["new"]:
                per_photo = SECONDS_PER_PHOTO_AI if status.search_ready else SECONDS_PER_PHOTO_LOCAL
                minutes = max(1, round(scan["new"] * per_photo / 60))
                summary = f"새 사진 {scan['new']:,}장 · 약 {minutes}분"
                if status.search_ready:
                    summary += f" · 약 {scan['new'] * config.EST_KRW_PER_PHOTO:,.0f}원"
                if scan["registered"]:
                    summary += f" (이미 등록된 {scan['registered']:,}장은 건너뜀)"
                st.html(f'<p class="folder-summary">{summary}</p>')

                st.caption(
                    "사진이 OpenAI로 전송돼요. 개인정보가 담긴 사진은 빼 주세요."
                    if status.search_ready else
                    "사진은 외부로 전송하지 않아요."
                )

            if status.registration_blockers:

                st.warning(
                    " ".join(status.registration_blockers)
                )

            # --------------------------------------
            # 사진 분석: 20장씩 나눠 끝까지 자동 처리
            # --------------------------------------
            if scan["new"] and st.button(
                "사진 분석 시작",
                type="primary",
                key="register_folder",
                disabled=bool(status.registration_blockers),
            ):

                bar = st.progress(
                    0.0,
                    text="분류 모델을 준비하고 있어요. 처음에는 시간이 조금 걸려요.",
                )

                try:

                    result = register_all(
                        st.session_state.photo_path,
                        scan["new"],
                        bar,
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

                    # 실패한 사진이 없으면 바로 갤러리로 이동 (실패가 있으면 이유를 보도록 이 화면에 머묾)
                    if not result["failed"] and not result["remaining"]:
                        st.session_state.flash_message = f"{result['registered']}장 분석 완료"
                        st.session_state.pop("registration_result", None)
                        open_gallery()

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

                st.caption(
                    "지원하는 사진이 없어요. "
                    "JPG, PNG, WEBP, BMP, HEIC/HEIF 파일을 확인해 주세요."
                )

            elif scan["new"] == 0:

                st.caption(
                    f"이 폴더의 사진 {scan['total']:,}장은 모두 분석되어 있어요."
                )

        elif scan:

            st.caption(
                "바꾼 경로를 적용하려면 Enter를 눌러 주세요."
            )

        # ------------------------------------------
        # 사진 분석 결과
        # ------------------------------------------
        result = st.session_state.get(
            "registration_result"
        )

        if result and confirmed:

            done_text = f"{result['registered']}장 분석 완료"
            if result["duplicates"]:
                done_text += f" · 같은 사진 {result['duplicates']}장 건너뜀"
            if result["failed"]:
                done_text += f" · 실패 {len(result['failed'])}장"
            st.success(done_text)

            for failed in result["failed"]:

                st.caption(
                    f"{failed['file']}: "
                    f"{services.format_error(RuntimeError(failed['error']))}"
                )


# ==================================================
# 메인 대시보드
# ==================================================
def render_dashboard() -> None:

    status = services.initialize_services()

    # 확인한 폴더의 사진이 이미 모두 분석되어 있으면 바로 갤러리로
    if st.session_state.pop("go_gallery", False):
        open_gallery()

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

                # 기본 사진 폴더 자동 설정 및 갤러리 진입
                st.button(
                    "사진 갤러리 보기 →",
                    key="start_search",
                    on_click=start_gallery,
                )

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

        # joblib 모델 테스트와 연동 상태 패널은 개발용이라 대시보드에서 뺌
        # (모델 테스트는 주소 /model-test 로 열 수 있음)


if __name__ == "__main__":
    render_dashboard()
