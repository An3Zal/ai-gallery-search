"""실행: python -m streamlit run system/web_ui/main.py"""
from pathlib import Path
import sys

import streamlit as st

# Streamlit 실행 디렉터리와 무관하게 기존 system 패키지를 찾는다.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from system.web_ui.services import initialize_services, format_error

UI_DIR = Path(__file__).resolve().parent

st.set_page_config(page_title="Gallery AI", page_icon="🖼️", layout="wide", initial_sidebar_state="collapsed")
st.html("<style>" + (UI_DIR / "styles.css").read_text(encoding="utf-8") + "</style>")

for key, value in {
    "photo_path": "", "search_history": [], "search_photo_ids": [],
    "search_answer": "", "has_searched": False, "gallery_page": 1, "search_page": 1,
    "selected_photo_id": None, "flash_message": None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = value

try:
    initialize_services()
    navigation = st.navigation([
        st.Page(str(UI_DIR / "dashboard.py"), title="대시보드", default=True),
        st.Page(str(UI_DIR / "app.py"), title="사진 갤러리", url_path="search"),
        st.Page(str(UI_DIR / "model_test.py"), title="joblib 모델 테스트", url_path="model-test"),
    ], position="hidden")
    navigation.run()
except Exception as error:
    st.error(format_error(error))
    st.info("설정 또는 저장된 데이터 확인이 필요합니다. 기존 데이터는 초기화하지 않았습니다.")
