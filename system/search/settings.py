from datetime import timezone, timedelta
KST = timezone(timedelta(hours=9))

from system.data_manager.config import ALL_CATEGORIES

CATEGORIES = list(ALL_CATEGORIES)

client = None
vector_store_id = None

MODEL = "gpt-4.1-mini"
SCORE_THRESHOLD = 0.3   # 0.5 는 '디저트'→아이스크림처럼 뜻이 가까운 사진까지 버려서 낮춤 (12-01). 최종 선택은 챗봇이 함
MAX_RESULTS = 10
MAX_TOOL_ROUNDS = 5

def configure_search(
    api_client,
    store_id: str,
    model: str = "gpt-4.1-mini",
    score_threshold: float = 0.3,
    max_results: int = 10,
    max_tool_rounds: int = 5
) -> None:

    global client, vector_store_id
    global MODEL, SCORE_THRESHOLD
    global MAX_RESULTS, MAX_TOOL_ROUNDS

    if not store_id:
        raise ValueError("Vector Store ID를 확인해주세요.")

    if not 0 <= score_threshold <= 1:
        raise ValueError("검색 임계값은 0~1 사이여야 합니다.")

    if not 1 <= max_results <= 50:
        raise ValueError("최대 검색 결과는 1~50개여야 합니다.")

    if max_tool_rounds < 1:
        raise ValueError("최대 도구 호출 횟수를 확인해주세요.")

    client = api_client
    vector_store_id = store_id

    MODEL = model
    SCORE_THRESHOLD = score_threshold
    MAX_RESULTS = max_results
    MAX_TOOL_ROUNDS = max_tool_rounds

def get_connection():

    if client is None or not vector_store_id:
        raise RuntimeError("검색 모듈을 먼저 설정해주세요.")

    return client, vector_store_id