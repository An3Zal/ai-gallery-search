
import json
import openai

from datetime import datetime
from time import perf_counter

from . import settings
from .settings import KST
from .prompts import SYSTEM_PROMPT, RESPONSE_FORMAT
from .tools import TOOLS, execute_tool


def _ask_chatbot(
    message: str,
    history: list[dict]
) -> dict:

    if not message.strip():
        return {
            "answer": "질문을 입력해주세요.",
            "photo_ids": []
        }

    # 전체 처리 시간 측정
    total_start = perf_counter()

    client, _ = settings.get_connection()

    today = datetime.now(KST).strftime("%Y-%m-%d")

    instructions = (
        SYSTEM_PROMPT
        + f"\n현재 날짜: {today}"
    )

    input_messages = []

    # 실제 검색 및 조회된 사진 ID 관리
    allowed_photo_ids = set()

    # 현재 질문 내에서 동일한 함수 호출 결과 재사용
    tool_cache = {}

    # GPT 및 도구 처리 시간 누적
    total_llm_time = 0.0
    total_tool_time = 0.0

    # GPT 호출 횟수 및 토큰 사용량
    llm_call_count = 0
    total_input_tokens = 0
    total_output_tokens = 0

    # ========================================
    # 1. 이전 대화 내역 구성
    # ========================================

    for chat in history:

        role = chat["role"]
        content = chat["content"]

        if role not in ("user", "assistant"):
            raise ValueError(
                "대화 기록 형식을 확인해주세요."
            )

        if role == "assistant":

            previous_ids = chat.get("photo_ids", [])

            if previous_ids:
                content += (
                    "\n이전 검색 결과 사진 ID 순서: "
                    + json.dumps(
                        previous_ids,
                        ensure_ascii=False
                    )
                )

        input_messages.append({
            "role": role,
            "content": content
        })

    input_messages.append({
        "role": "user",
        "content": message
    })

    # ========================================
    # 2. GPT 호출 및 Function Calling
    # ========================================

    for round_index in range(
        settings.MAX_TOOL_ROUNDS + 1
    ):

        # GPT API 호출 시간 측정
        llm_start = perf_counter()

        response = client.responses.create(
            model=settings.MODEL,
            instructions=instructions,
            input=input_messages,
            tools=TOOLS,
            text={
                "format": RESPONSE_FORMAT
            },
            store=False
        )

        llm_elapsed = perf_counter() - llm_start

        total_llm_time += llm_elapsed
        llm_call_count += 1

        print(
            f"\n[GPT {llm_call_count}차 호출] "
            f"{llm_elapsed:.2f}초"
        )

        # 토큰 사용량 확인
        if response.usage:

            input_tokens = response.usage.input_tokens
            output_tokens = response.usage.output_tokens

            total_input_tokens += input_tokens
            total_output_tokens += output_tokens

            print("입력 토큰:", input_tokens)
            print("출력 토큰:", output_tokens)

        if response.status != "completed":
            raise RuntimeError(
                "챗봇 응답 생성이 완료되지 않았습니다."
            )

        tool_calls = [
            item for item in response.output
            if item.type == "function_call"
        ]

        # ========================================
        # 3. 최종 답변 생성 및 사진 ID 검증
        # ========================================

        if not tool_calls:

            if not response.output_text:
                raise RuntimeError(
                    "챗봇 답변을 생성하지 못했습니다."
                )

            result = json.loads(
                response.output_text
            )

            generated_count = len(result["photo_ids"])

            # 실제 검색 및 조회된 사진만 반환
            result["photo_ids"] = list(dict.fromkeys(
                photo_id
                for photo_id in result["photo_ids"]
                if photo_id in allowed_photo_ids
            ))

            # 최종 성능 측정 결과
            print("\n===== 최종 처리 결과 =====")

            print("GPT 호출 횟수:", llm_call_count)

            print(
                f"GPT 전체 처리 시간: "
                f"{total_llm_time:.2f}초"
            )

            print(
                f"도구 전체 처리 시간: "
                f"{total_tool_time:.2f}초"
            )

            print("전체 입력 토큰:", total_input_tokens)
            print("전체 출력 토큰:", total_output_tokens)

            print("GPT 반환 사진 수:", generated_count)

            print(
                "도구에서 확인된 사진 수:",
                len(allowed_photo_ids)
            )

            print(
                "최종 반환 사진 수:",
                len(result["photo_ids"])
            )

            print(
                f"전체 처리 시간: "
                f"{perf_counter() - total_start:.2f}초"
            )

            return result

        if round_index == settings.MAX_TOOL_ROUNDS:
            break

        input_messages.extend(
            response.output
        )

        # ========================================
        # 4. 실제 함수 실행 및 캐싱
        # ========================================

        for tool_call in tool_calls:

            arguments = json.loads(
                tool_call.arguments
            )

            # 함수 이름과 인자를 캐시 식별값으로 사용
            cache_key = (
                tool_call.name,
                json.dumps(
                    arguments,
                    sort_keys=True,
                    ensure_ascii=False
                )
            )

            print("\n===== Function Calling =====")
            print("호출 함수:", tool_call.name)
            print("전달 인자:", arguments)

            tool_start = perf_counter()

            # 검색 및 상세 조회 함수만 캐싱
            cacheable = tool_call.name in (
                "search_photos",
                "get_photo_detail"
            )

            # 동일한 함수 호출 결과가 있으면 재사용
            if cacheable and cache_key in tool_cache:

                tool_result = tool_cache[cache_key]

                print("캐시 사용: True")

            else:

                tool_result = execute_tool(
                    tool_call.name,
                    arguments
                )

                if cacheable:
                    tool_cache[cache_key] = tool_result

                print("캐시 사용: False")

            # 함수 실행 시간 측정
            tool_elapsed = perf_counter() - tool_start
            total_tool_time += tool_elapsed

            print(
                f"함수 처리 시간: "
                f"{tool_elapsed:.2f}초"
            )

            # 함수 결과 확인
            if isinstance(tool_result, list):
                print("검색 결과 수:", len(tool_result))

            elif isinstance(tool_result, dict):
                print(
                    "사진 정보 조회 성공:",
                    bool(tool_result)
                )

            # ========================================
            # 5. 실제 조회된 사진 ID 수집
            # ========================================

            if isinstance(tool_result, list):

                for item in tool_result:

                    if item.get("photo_id"):
                        allowed_photo_ids.add(
                            item["photo_id"]
                        )

            elif isinstance(tool_result, dict):

                if tool_result.get("photo_id"):
                    allowed_photo_ids.add(
                        tool_result["photo_id"]
                    )

            # 함수 실행 결과를 GPT에 전달
            input_messages.append({
                "type": "function_call_output",
                "call_id": tool_call.call_id,
                "output": json.dumps(
                    tool_result,
                    ensure_ascii=False
                )
            })

    return {
        "answer": "검색 요청을 처리하지 못했습니다. 다시 질문해주세요.",
        "photo_ids": []
    }


# ========================================
# 6. 챗봇 외부 호출 함수 및 예외 처리
# ========================================

def ask_chatbot(
    message: str,
    history: list[dict]
) -> dict:

    try:

        return _ask_chatbot(
            message,
            history
        )

    except openai.AuthenticationError as e:
        raise RuntimeError(
            "OpenAI API 인증에 실패했습니다."
        ) from e

    except openai.RateLimitError as e:
        raise RuntimeError(
            "API 요청 한도 또는 사용량 제한을 확인해주세요."
        ) from e

    except openai.APIConnectionError as e:
        raise RuntimeError(
            "AI 서버에 연결할 수 없습니다."
        ) from e

    except openai.APIError as e:
        raise RuntimeError(
            "AI 서비스 처리 중 오류가 발생했습니다."
        ) from e

    except json.JSONDecodeError as e:
        raise RuntimeError(
            "챗봇 응답을 처리하지 못했습니다."
        ) from e

    except ValueError as e:
        raise ValueError(
            "검색 조건 또는 입력값을 확인해주세요."
        ) from e
