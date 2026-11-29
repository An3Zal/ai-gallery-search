import json
import openai

from datetime import datetime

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

    client, _ = settings.get_connection()

    today = datetime.now(KST).strftime("%Y-%m-%d")

    instructions = (
        SYSTEM_PROMPT
        + f"\n현재 날짜: {today}"
    )

    input_messages = []

    allowed_photo_ids = set()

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

    for round_index in range(
        settings.MAX_TOOL_ROUNDS + 1
    ):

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

        if response.status != "completed":
            raise RuntimeError(
                "챗봇 응답 생성이 완료되지 않았습니다."
            )

        tool_calls = [
            item for item in response.output
            if item.type == "function_call"
        ]

        if not tool_calls:

            if not response.output_text:
                raise RuntimeError(
                    "챗봇 답변을 생성하지 못했습니다."
                )

            result = json.loads(
                response.output_text
            )

            result["photo_ids"] = list(dict.fromkeys(
                photo_id
                for photo_id in result["photo_ids"]
                if photo_id in allowed_photo_ids
            ))

            return result

        if round_index == settings.MAX_TOOL_ROUNDS:
            break

        input_messages.extend(
            response.output
        )

        for tool_call in tool_calls:

            arguments = json.loads(
                tool_call.arguments
            )
            tool_result = execute_tool(
                tool_call.name,
          arguments
)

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