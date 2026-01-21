"""
예제 3: 스트리밍 출력

LangGraph의 astream_events()를 사용하여
토큰 단위로 실시간 응답을 받아 출력합니다.
"""

import sys
import asyncio
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from langchain_core.messages import HumanMessage

from src.graph import get_graph


async def main():
    graph = get_graph()

    print("=" * 50)
    print("스트리밍 출력 예제")
    print("=" * 50)

    question = "인공지능의 미래에 대해 간략히 설명해주세요."
    print(f"\n질문: {question}\n")
    print("답변: ", end="", flush=True)

    # 토큰 단위 스트리밍 (astream_events 사용)
    async for event in graph.astream_events(
        {"messages": [HumanMessage(content=question)]},
        version="v2",
    ):
        # LLM에서 나오는 토큰 스트림 캡처
        if event["event"] == "on_chat_model_stream":
            chunk = event["data"]["chunk"]
            if chunk.content:
                print(chunk.content, end="", flush=True)

    print()  # 줄바꿈


if __name__ == "__main__":
    asyncio.run(main())
