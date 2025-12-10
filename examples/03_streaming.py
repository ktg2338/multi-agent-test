"""
예제 3: 스트리밍 출력

LangGraph의 stream() 메서드를 사용하여
실시간으로 응답을 받아 출력합니다.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from langchain_core.messages import HumanMessage

from src.graph import get_graph


def main():
    graph = get_graph()

    print("=" * 50)
    print("스트리밍 출력 예제")
    print("=" * 50)

    question = "인공지능의 미래에 대해 간략히 설명해주세요."
    print(f"\n질문: {question}\n")
    print("답변: ", end="", flush=True)

    # 스트리밍 실행
    for event in graph.stream(
        {"messages": [HumanMessage(content=question)]},
        stream_mode="values"
    ):
        # 마지막 메시지가 AI 메시지인 경우 출력
        if event["messages"]:
            last_message = event["messages"][-1]
            if hasattr(last_message, "content") and last_message.type == "ai":
                print(last_message.content)


if __name__ == "__main__":
    main()
