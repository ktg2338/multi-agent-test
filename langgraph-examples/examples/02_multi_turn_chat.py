"""
예제 2: 멀티턴 대화

대화 히스토리를 유지하면서 여러 번의 대화를 진행합니다.
LangGraph의 State가 메시지를 누적하는 방식을 보여줍니다.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from langchain_core.messages import HumanMessage, AIMessage

from src.graph import get_graph


def main():
    graph = get_graph()

    print("=" * 50)
    print("멀티턴 대화 예제")
    print("=" * 50)

    # 대화 시나리오
    conversations = [
        "난 원숭이야. 기억해줘.",
        "내가 좋아하는 색깔은 파란색이야.",
        "내가 뭐라고 했지?",
        "내가 좋아하는 색깔은?",
    ]

    # 대화 히스토리
    messages = []

    for user_input in conversations:
        print(f"\n사용자: {user_input}")

        # 새 메시지 추가
        messages.append(HumanMessage(content=user_input))

        # 그래프 실행
        result = graph.invoke({"messages": messages})

        # AI 응답 추출
        ai_message = result["messages"][-1]
        print(f"AI: {ai_message.content}")

        # 히스토리 업데이트
        messages = result["messages"]


if __name__ == "__main__":
    main()
