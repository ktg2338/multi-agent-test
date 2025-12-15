"""
예제 1: 기본 채팅

가장 간단한 LangGraph 사용 예제입니다.
단일 질문을 보내고 응답을 받습니다.
"""

import sys
from pathlib import Path

# 프로젝트 루트를 path에 추가
sys.path.insert(0, str(Path(__file__).parent.parent))

from langchain_core.messages import HumanMessage

from src.graph import get_graph


def main():
    # 그래프 가져오기
    graph = get_graph()

    # 단일 질문 실행
    result = graph.invoke(
        {"messages": [HumanMessage(content="Python의 장점을 3가지만 알려주세요.")]}
    )

    # 결과 출력
    print("=" * 50)
    print("기본 채팅 예제")
    print("=" * 50)
    print(f"\n질문: Python의 장점을 3가지만 알려주세요.\n")
    print(f"답변: {result['messages'][-1].content}")


if __name__ == "__main__":
    main()
