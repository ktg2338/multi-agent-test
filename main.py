"""
LangGraph Main Entry Point

그래프를 실행하고 대화를 처리하는 메인 모듈입니다.
"""
import os
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage

from src.graph import get_graph


def main():
    """메인 함수: 대화형 챗봇을 실행합니다."""
    # 환경 변수 로드
    load_dotenv()

    # API 키 확인
    if not os.getenv("OPENAI_API_KEY"):
        print("Error: OPENAI_API_KEY 환경 변수를 설정해주세요.")
        print("1. .env.example을 .env로 복사하세요")
        print("2. .env 파일에 실제 API 키를 입력하세요")
        return

    # 그래프 가져오기
    graph = get_graph()

    print("=" * 50)
    print("LangGraph 챗봇에 오신 것을 환영합니다!")
    print("종료하려면 'quit' 또는 'exit'를 입력하세요.")
    print("=" * 50)

    while True:
        # 사용자 입력 받기
        user_input = input("\n사용자: ").strip()

        # 종료 조건 확인
        if user_input.lower() in ["quit", "exit", "q"]:
            print("\n챗봇을 종료합니다. 안녕히 가세요!")
            break

        if not user_input:
            continue

        # 그래프 실행
        result = graph.invoke({
            "messages": [HumanMessage(content=user_input)]
        })

        # 응답 출력
        ai_message = result["messages"][-1]
        print(f"\nAI: {ai_message.content}")


def run_single_query(query: str) -> str:
    """
    단일 쿼리를 실행합니다.

    Args:
        query: 사용자 질문

    Returns:
        AI 응답 문자열
    """
    load_dotenv()
    graph = get_graph()

    result = graph.invoke({
        "messages": [HumanMessage(content=query)]
    })

    return result["messages"][-1].content


if __name__ == "__main__":
    main()
