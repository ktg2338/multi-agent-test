"""
예제 5: 조건부 엣지 (Conditional Edges)

사용자 입력에 따라 다른 노드로 라우팅하는 예제입니다.
조건부 엣지를 사용하여 그래프 흐름을 동적으로 제어합니다.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import os
from typing import Literal
from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END
from langchain_openai import AzureChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

from src.state import AgentState

load_dotenv()

# LLM 초기화
llm = AzureChatOpenAI(
    azure_deployment=os.getenv("AZURE_DEPLOYMENT_NAME", "gpt-4o"),
    api_version=os.getenv("AZURE_API_VERSION", "2024-02-15-preview"),
    temperature=0,
)


def classifier_node(state: AgentState) -> dict:
    """사용자 의도를 분류하는 노드"""
    messages = state["messages"]
    last_message = messages[-1].content

    # 분류를 위한 시스템 메시지
    classification_prompt = [
        SystemMessage(
            content="""사용자 메시지를 분류하세요.
- 질문이면 'question'
- 인사면 'greeting'
- 그 외는 'other'
한 단어로만 응답하세요."""
        ),
        HumanMessage(content=last_message),
    ]

    response = llm.invoke(classification_prompt)
    intent = response.content.strip().lower()

    # 상태에 intent 저장 (실제로는 State에 필드 추가 필요)
    return {"messages": messages, "_intent": intent}


def greeting_node(state: AgentState) -> dict:
    """인사 처리 노드"""
    return {
        "messages": [
            llm.invoke(
                [SystemMessage(content="친근하게 인사해주세요."), state["messages"][-1]]
            )
        ]
    }


def question_node(state: AgentState) -> dict:
    """질문 처리 노드"""
    return {
        "messages": [
            llm.invoke(
                [
                    SystemMessage(content="질문에 상세하고 도움이 되게 답변해주세요."),
                    state["messages"][-1],
                ]
            )
        ]
    }


def other_node(state: AgentState) -> dict:
    """기타 처리 노드"""
    return {
        "messages": [
            llm.invoke(
                [
                    SystemMessage(content="일반적인 대화에 자연스럽게 응답해주세요."),
                    state["messages"][-1],
                ]
            )
        ]
    }


def route_by_intent(state: AgentState) -> Literal["greeting", "question", "other"]:
    """의도에 따라 다음 노드 결정"""
    # 간단한 키워드 기반 라우팅
    last_message = state["messages"][-1].content.lower()

    if any(word in last_message for word in ["안녕", "hello", "hi", "반가"]):
        return "greeting"
    elif "?" in last_message or any(
        word in last_message for word in ["뭐", "어떻게", "왜", "언제", "누구"]
    ):
        return "question"
    else:
        return "other"


def create_conditional_graph():
    """조건부 엣지가 있는 그래프 생성"""
    graph_builder = StateGraph(AgentState)

    # 노드 추가
    graph_builder.add_node("greeting", greeting_node)
    graph_builder.add_node("question", question_node)
    graph_builder.add_node("other", other_node)

    # 조건부 엣지: START에서 의도에 따라 분기
    graph_builder.add_conditional_edges(
        START,
        route_by_intent,
        {
            "greeting": "greeting",
            "question": "question",
            "other": "other",
        },
    )

    # 모든 노드에서 END로
    graph_builder.add_edge("greeting", END)
    graph_builder.add_edge("question", END)
    graph_builder.add_edge("other", END)

    return graph_builder.compile()


def main():
    print("=" * 50)
    print("조건부 엣지 예제")
    print("=" * 50)

    graph = create_conditional_graph()

    # 테스트 케이스들
    test_inputs = [
        "안녕하세요!",
        "Python이 뭐야?",
        "오늘 날씨가 좋네요.",
    ]

    for user_input in test_inputs:
        print(f"\n입력: {user_input}")
        result = graph.invoke({"messages": [HumanMessage(content=user_input)]})
        print(f"응답: {result['messages'][-1].content}")


if __name__ == "__main__":
    main()
