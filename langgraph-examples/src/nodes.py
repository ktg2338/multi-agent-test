"""
LangGraph Node Functions

노드는 그래프에서 실제 작업을 수행하는 함수입니다.
각 노드는 State를 받아서 State 업데이트를 반환합니다.
"""

import os
from dotenv import load_dotenv
from langchain_openai import AzureChatOpenAI
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from src.state import AgentState

# 환경 변수 로드
load_dotenv()

# Azure OpenAI LLM 초기화
llm = AzureChatOpenAI(
    azure_deployment=os.getenv("AZURE_DEPLOYMENT_NAME", "gpt-4o-mini"),
    api_version=os.getenv("AZURE_API_VERSION", "2024-02-15-preview"),
    temperature=0,
)


def chatbot_node(state: AgentState) -> dict:
    """
    챗봇 노드: LLM을 호출하여 응답을 생성합니다.

    Args:
        state: 현재 에이전트 상태

    Returns:
        messages 키를 포함한 상태 업데이트 딕셔너리
    """
    messages = state["messages"]

    # 시스템 메시지 추가 (첫 메시지가 시스템 메시지가 아닌 경우)
    if not messages or not isinstance(messages[0], SystemMessage):
        system_message = SystemMessage(
            content="당신은 친절하고 도움이 되는 AI 어시스턴트입니다. "
            "사용자의 질문에 명확하고 정확하게 답변해주세요."
        )
        messages = [system_message] + list(messages)

    # LLM 호출
    response = llm.invoke(messages)

    return {"messages": [response]}
