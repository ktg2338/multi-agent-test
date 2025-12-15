"""
LangGraph State Definition

State는 그래프의 모든 노드 간에 공유되는 데이터 구조입니다.
TypedDict를 사용하여 타입 안전성을 보장합니다.
"""

from typing import Annotated, TypedDict
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """
    에이전트의 상태를 정의합니다.

    Attributes:
        messages: 대화 메시지 목록. add_messages reducer를 사용하여
                  새 메시지가 기존 목록에 추가됩니다.
    """

    messages: Annotated[list, add_messages]
