"""
LangGraph Graph Definition

그래프는 노드들과 그들 간의 연결(엣지)을 정의합니다.
StateGraph를 사용하여 상태 기반 그래프를 구축합니다.
"""

from langgraph.graph import StateGraph, START, END

from src.state import AgentState
from src.nodes import chatbot_node


def create_graph() -> StateGraph:
    """
    LangGraph 그래프를 생성합니다.

    Returns:
        컴파일된 StateGraph 인스턴스
    """
    # 그래프 빌더 생성
    graph_builder = StateGraph(AgentState)

    # 노드 추가
    graph_builder.add_node("chatbot", chatbot_node)

    # 엣지 추가
    # START -> chatbot: 그래프 시작 시 chatbot 노드로 이동
    graph_builder.add_edge(START, "chatbot")

    # chatbot -> END: chatbot 노드 완료 후 종료
    graph_builder.add_edge("chatbot", END)

    # 그래프 컴파일
    graph = graph_builder.compile()

    return graph


# 싱글톤 그래프 인스턴스
_graph = None


def get_graph():
    """
    그래프 인스턴스를 반환합니다 (싱글톤 패턴).

    Returns:
        컴파일된 그래프 인스턴스
    """
    global _graph
    if _graph is None:
        _graph = create_graph()
    return _graph
