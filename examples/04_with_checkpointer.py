"""
예제 4: 체크포인터를 사용한 대화 지속성

MemorySaver를 사용하여 대화 상태를 저장하고
thread_id로 대화를 구분하여 관리합니다.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import HumanMessage

from src.state import AgentState
from src.nodes import chatbot_node


def create_graph_with_memory():
    """메모리가 있는 그래프 생성"""
    # 그래프 빌더
    graph_builder = StateGraph(AgentState)

    # 노드 추가
    graph_builder.add_node("chatbot", chatbot_node)

    # 엣지 추가
    graph_builder.add_edge(START, "chatbot")
    graph_builder.add_edge("chatbot", END)

    # 체크포인터 설정 (메모리 기반)
    memory = MemorySaver()

    # 그래프 컴파일 (체크포인터 포함)
    graph = graph_builder.compile(checkpointer=memory)

    return graph


def main():
    print("=" * 50)
    print("체크포인터 예제 (대화 지속성)")
    print("=" * 50)

    graph = create_graph_with_memory()

    # 설정: thread_id로 대화 세션 구분
    config = {"configurable": {"thread_id": "user-123"}}

    # 첫 번째 대화
    print("\n--- 첫 번째 대화 ---")
    result1 = graph.invoke(
        {"messages": [HumanMessage(content="내 이름은 홍길동이야.")]},
        config=config
    )
    print(f"AI: {result1['messages'][-1].content}")

    # 두 번째 대화 (같은 thread_id - 이전 대화 기억)
    print("\n--- 두 번째 대화 (같은 세션) ---")
    result2 = graph.invoke(
        {"messages": [HumanMessage(content="내 이름이 뭐라고 했지?")]},
        config=config
    )
    print(f"AI: {result2['messages'][-1].content}")

    # 다른 thread_id로 새 대화
    print("\n--- 새로운 세션 (다른 thread_id) ---")
    new_config = {"configurable": {"thread_id": "user-456"}}
    result3 = graph.invoke(
        {"messages": [HumanMessage(content="내 이름이 뭐야?")]},
        config=new_config
    )
    print(f"AI: {result3['messages'][-1].content}")


if __name__ == "__main__":
    main()
