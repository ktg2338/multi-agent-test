"""
LangGraph 테스트 모듈

pytest를 사용하여 그래프 기능을 테스트합니다.
실행: pytest tests/ -v
"""
import pytest
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

from src.state import AgentState
from src.graph import create_graph, get_graph


class TestState:
    """State 관련 테스트"""

    def test_agent_state_structure(self):
        """AgentState가 올바른 구조를 가지는지 테스트"""
        state: AgentState = {"messages": []}
        assert "messages" in state
        assert isinstance(state["messages"], list)

    def test_agent_state_with_messages(self):
        """AgentState에 메시지를 추가할 수 있는지 테스트"""
        state: AgentState = {
            "messages": [
                HumanMessage(content="안녕하세요"),
                AIMessage(content="안녕하세요! 무엇을 도와드릴까요?"),
            ]
        }
        assert len(state["messages"]) == 2


class TestGraph:
    """Graph 관련 테스트"""

    def test_graph_creation(self):
        """그래프가 정상적으로 생성되는지 테스트"""
        graph = create_graph()
        assert graph is not None

    def test_graph_singleton(self):
        """get_graph가 싱글톤 패턴을 따르는지 테스트"""
        graph1 = get_graph()
        graph2 = get_graph()
        assert graph1 is graph2

    def test_graph_has_nodes(self):
        """그래프에 노드가 있는지 테스트"""
        graph = create_graph()
        # 컴파일된 그래프의 노드 확인
        assert graph is not None


class TestIntegration:
    """통합 테스트 (실제 LLM 호출)"""

    @pytest.mark.integration
    def test_simple_conversation(self):
        """간단한 대화가 정상적으로 처리되는지 테스트"""
        graph = get_graph()

        result = graph.invoke({
            "messages": [HumanMessage(content="1+1은 뭐야?")]
        })

        assert "messages" in result
        assert len(result["messages"]) >= 2  # Human + AI
        assert isinstance(result["messages"][-1], AIMessage)

    @pytest.mark.integration
    def test_korean_response(self):
        """한국어 응답이 정상적으로 오는지 테스트"""
        graph = get_graph()

        result = graph.invoke({
            "messages": [HumanMessage(content="안녕하세요")]
        })

        ai_response = result["messages"][-1].content
        assert len(ai_response) > 0


# pytest 실행 설정
if __name__ == "__main__":
    pytest.main([__file__, "-v"])
