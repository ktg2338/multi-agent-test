"""
예제 6: 복잡한 멀티 에이전트 시스템

이 예제는 LangGraph의 고급 기능들을 종합적으로 활용합니다:
- 멀티 에이전트 아키텍처 (Supervisor 패턴)
- 조건부 라우팅 및 반복 (cycles)
- Human-in-the-loop (사람 승인)
- 병렬 노드 실행
- 상태 관리 및 체크포인팅
- 도구(Tool) 사용

시나리오: 리서치 팀 시뮬레이션
- Supervisor: 작업 분배 및 품질 관리
- Researcher: 정보 수집
- Analyst: 데이터 분석
- Writer: 최종 보고서 작성
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import os
import operator
from typing import Annotated, Literal, TypedDict, Sequence
from dotenv import load_dotenv

from langchain_openai import AzureChatOpenAI
from langchain_core.messages import (
    BaseMessage,
    HumanMessage,
    AIMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()

# =============================================================================
# 상태 정의
# =============================================================================


class ResearchState(TypedDict):
    """복잡한 리서치 시스템의 상태"""

    # 메시지 히스토리
    messages: Annotated[list[BaseMessage], add_messages]
    # 현재 연구 주제
    topic: str
    # 수집된 연구 자료
    research_data: Annotated[list[str], operator.add]
    # 분석 결과
    analysis: str
    # 최종 보고서
    report: str
    # 다음에 실행할 에이전트
    next_agent: str
    # 반복 횟수 (무한 루프 방지)
    iteration: int
    # 사람 승인 필요 여부
    needs_human_approval: bool
    # 작업 완료 여부
    is_complete: bool


# =============================================================================
# LLM 및 도구 설정
# =============================================================================

llm = AzureChatOpenAI(
    azure_deployment=os.getenv("AZURE_DEPLOYMENT_NAME", "gpt-4o"),
    api_version=os.getenv("AZURE_API_VERSION", "2024-02-15-preview"),
    temperature=0.7,
)


# 연구원용 도구들
@tool
def search_web(query: str) -> str:
    """웹에서 정보를 검색합니다."""
    # 실제로는 검색 API를 호출하지만, 여기서는 시뮬레이션
    return f"[검색 결과] '{query}'에 대한 정보: 이것은 시뮬레이션된 검색 결과입니다. 실제 구현에서는 Tavily, Google Search API 등을 사용할 수 있습니다."


@tool
def search_academic(query: str) -> str:
    """학술 자료를 검색합니다."""
    return f"[학술 검색] '{query}' 관련 논문: 시뮬레이션된 학술 검색 결과입니다."


@tool
def get_statistics(topic: str) -> str:
    """주제에 대한 통계 데이터를 가져옵니다."""
    return f"[통계] '{topic}'에 대한 통계 데이터: 샘플 통계 정보입니다."


# 분석가용 도구들
@tool
def analyze_sentiment(text: str) -> str:
    """텍스트의 감성을 분석합니다."""
    return f"[감성 분석] 입력 텍스트의 감성: 중립적 (시뮬레이션)"


@tool
def extract_key_points(text: str) -> str:
    """텍스트에서 핵심 포인트를 추출합니다."""
    return f"[핵심 추출] 주요 포인트 3개가 추출되었습니다 (시뮬레이션)"


@tool
def compare_data(data1: str, data2: str) -> str:
    """두 데이터를 비교 분석합니다."""
    return (
        f"[비교 분석] 데이터 비교 결과: 유사점과 차이점이 발견되었습니다 (시뮬레이션)"
    )


# 도구 목록
researcher_tools = [search_web, search_academic, get_statistics]
analyst_tools = [analyze_sentiment, extract_key_points, compare_data]


# =============================================================================
# 에이전트 노드 정의
# =============================================================================


def supervisor_node(state: ResearchState) -> dict:
    """
    수퍼바이저 노드: 작업 분배 및 품질 관리
    전체 워크플로우를 조율하고 다음 단계를 결정합니다.
    """
    messages = state.get("messages", [])
    topic = state.get("topic", "")
    research_data = state.get("research_data", [])
    analysis = state.get("analysis", "")
    iteration = state.get("iteration", 0)

    # 반복 제한 체크
    if iteration >= 5:
        return {
            "messages": [
                AIMessage(
                    content="[Supervisor] 최대 반복 횟수에 도달했습니다. 작업을 종료합니다."
                )
            ],
            "next_agent": "end",
            "is_complete": True,
        }

    # 현재 상태에 따라 다음 에이전트 결정
    supervisor_prompt = f"""당신은 리서치 팀의 수퍼바이저입니다.
    현재 상태를 분석하고 다음에 어떤 에이전트가 작업해야 하는지 결정하세요.

    주제: {topic}
    수집된 연구 자료 수: {len(research_data)}
    분석 완료 여부: {'예' if analysis else '아니오'}
    현재 반복: {iteration}

    다음 중 하나를 선택하세요:
    - "researcher": 더 많은 정보 수집이 필요한 경우
    - "analyst": 수집된 정보 분석이 필요한 경우
    - "writer": 분석이 완료되어 보고서 작성이 필요한 경우
    - "human_review": 중요한 결정이나 검토가 필요한 경우
    - "end": 모든 작업이 완료된 경우

    선택한 에이전트 이름만 응답하세요."""

    response = llm.invoke(
        [
            SystemMessage(content=supervisor_prompt),
            HumanMessage(
                content=f"현재까지의 대화:\n{[m.content for m in messages[-3:] if hasattr(m, 'content')]}"
            ),
        ]
    )

    next_agent = response.content.strip().lower()

    # 유효한 에이전트인지 확인
    valid_agents = ["researcher", "analyst", "writer", "human_review", "end"]
    if next_agent not in valid_agents:
        next_agent = "researcher" if not research_data else "analyst"

    return {
        "messages": [AIMessage(content=f"[Supervisor] 다음 작업자: {next_agent}")],
        "next_agent": next_agent,
        "iteration": iteration + 1,
        "needs_human_approval": next_agent == "human_review",
    }


def researcher_node(state: ResearchState) -> dict:
    """
    연구원 노드: 정보 수집 담당
    도구를 사용하여 주제에 대한 정보를 수집합니다.
    """
    topic = state.get("topic", "")
    messages = state.get("messages", [])

    # 연구원 시스템 프롬프트
    system_prompt = f"""당신은 전문 연구원입니다.
    주제 '{topic}'에 대해 철저히 조사하세요.
    사용 가능한 도구를 활용하여 다양한 출처에서 정보를 수집하세요.
    수집한 정보를 명확하게 정리하여 보고하세요."""

    # LLM에 도구 바인딩
    llm_with_tools = llm.bind_tools(researcher_tools)

    response = llm_with_tools.invoke(
        [
            SystemMessage(content=system_prompt),
            HumanMessage(content=f"'{topic}'에 대해 조사해주세요."),
        ]
    )

    # 도구 호출이 있는 경우 처리
    new_research = []
    if response.tool_calls:
        for tool_call in response.tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]

            # 도구 실행
            if tool_name == "search_web":
                result = search_web.invoke(tool_args)
            elif tool_name == "search_academic":
                result = search_academic.invoke(tool_args)
            elif tool_name == "get_statistics":
                result = get_statistics.invoke(tool_args)
            else:
                result = "알 수 없는 도구입니다."

            new_research.append(f"{tool_name}: {result}")
    else:
        new_research.append(f"[직접 연구] {response.content}")

    return {
        "messages": [
            AIMessage(
                content=f"[Researcher] 연구 완료: {len(new_research)}개 자료 수집"
            )
        ],
        "research_data": new_research,
        "next_agent": "supervisor",
    }


def analyst_node(state: ResearchState) -> dict:
    """
    분석가 노드: 데이터 분석 담당
    수집된 자료를 분석하고 인사이트를 도출합니다.
    """
    topic = state.get("topic", "")
    research_data = state.get("research_data", [])

    if not research_data:
        return {
            "messages": [AIMessage(content="[Analyst] 분석할 데이터가 없습니다.")],
            "next_agent": "supervisor",
        }

    # 분석 프롬프트
    analysis_prompt = f"""당신은 데이터 분석 전문가입니다.
    다음 연구 자료를 분석하고 주요 인사이트를 도출하세요.

    주제: {topic}

    수집된 연구 자료:
    {chr(10).join(f"- {data}" for data in research_data)}

    다음을 포함하여 분석해주세요:
    1. 핵심 발견 사항
    2. 패턴 및 트렌드
    3. 결론 및 제안"""

    response = llm.invoke(
        [
            SystemMessage(content="당신은 전문 데이터 분석가입니다."),
            HumanMessage(content=analysis_prompt),
        ]
    )

    return {
        "messages": [AIMessage(content=f"[Analyst] 분석 완료")],
        "analysis": response.content,
        "next_agent": "supervisor",
    }


def writer_node(state: ResearchState) -> dict:
    """
    작가 노드: 보고서 작성 담당
    분석 결과를 바탕으로 최종 보고서를 작성합니다.
    """
    topic = state.get("topic", "")
    research_data = state.get("research_data", [])
    analysis = state.get("analysis", "")

    if not analysis:
        return {
            "messages": [
                AIMessage(
                    content="[Writer] 분석 결과가 없어 보고서를 작성할 수 없습니다."
                )
            ],
            "next_agent": "supervisor",
        }

    # 보고서 작성 프롬프트
    report_prompt = f"""당신은 전문 테크니컬 라이터입니다.
다음 정보를 바탕으로 전문적인 연구 보고서를 작성하세요.

주제: {topic}

연구 자료 ({len(research_data)}개):
{chr(10).join(f"- {data[:100]}..." for data in research_data[:5])}

분석 결과:
{analysis}

보고서 형식:
1. 요약 (Executive Summary)
2. 서론
3. 주요 발견
4. 분석 및 논의
5. 결론 및 권고사항"""

    response = llm.invoke(
        [
            SystemMessage(
                content="당신은 전문 보고서 작성자입니다. 명확하고 구조화된 보고서를 작성하세요."
            ),
            HumanMessage(content=report_prompt),
        ]
    )

    return {
        "messages": [AIMessage(content="[Writer] 보고서 작성 완료")],
        "report": response.content,
        "next_agent": "supervisor",
        "is_complete": True,
    }


def human_review_node(state: ResearchState) -> dict:
    """
    사람 검토 노드: Human-in-the-loop
    중요한 결정에 대해 사람의 검토/승인을 요청합니다.
    """
    topic = state.get("topic", "")
    research_data = state.get("research_data", [])
    analysis = state.get("analysis", "")

    review_summary = f"""
=== 현재 진행 상황 검토 요청 ===
주제: {topic}
수집된 자료: {len(research_data)}개
분석 완료: {'예' if analysis else '아니오'}

계속 진행하시겠습니까? (이 시뮬레이션에서는 자동 승인됩니다)
"""

    # 실제 구현에서는 여기서 사용자 입력을 기다림
    # interrupt_before 또는 interrupt_after를 사용하여 구현

    return {
        "messages": [
            AIMessage(content=review_summary),
            HumanMessage(content="승인합니다. 계속 진행해주세요."),
        ],
        "needs_human_approval": False,
        "next_agent": "supervisor",
    }


# =============================================================================
# 라우팅 함수
# =============================================================================


def route_supervisor(
    state: ResearchState,
) -> Literal["researcher", "analyst", "writer", "human_review", "__end__"]:
    """수퍼바이저의 결정에 따라 다음 노드로 라우팅"""
    next_agent = state.get("next_agent", "")
    is_complete = state.get("is_complete", False)

    if is_complete or next_agent == "end":
        return "__end__"

    if next_agent in ["researcher", "analyst", "writer", "human_review"]:
        return next_agent

    return "researcher"  # 기본값


def route_after_agent(state: ResearchState) -> Literal["supervisor", "__end__"]:
    """각 에이전트 작업 후 수퍼바이저로 복귀"""
    if state.get("is_complete", False):
        return "__end__"
    return "supervisor"


# =============================================================================
# 그래프 생성
# =============================================================================


def create_research_graph():
    """복잡한 멀티 에이전트 리서치 그래프 생성"""

    # 그래프 빌더 생성
    graph_builder = StateGraph(ResearchState)

    # 노드 추가
    graph_builder.add_node("supervisor", supervisor_node)
    graph_builder.add_node("researcher", researcher_node)
    graph_builder.add_node("analyst", analyst_node)
    graph_builder.add_node("writer", writer_node)
    graph_builder.add_node("human_review", human_review_node)

    # 시작 -> 수퍼바이저
    graph_builder.add_edge(START, "supervisor")

    # 수퍼바이저에서 조건부 라우팅 (핵심 분기점)
    graph_builder.add_conditional_edges(
        "supervisor",
        route_supervisor,
        {
            "researcher": "researcher",
            "analyst": "analyst",
            "writer": "writer",
            "human_review": "human_review",
            "__end__": END,
        },
    )

    # 각 에이전트 -> 수퍼바이저로 복귀 (사이클 형성)
    graph_builder.add_conditional_edges(
        "researcher", route_after_agent, {"supervisor": "supervisor", "__end__": END}
    )
    graph_builder.add_conditional_edges(
        "analyst", route_after_agent, {"supervisor": "supervisor", "__end__": END}
    )
    graph_builder.add_conditional_edges(
        "writer", route_after_agent, {"supervisor": "supervisor", "__end__": END}
    )
    graph_builder.add_conditional_edges(
        "human_review", route_after_agent, {"supervisor": "supervisor", "__end__": END}
    )

    # 메모리 체크포인터 추가 (상태 저장용)
    memory = MemorySaver()

    # 그래프 컴파일
    graph = graph_builder.compile(checkpointer=memory)

    return graph


# =============================================================================
# 실행 예제
# =============================================================================


def main():
    print("=" * 70)
    print("복잡한 멀티 에이전트 리서치 시스템")
    print("=" * 70)

    # 그래프 생성
    graph = create_research_graph()

    # 그래프 시각화 (Mermaid 형식)
    try:
        print("\n[그래프 구조 (Mermaid)]")
        print(graph.get_graph().draw_mermaid())
    except Exception as e:
        print(f"그래프 시각화 실패: {e}")

    # 연구 주제 설정
    research_topic = "인공지능이 헬스케어 산업에 미치는 영향"

    print(f"\n연구 주제: {research_topic}")
    print("-" * 70)

    # 초기 상태
    initial_state = {
        "messages": [HumanMessage(content=f"'{research_topic}'에 대해 조사해주세요.")],
        "topic": research_topic,
        "research_data": [],
        "analysis": "",
        "report": "",
        "next_agent": "",
        "iteration": 0,
        "needs_human_approval": False,
        "is_complete": False,
    }

    # 스레드 ID (체크포인팅용)
    config = {"configurable": {"thread_id": "research-session-1"}}

    # 스트리밍 실행
    print("\n[실행 로그]")
    for event in graph.stream(initial_state, config, stream_mode="values"):
        # 메시지 출력
        if "messages" in event and event["messages"]:
            last_msg = event["messages"][-1]
            if hasattr(last_msg, "content") and last_msg.content:
                # 에이전트 메시지만 출력
                if last_msg.content.startswith("["):
                    print(f"  {last_msg.content}")

        # 진행 상황 표시
        if event.get("is_complete"):
            print("\n작업 완료!")

    # 최종 상태 가져오기
    final_state = graph.get_state(config)

    # 최종 보고서 출력
    print("\n" + "=" * 70)
    print("최종 보고서")
    print("=" * 70)

    if final_state.values.get("report"):
        print(final_state.values["report"])
    else:
        print("보고서가 생성되지 않았습니다.")

    print("\n" + "=" * 70)
    print("세션 통계")
    print("=" * 70)
    print(f"총 반복 횟수: {final_state.values.get('iteration', 0)}")
    print(f"수집된 자료 수: {len(final_state.values.get('research_data', []))}")
    print(f"분석 완료: {'예' if final_state.values.get('analysis') else '아니오'}")


def demo_parallel_execution():
    """병렬 실행 데모"""
    print("\n" + "=" * 70)
    print("병렬 실행 데모")
    print("=" * 70)

    from langgraph.graph import StateGraph, START, END
    from typing import TypedDict
    import time

    class ParallelState(TypedDict):
        results: Annotated[list[str], operator.add]

    def task_a(state: ParallelState) -> dict:
        """작업 A"""
        time.sleep(0.1)  # 시뮬레이션
        return {"results": ["Task A 완료"]}

    def task_b(state: ParallelState) -> dict:
        """작업 B"""
        time.sleep(0.1)
        return {"results": ["Task B 완료"]}

    def task_c(state: ParallelState) -> dict:
        """작업 C"""
        time.sleep(0.1)
        return {"results": ["Task C 완료"]}

    def aggregator(state: ParallelState) -> dict:
        """결과 집계"""
        return {"results": [f"총 {len(state['results'])}개 작업 완료"]}

    # 병렬 그래프 생성
    graph_builder = StateGraph(ParallelState)

    graph_builder.add_node("task_a", task_a)
    graph_builder.add_node("task_b", task_b)
    graph_builder.add_node("task_c", task_c)
    graph_builder.add_node("aggregator", aggregator)

    # 병렬 실행을 위한 엣지 설정
    graph_builder.add_edge(START, "task_a")
    graph_builder.add_edge(START, "task_b")
    graph_builder.add_edge(START, "task_c")

    graph_builder.add_edge("task_a", "aggregator")
    graph_builder.add_edge("task_b", "aggregator")
    graph_builder.add_edge("task_c", "aggregator")

    graph_builder.add_edge("aggregator", END)

    graph = graph_builder.compile()

    # 실행
    result = graph.invoke({"results": []})
    print(f"결과: {result['results']}")


if __name__ == "__main__":
    main()
    # demo_parallel_execution()  # 필요시 주석 해제
