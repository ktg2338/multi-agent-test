"""
예제 8: ReAct 패턴 (Reasoning + Acting)

ReAct는 LLM이 문제를 해결할 때 다음 사이클을 반복하는 패턴입니다:
1. Thought (생각): 현재 상황 분석 및 다음 행동 계획
2. Action (행동): 도구 호출
3. Observation (관찰): 도구 결과 확인
4. 반복 또는 Final Answer (최종 답변)

이 패턴은 복잡한 추론이 필요한 작업에 효과적입니다.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import os
import operator
from typing import Annotated, Literal, TypedDict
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

load_dotenv()

# =============================================================================
# 상태 정의
# =============================================================================


class ReActState(TypedDict):
    """ReAct 에이전트 상태"""

    messages: Annotated[list[BaseMessage], add_messages]
    # 현재 단계 추적
    current_step: str  # "think", "act", "observe", "answer"
    # 사고 과정 기록
    thought_process: Annotated[list[str], operator.add]
    # 반복 횟수 (무한 루프 방지)
    iteration: int
    # 최종 답변
    final_answer: str


# =============================================================================
# LLM 및 도구 설정
# =============================================================================

llm = AzureChatOpenAI(
    azure_deployment=os.getenv("AZURE_DEPLOYMENT_NAME", "gpt-4o"),
    api_version=os.getenv("AZURE_API_VERSION", "2024-02-15-preview"),
    temperature=0,
)


# ReAct용 도구들
@tool
def calculator(expression: str) -> str:
    """수학 계산을 수행합니다. 예: '2 + 3 * 4'"""
    try:
        # 안전한 수식 평가 (실제 환경에서는 더 안전한 방법 사용)
        allowed_chars = set("0123456789+-*/.() ")
        if all(c in allowed_chars for c in expression):
            result = eval(expression)
            return f"계산 결과: {expression} = {result}"
        else:
            return "오류: 허용되지 않은 문자가 포함되어 있습니다."
    except Exception as e:
        return f"계산 오류: {str(e)}"


@tool
def search_knowledge(query: str) -> str:
    """지식 베이스에서 정보를 검색합니다."""
    # 시뮬레이션된 지식 베이스
    knowledge_base = {
        "python": "Python은 1991년 귀도 반 로섬이 만든 프로그래밍 언어입니다. 현재 버전은 3.12입니다.",
        "langgraph": "LangGraph는 LangChain 팀이 만든 라이브러리로, 상태 기반 멀티 에이전트 워크플로우를 구축할 수 있습니다.",
        "react": "ReAct는 'Reasoning and Acting'의 약자로, LLM이 추론과 행동을 번갈아 수행하는 패턴입니다.",
        "서울 인구": "2024년 기준 서울 인구는 약 950만 명입니다.",
        "대한민국 수도": "대한민국의 수도는 서울입니다.",
    }

    query_lower = query.lower()
    for key, value in knowledge_base.items():
        if key in query_lower:
            return f"[검색 결과] {value}"

    return f"[검색 결과] '{query}'에 대한 정보를 찾을 수 없습니다."


@tool
def get_current_weather(location: str) -> str:
    """현재 날씨 정보를 가져옵니다."""
    # 시뮬레이션
    weather_data = {
        "서울": "맑음, 15°C, 습도 45%",
        "부산": "흐림, 18°C, 습도 60%",
        "제주": "비, 20°C, 습도 80%",
    }
    return f"[날씨] {location}: {weather_data.get(location, '정보 없음')}"


@tool
def get_date_info(query: str) -> str:
    """날짜 관련 정보를 제공합니다."""
    from datetime import datetime

    now = datetime.now()
    if "오늘" in query or "today" in query.lower():
        return f"[날짜] 오늘은 {now.strftime('%Y년 %m월 %d일 %A')}입니다."
    elif "시간" in query or "time" in query.lower():
        return f"[시간] 현재 시간은 {now.strftime('%H시 %M분')}입니다."
    else:
        return f"[날짜] 현재: {now.strftime('%Y-%m-%d %H:%M:%S')}"


# 도구 목록
tools = [calculator, search_knowledge, get_current_weather, get_date_info]

# LLM에 도구 바인딩
llm_with_tools = llm.bind_tools(tools)


# =============================================================================
# ReAct 프롬프트
# =============================================================================

REACT_SYSTEM_PROMPT = """당신은 ReAct (Reasoning and Acting) 패턴을 따르는 AI 에이전트입니다.

문제를 해결할 때 다음 단계를 따르세요:

1. **Thought (생각)**: 현재 상황을 분석하고 다음에 무엇을 해야 할지 생각합니다.
2. **Action (행동)**: 필요한 도구를 사용합니다.
3. **Observation (관찰)**: 도구의 결과를 확인합니다.
4. 필요하면 1-3을 반복합니다.
5. **Final Answer**: 충분한 정보가 모이면 최종 답변을 제공합니다.

사용 가능한 도구:
- calculator: 수학 계산 (예: "2 + 3 * 4")
- search_knowledge: 지식 검색
- get_current_weather: 날씨 정보 (도시명 필요)
- get_date_info: 날짜/시간 정보

중요 규칙:
- 각 단계에서 명확하게 생각을 표현하세요.
- 도구가 필요 없으면 바로 답변하세요.
- 최대 5번까지만 도구를 사용할 수 있습니다.
- 도구 결과를 잘 분석하여 다음 행동을 결정하세요.

응답 형식:
Thought: [현재 상황 분석 및 계획]
(도구 호출이 필요하면 도구를 호출하세요)
(충분한 정보가 있으면) Final Answer: [최종 답변]
"""


# =============================================================================
# 노드 정의
# =============================================================================


def reasoning_node(state: ReActState) -> dict:
    """
    추론 노드: 현재 상황을 분석하고 다음 행동을 결정
    도구 호출이 필요하면 tool_calls를 포함한 응답 생성
    """
    messages = state.get("messages", [])
    iteration = state.get("iteration", 0)

    # 시스템 메시지가 없으면 추가
    if not any(isinstance(m, SystemMessage) for m in messages):
        messages = [SystemMessage(content=REACT_SYSTEM_PROMPT)] + list(messages)

    # 반복 제한 체크
    if iteration >= 5:
        return {
            "messages": [
                AIMessage(
                    content="Thought: 최대 반복 횟수에 도달했습니다. 지금까지 수집한 정보로 답변하겠습니다.\n\n"
                    "Final Answer: 충분한 정보를 수집하지 못했지만, 현재까지의 정보를 바탕으로 최선의 답변을 드립니다."
                )
            ],
            "current_step": "answer",
            "iteration": iteration,
        }

    # LLM 호출 (도구 바인딩된 버전)
    response = llm_with_tools.invoke(messages)

    # 사고 과정 기록
    thought = f"[Iteration {iteration + 1}] {response.content[:200] if response.content else '(도구 호출)'}"

    return {
        "messages": [response],
        "thought_process": [thought],
        "iteration": iteration + 1,
        "current_step": "act" if response.tool_calls else "answer",
    }


def tool_executor_node(state: ReActState) -> dict:
    """
    도구 실행 노드: 도구를 실행하고 결과를 반환
    """
    messages = state.get("messages", [])
    last_message = messages[-1]

    tool_results = []

    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        for tool_call in last_message.tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]

            # 도구 실행
            if tool_name == "calculator":
                result = calculator.invoke(tool_args)
            elif tool_name == "search_knowledge":
                result = search_knowledge.invoke(tool_args)
            elif tool_name == "get_current_weather":
                result = get_current_weather.invoke(tool_args)
            elif tool_name == "get_date_info":
                result = get_date_info.invoke(tool_args)
            else:
                result = f"알 수 없는 도구: {tool_name}"

            tool_results.append(
                ToolMessage(content=str(result), tool_call_id=tool_call["id"])
            )

    return {
        "messages": tool_results,
        "thought_process": [f"[Observation] 도구 결과 {len(tool_results)}개 수신"],
        "current_step": "think",  # 다시 추론 단계로
    }


def answer_node(state: ReActState) -> dict:
    """
    최종 답변 노드: 최종 답변 추출 및 정리
    """
    messages = state.get("messages", [])
    last_message = messages[-1]

    # 마지막 AI 메시지에서 Final Answer 추출
    content = last_message.content if hasattr(last_message, "content") else ""

    if "Final Answer:" in content:
        final_answer = content.split("Final Answer:")[-1].strip()
    else:
        final_answer = content

    return {
        "final_answer": final_answer,
        "current_step": "done",
    }


# =============================================================================
# 라우팅 함수
# =============================================================================


def route_after_reasoning(state: ReActState) -> Literal["tool_executor", "answer"]:
    """추론 후 다음 단계 결정"""
    current_step = state.get("current_step", "think")

    if current_step == "act":
        return "tool_executor"
    else:
        return "answer"


def route_after_tool(state: ReActState) -> Literal["reasoning", "answer"]:
    """도구 실행 후 다음 단계 결정"""
    # 항상 다시 추론 단계로 (결과 분석 필요)
    return "reasoning"


# =============================================================================
# 그래프 생성
# =============================================================================


def create_react_graph():
    """ReAct 패턴 그래프 생성"""

    graph_builder = StateGraph(ReActState)

    # 노드 추가
    graph_builder.add_node("reasoning", reasoning_node)
    graph_builder.add_node("tool_executor", tool_executor_node)
    graph_builder.add_node("answer", answer_node)

    # 엣지 설정
    graph_builder.add_edge(START, "reasoning")

    # 추론 후 조건부 분기
    graph_builder.add_conditional_edges(
        "reasoning",
        route_after_reasoning,
        {
            "tool_executor": "tool_executor",
            "answer": "answer",
        },
    )

    # 도구 실행 후 다시 추론으로
    graph_builder.add_edge("tool_executor", "reasoning")

    # 답변 후 종료
    graph_builder.add_edge("answer", END)

    return graph_builder.compile()


# =============================================================================
# 실행 함수
# =============================================================================


def run_react_agent(question: str, verbose: bool = True) -> str:
    """ReAct 에이전트 실행"""

    graph = create_react_graph()

    initial_state = {
        "messages": [HumanMessage(content=question)],
        "current_step": "think",
        "thought_process": [],
        "iteration": 0,
        "final_answer": "",
    }

    if verbose:
        print(f"\n{'='*70}")
        print(f"질문: {question}")
        print("=" * 70)

    # 스트리밍 실행
    for event in graph.stream(initial_state, stream_mode="values"):
        if verbose:
            # 사고 과정 출력
            thoughts = event.get("thought_process", [])
            if thoughts:
                for thought in thoughts[-1:]:  # 새로운 생각만
                    print(f"\n{thought}")

            # 메시지 내용 출력
            messages = event.get("messages", [])
            if messages:
                last_msg = messages[-1]
                if isinstance(last_msg, AIMessage) and last_msg.content:
                    content = last_msg.content
                    if len(content) > 300:
                        content = content[:300] + "..."
                    print(f"\n💭 AI: {content}")
                elif isinstance(last_msg, ToolMessage):
                    print(f"\n🔧 Tool Result: {last_msg.content}")

    # 최종 상태
    final_state = graph.invoke(initial_state)

    if verbose:
        print(f"\n{'='*70}")
        print(f"✅ 최종 답변: {final_state.get('final_answer', 'N/A')}")
        print(f"📊 총 반복 횟수: {final_state.get('iteration', 0)}")
        print("=" * 70)

    return final_state.get("final_answer", "")


# =============================================================================
# 메인 실행
# =============================================================================


def main():
    print("=" * 70)
    print("ReAct 패턴 (Reasoning + Acting) 데모")
    print("=" * 70)

    # 테스트 질문들
    test_questions = [
        # 단순 계산
        "123 + 456의 결과에 2를 곱하면 얼마인가요?",
        # 정보 검색
        "LangGraph가 무엇인지 알려주세요.",
        # 복합 질문 (여러 도구 필요)
        "오늘 날짜와 서울 날씨를 알려주세요.",
        # 추론 + 계산
        "서울 인구가 950만이라면, 그 중 10%는 몇 명인가요?",
    ]

    print("\n실행할 질문을 선택하세요:")
    for i, q in enumerate(test_questions, 1):
        print(f"  {i}: {q[:50]}...")
    print("  5: 직접 입력")
    print("  a: 전체 실행")

    choice = input("\n선택 (기본값: 1): ").strip() or "1"

    if choice == "a":
        for question in test_questions:
            run_react_agent(question)
            print("\n" + "-" * 70 + "\n")
    elif choice == "5":
        question = input("질문을 입력하세요: ").strip()
        if question:
            run_react_agent(question)
    elif choice.isdigit() and 1 <= int(choice) <= len(test_questions):
        run_react_agent(test_questions[int(choice) - 1])
    else:
        print("잘못된 선택입니다.")


if __name__ == "__main__":
    main()
