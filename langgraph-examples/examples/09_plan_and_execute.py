"""
예제 9: Plan-and-Execute 패턴

Plan-and-Execute는 복잡한 작업을 처리하는 효과적인 패턴입니다:
1. Plan (계획): 작업을 분석하고 단계별 계획 수립
2. Execute (실행): 각 단계를 순차적으로 실행
3. Replan (재계획): 실행 결과에 따라 계획 수정 (필요시)

ReAct와의 차이점:
- ReAct: 한 번에 한 단계씩 생각 → 행동 → 관찰 반복
- Plan-and-Execute: 먼저 전체 계획을 수립한 후 순차 실행

장점:
- 복잡한 작업에서 더 체계적인 접근
- 전체 작업 흐름을 미리 파악 가능
- 진행 상황 추적이 용이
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
)
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

load_dotenv()

# =============================================================================
# 상태 정의
# =============================================================================


class PlanStep(BaseModel):
    """계획의 각 단계"""

    step_number: int = Field(description="단계 번호")
    description: str = Field(description="단계 설명")
    tool_to_use: str | None = Field(default=None, description="사용할 도구 (있는 경우)")
    status: str = Field(default="pending", description="상태: pending, in_progress, completed, failed")
    result: str = Field(default="", description="실행 결과")


class PlanExecuteState(TypedDict):
    """Plan-and-Execute 상태"""

    messages: Annotated[list[BaseMessage], add_messages]
    # 원본 작업
    task: str
    # 계획 (단계 목록)
    plan: list[PlanStep]
    # 현재 실행 중인 단계 인덱스
    current_step_index: int
    # 실행 결과 기록
    step_results: Annotated[list[str], operator.add]
    # 최종 응답
    final_response: str
    # 재계획 필요 여부
    needs_replan: bool
    # 재계획 횟수 (무한 루프 방지)
    replan_count: int


# =============================================================================
# LLM 및 도구 설정
# =============================================================================

llm = AzureChatOpenAI(
    azure_deployment=os.getenv("AZURE_DEPLOYMENT_NAME", "gpt-4o"),
    api_version=os.getenv("AZURE_API_VERSION", "2024-02-15-preview"),
    temperature=0,
)


# 도구 정의
@tool
def calculator(expression: str) -> str:
    """수학 계산을 수행합니다. 예: '2 + 3 * 4'"""
    try:
        allowed_chars = set("0123456789+-*/.() ")
        if all(c in allowed_chars for c in expression):
            result = eval(expression)
            return f"계산 결과: {expression} = {result}"
        else:
            return "오류: 허용되지 않은 문자가 포함되어 있습니다."
    except Exception as e:
        return f"계산 오류: {str(e)}"


@tool
def search_info(query: str) -> str:
    """정보를 검색합니다."""
    knowledge_base = {
        "python": "Python은 1991년 귀도 반 로섬이 만든 프로그래밍 언어입니다. 간결하고 읽기 쉬운 문법이 특징입니다.",
        "langgraph": "LangGraph는 LangChain 팀이 개발한 라이브러리로, 상태 기반 멀티 에이전트 워크플로우를 구축할 수 있습니다.",
        "langchain": "LangChain은 LLM 애플리케이션 개발을 위한 프레임워크입니다.",
        "ai": "인공지능(AI)은 기계가 인간의 지능을 모방하여 학습, 추론, 문제 해결을 수행하는 기술입니다.",
        "머신러닝": "머신러닝은 데이터로부터 패턴을 학습하여 예측하는 AI의 하위 분야입니다.",
        "서울": "서울은 대한민국의 수도로, 인구 약 950만 명의 대도시입니다.",
        "날씨": "현재 날씨: 맑음, 기온 18도, 습도 45%",
    }

    query_lower = query.lower()
    for key, value in knowledge_base.items():
        if key in query_lower:
            return f"[검색 결과] {value}"

    return f"[검색 결과] '{query}'에 대한 정보를 찾을 수 없습니다."


@tool
def write_text(content: str, style: str = "formal") -> str:
    """텍스트를 작성합니다. style: formal(공식), casual(캐주얼), technical(기술적)"""
    return f"[작성 완료] 스타일: {style}\n내용: {content[:200]}..."


@tool
def summarize(text: str) -> str:
    """텍스트를 요약합니다."""
    response = llm.invoke(
        [
            SystemMessage(content="다음 텍스트를 3줄 이내로 요약하세요."),
            HumanMessage(content=text),
        ]
    )
    return f"[요약] {response.content}"


@tool
def translate(text: str, target_language: str = "영어") -> str:
    """텍스트를 번역합니다."""
    response = llm.invoke(
        [
            SystemMessage(content=f"다음 텍스트를 {target_language}로 번역하세요. 번역만 출력하세요."),
            HumanMessage(content=text),
        ]
    )
    return f"[번역 - {target_language}] {response.content}"


# 도구 목록 및 설명
TOOLS = {
    "calculator": calculator,
    "search_info": search_info,
    "write_text": write_text,
    "summarize": summarize,
    "translate": translate,
}

TOOL_DESCRIPTIONS = """사용 가능한 도구:
- calculator: 수학 계산 (예: "2 + 3 * 4")
- search_info: 정보 검색
- write_text: 텍스트 작성 (style: formal/casual/technical)
- summarize: 텍스트 요약
- translate: 번역 (target_language 지정)
- none: 도구 없이 LLM으로 직접 처리"""


# =============================================================================
# 계획 생성을 위한 구조화된 출력
# =============================================================================


class Plan(BaseModel):
    """작업 계획"""

    steps: list[PlanStep] = Field(description="계획 단계 목록")


# =============================================================================
# 노드 정의
# =============================================================================


def planner_node(state: PlanExecuteState) -> dict:
    """
    Planner 노드: 작업을 분석하고 단계별 계획 수립
    """
    task = state.get("task", "")
    previous_results = state.get("step_results", [])
    replan_count = state.get("replan_count", 0)

    # 재계획인 경우 이전 결과 포함
    context = ""
    if previous_results:
        context = f"\n\n이전 실행 결과:\n" + "\n".join(previous_results)

    planning_prompt = f"""당신은 작업 계획을 수립하는 플래너입니다.

주어진 작업을 분석하고, 완료하기 위한 단계별 계획을 수립하세요.

{TOOL_DESCRIPTIONS}

작업: {task}
{context}

규칙:
1. 각 단계는 명확하고 실행 가능해야 합니다.
2. 필요한 경우 적절한 도구를 지정하세요.
3. 단계는 3-7개 사이로 유지하세요.
4. 각 단계는 이전 단계의 결과를 활용할 수 있습니다.

JSON 형식으로 계획을 출력하세요:
{{
    "steps": [
        {{"step_number": 1, "description": "단계 설명", "tool_to_use": "도구명 또는 none", "status": "pending", "result": ""}},
        ...
    ]
}}"""

    # 구조화된 출력을 위해 with_structured_output 사용
    planner_llm = llm.with_structured_output(Plan)

    try:
        plan = planner_llm.invoke(
            [
                SystemMessage(content="당신은 작업 계획 전문가입니다. 체계적이고 실행 가능한 계획을 수립합니다."),
                HumanMessage(content=planning_prompt),
            ]
        )

        plan_steps = plan.steps

    except Exception as e:
        # 구조화된 출력 실패 시 기본 계획
        plan_steps = [
            PlanStep(
                step_number=1,
                description=f"작업 '{task}' 직접 처리",
                tool_to_use="none",
                status="pending",
            )
        ]

    return {
        "plan": plan_steps,
        "current_step_index": 0,
        "needs_replan": False,
        "replan_count": replan_count,
        "messages": [
            AIMessage(content=f"[Planner] {len(plan_steps)}단계 계획 수립 완료")
        ],
    }


def executor_node(state: PlanExecuteState) -> dict:
    """
    Executor 노드: 현재 단계 실행
    """
    plan = state.get("plan", [])
    current_index = state.get("current_step_index", 0)
    previous_results = state.get("step_results", [])

    if current_index >= len(plan):
        return {
            "messages": [AIMessage(content="[Executor] 모든 단계 완료")],
        }

    current_step = plan[current_index]

    # 단계 상태 업데이트
    current_step.status = "in_progress"

    # 이전 결과 컨텍스트
    context = ""
    if previous_results:
        context = "\n이전 단계 결과:\n" + "\n".join(previous_results[-3:])  # 최근 3개만

    # 도구 실행 또는 LLM 직접 처리
    tool_name = current_step.tool_to_use

    try:
        if tool_name and tool_name != "none" and tool_name in TOOLS:
            # 도구 사용
            tool = TOOLS[tool_name]

            # LLM에게 도구 인자 추출 요청
            arg_prompt = f"""다음 단계를 실행하기 위한 도구 인자를 추출하세요.

단계: {current_step.description}
도구: {tool_name}
{context}

도구 인자만 간단히 출력하세요 (따옴표 없이)."""

            arg_response = llm.invoke([HumanMessage(content=arg_prompt)])
            tool_arg = arg_response.content.strip()

            # 도구 실행
            if tool_name == "calculator":
                result = tool.invoke({"expression": tool_arg})
            elif tool_name == "translate":
                # 번역 대상과 언어 파싱
                result = tool.invoke({"text": tool_arg, "target_language": "영어"})
            elif tool_name == "write_text":
                result = tool.invoke({"content": tool_arg, "style": "formal"})
            else:
                result = tool.invoke({"query" if tool_name == "search_info" else "text": tool_arg})

        else:
            # LLM 직접 처리
            exec_prompt = f"""다음 단계를 수행하세요.

단계: {current_step.description}
{context}

결과만 간결하게 출력하세요."""

            response = llm.invoke([HumanMessage(content=exec_prompt)])
            result = response.content

        # 성공
        current_step.status = "completed"
        current_step.result = str(result)
        step_result = f"[Step {current_step.step_number}] {current_step.description}\n결과: {result}"

    except Exception as e:
        # 실패
        current_step.status = "failed"
        current_step.result = f"오류: {str(e)}"
        step_result = f"[Step {current_step.step_number}] 실패: {str(e)}"

    # 계획 업데이트
    updated_plan = list(plan)
    updated_plan[current_index] = current_step

    return {
        "plan": updated_plan,
        "current_step_index": current_index + 1,
        "step_results": [step_result],
        "messages": [
            AIMessage(
                content=f"[Executor] Step {current_step.step_number} {'완료' if current_step.status == 'completed' else '실패'}"
            )
        ],
    }


def evaluator_node(state: PlanExecuteState) -> dict:
    """
    Evaluator 노드: 실행 결과 평가 및 재계획 필요 여부 판단
    """
    plan = state.get("plan", [])
    current_index = state.get("current_step_index", 0)
    step_results = state.get("step_results", [])
    replan_count = state.get("replan_count", 0)

    # 모든 단계 완료 확인
    all_completed = current_index >= len(plan)

    # 실패한 단계 확인
    failed_steps = [s for s in plan if s.status == "failed"]

    # 재계획 조건:
    # 1. 실패한 단계가 있고
    # 2. 재계획 횟수가 2회 미만
    needs_replan = len(failed_steps) > 0 and replan_count < 2 and all_completed

    if needs_replan:
        return {
            "needs_replan": True,
            "replan_count": replan_count + 1,
            "messages": [
                AIMessage(
                    content=f"[Evaluator] {len(failed_steps)}개 단계 실패. 재계획 필요."
                )
            ],
        }

    return {
        "needs_replan": False,
        "messages": [
            AIMessage(
                content=f"[Evaluator] 평가 완료. 완료: {current_index}/{len(plan)}"
            )
        ],
    }


def responder_node(state: PlanExecuteState) -> dict:
    """
    Responder 노드: 최종 응답 생성
    """
    task = state.get("task", "")
    plan = state.get("plan", [])
    step_results = state.get("step_results", [])

    # 실행 결과 요약
    results_summary = "\n".join(step_results)

    response_prompt = f"""다음 작업의 실행 결과를 바탕으로 최종 응답을 작성하세요.

원본 작업: {task}

실행 계획 및 결과:
{results_summary}

사용자에게 전달할 최종 응답을 작성하세요.
- 작업 결과를 명확하게 전달
- 불필요한 내부 과정은 생략
- 핵심 정보 위주로 간결하게"""

    response = llm.invoke(
        [
            SystemMessage(content="당신은 작업 결과를 사용자에게 전달하는 어시스턴트입니다."),
            HumanMessage(content=response_prompt),
        ]
    )

    return {
        "final_response": response.content,
        "messages": [AIMessage(content="[Responder] 최종 응답 생성 완료")],
    }


# =============================================================================
# 라우팅 함수
# =============================================================================


def route_after_executor(
    state: PlanExecuteState,
) -> Literal["executor", "evaluator"]:
    """실행 후 다음 단계 결정"""
    plan = state.get("plan", [])
    current_index = state.get("current_step_index", 0)

    # 아직 실행할 단계가 남아있으면 계속 실행
    if current_index < len(plan):
        return "executor"

    # 모든 단계 완료 -> 평가
    return "evaluator"


def route_after_evaluator(
    state: PlanExecuteState,
) -> Literal["planner", "responder"]:
    """평가 후 다음 단계 결정"""
    needs_replan = state.get("needs_replan", False)

    if needs_replan:
        return "planner"

    return "responder"


# =============================================================================
# 그래프 생성
# =============================================================================


def create_plan_execute_graph():
    """Plan-and-Execute 그래프 생성"""

    graph_builder = StateGraph(PlanExecuteState)

    # 노드 추가
    graph_builder.add_node("planner", planner_node)
    graph_builder.add_node("executor", executor_node)
    graph_builder.add_node("evaluator", evaluator_node)
    graph_builder.add_node("responder", responder_node)

    # 엣지 설정
    # 시작 -> 계획
    graph_builder.add_edge(START, "planner")

    # 계획 -> 실행
    graph_builder.add_edge("planner", "executor")

    # 실행 -> 조건부 (계속 실행 또는 평가)
    graph_builder.add_conditional_edges(
        "executor",
        route_after_executor,
        {
            "executor": "executor",
            "evaluator": "evaluator",
        },
    )

    # 평가 -> 조건부 (재계획 또는 응답)
    graph_builder.add_conditional_edges(
        "evaluator",
        route_after_evaluator,
        {
            "planner": "planner",
            "responder": "responder",
        },
    )

    # 응답 -> 종료
    graph_builder.add_edge("responder", END)

    return graph_builder.compile()


# =============================================================================
# 실행 함수
# =============================================================================


def run_plan_execute(task: str, verbose: bool = True) -> str:
    """Plan-and-Execute 에이전트 실행"""

    graph = create_plan_execute_graph()

    initial_state = {
        "messages": [HumanMessage(content=task)],
        "task": task,
        "plan": [],
        "current_step_index": 0,
        "step_results": [],
        "final_response": "",
        "needs_replan": False,
        "replan_count": 0,
    }

    if verbose:
        print(f"\n{'='*70}")
        print(f"작업: {task}")
        print("=" * 70)

    # 스트리밍 실행
    for event in graph.stream(initial_state, stream_mode="values"):
        if verbose:
            # 메시지 출력
            messages = event.get("messages", [])
            if messages:
                last_msg = messages[-1]
                if isinstance(last_msg, AIMessage) and last_msg.content:
                    print(f"\n{last_msg.content}")

            # 계획 출력 (계획 단계에서만)
            plan = event.get("plan", [])
            if plan and event.get("current_step_index", 0) == 0:
                print("\n📋 계획:")
                for step in plan:
                    tool_info = f" (도구: {step.tool_to_use})" if step.tool_to_use and step.tool_to_use != "none" else ""
                    print(f"   {step.step_number}. {step.description}{tool_info}")

            # 실행 결과 출력
            results = event.get("step_results", [])
            if results:
                for result in results[-1:]:  # 새로운 결과만
                    print(f"\n📌 {result}")

    # 최종 결과
    final_state = graph.invoke(initial_state)

    if verbose:
        print(f"\n{'='*70}")
        print("✅ 최종 응답:")
        print("-" * 70)
        print(final_state.get("final_response", "응답 없음"))
        print("=" * 70)

        # 통계
        plan = final_state.get("plan", [])
        completed = sum(1 for s in plan if s.status == "completed")
        failed = sum(1 for s in plan if s.status == "failed")
        print(f"\n📊 통계: 총 {len(plan)}단계 중 {completed}개 성공, {failed}개 실패")
        print(f"📊 재계획 횟수: {final_state.get('replan_count', 0)}")

    return final_state.get("final_response", "")


# =============================================================================
# 메인 실행
# =============================================================================


def main():
    print("=" * 70)
    print("Plan-and-Execute 패턴 데모")
    print("=" * 70)
    print("\n이 패턴은 복잡한 작업을 먼저 계획하고 순차적으로 실행합니다.")

    # 테스트 작업들
    test_tasks = [
        # 단순 작업
        "Python이 무엇인지 검색하고 간단히 요약해줘",
        # 계산 포함
        "서울 인구를 검색하고, 그 중 20%가 몇 명인지 계산해줘",
        # 복합 작업
        "LangGraph에 대해 검색하고, 그 내용을 영어로 번역해줘",
        # 분석 작업
        "AI와 머신러닝에 대해 각각 검색하고, 둘의 관계를 설명해줘",
    ]

    print("\n실행할 작업을 선택하세요:")
    for i, task in enumerate(test_tasks, 1):
        print(f"  {i}: {task[:50]}...")
    print("  5: 직접 입력")
    print("  a: 전체 실행")

    choice = input("\n선택 (기본값: 1): ").strip() or "1"

    if choice == "a":
        for task in test_tasks:
            run_plan_execute(task)
            print("\n" + "-" * 70 + "\n")
    elif choice == "5":
        task = input("작업을 입력하세요: ").strip()
        if task:
            run_plan_execute(task)
    elif choice.isdigit() and 1 <= int(choice) <= len(test_tasks):
        run_plan_execute(test_tasks[int(choice) - 1])
    else:
        print("잘못된 선택입니다.")


if __name__ == "__main__":
    main()
