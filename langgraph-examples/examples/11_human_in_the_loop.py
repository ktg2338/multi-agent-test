"""
예제 11: Human-in-the-Loop (HITL) 패턴

Human-in-the-Loop은 AI 워크플로우에서 사람의 개입을 허용하는 패턴입니다:
1. Interrupt: 특정 지점에서 실행을 중단하고 사람의 입력/승인 대기
2. Approve/Reject: 사람이 AI의 결정을 승인하거나 거부
3. Edit: 사람이 AI의 출력을 직접 수정
4. Resume: 사람의 개입 후 워크플로우 재개

활용 사례:
- 중요한 결정 전 사람의 승인 필요
- 민감한 작업 (이메일 발송, 결제 등) 확인
- AI 출력의 품질 검토
- 반자동화 워크플로우

LangGraph의 주요 기능:
- interrupt_before / interrupt_after: 노드 실행 전/후 중단
- NodeInterrupt: 노드 내부에서 중단 발생
- Command: 중단 후 상태 업데이트 및 재개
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
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt, Command

load_dotenv()

# =============================================================================
# 상태 정의
# =============================================================================


class HITLState(TypedDict):
    """Human-in-the-Loop 상태"""

    messages: Annotated[list[BaseMessage], add_messages]
    # 원본 요청
    task: str
    # AI가 생성한 초안
    draft: str
    # 사람의 피드백/수정
    human_feedback: str
    # 승인 상태
    approval_status: str  # "pending", "approved", "rejected", "edited"
    # 최종 결과
    final_result: str
    # 실행 단계
    current_stage: str


# =============================================================================
# LLM 설정
# =============================================================================

llm = AzureChatOpenAI(
    azure_deployment=os.getenv("AZURE_DEPLOYMENT_NAME", "gpt-4o"),
    api_version=os.getenv("AZURE_API_VERSION", "2024-02-15-preview"),
    temperature=0.7,
)


# =============================================================================
# 예제 1: 기본 Interrupt 패턴 (interrupt_before 사용)
# =============================================================================


class BasicInterruptState(TypedDict):
    """기본 Interrupt 상태"""

    messages: Annotated[list[BaseMessage], add_messages]
    task: str
    draft: str
    approved: bool
    final_result: str


def draft_generator(state: BasicInterruptState) -> dict:
    """초안 생성 노드"""
    task = state.get("task", "")

    response = llm.invoke(
        [
            SystemMessage(content="주어진 요청에 대한 초안을 작성하세요."),
            HumanMessage(content=task),
        ]
    )

    return {
        "draft": response.content,
        "messages": [AIMessage(content=f"[Draft] 초안 생성 완료")],
    }


def human_review(state: BasicInterruptState) -> dict:
    """
    사람 검토 노드 - interrupt_before로 이 노드 실행 전에 중단됨
    실제로는 이 노드가 실행되기 전에 사람이 상태를 확인하고 수정할 수 있음
    """
    # 이 노드에 도달하면 이미 사람이 승인한 것
    return {
        "approved": True,
        "messages": [AIMessage(content="[Review] 사람 검토 완료")],
    }


def finalizer(state: BasicInterruptState) -> dict:
    """최종 처리 노드"""
    draft = state.get("draft", "")
    approved = state.get("approved", False)

    if approved:
        return {
            "final_result": draft,
            "messages": [AIMessage(content="[Final] 승인된 결과 확정")],
        }
    else:
        return {
            "final_result": "작업이 승인되지 않았습니다.",
            "messages": [AIMessage(content="[Final] 미승인으로 종료")],
        }


def create_basic_interrupt_graph():
    """기본 Interrupt 그래프 (interrupt_before 사용)"""

    graph_builder = StateGraph(BasicInterruptState)

    graph_builder.add_node("draft_generator", draft_generator)
    graph_builder.add_node("human_review", human_review)
    graph_builder.add_node("finalizer", finalizer)

    graph_builder.add_edge(START, "draft_generator")
    graph_builder.add_edge("draft_generator", "human_review")
    graph_builder.add_edge("human_review", "finalizer")
    graph_builder.add_edge("finalizer", END)

    # 메모리 체크포인터 (상태 저장 필수)
    memory = MemorySaver()

    # human_review 노드 실행 전에 중단
    return graph_builder.compile(
        checkpointer=memory,
        interrupt_before=["human_review"],
    )


# =============================================================================
# 예제 2: NodeInterrupt를 사용한 동적 중단
# =============================================================================


class DynamicInterruptState(TypedDict):
    """동적 Interrupt 상태"""

    messages: Annotated[list[BaseMessage], add_messages]
    task: str
    draft: str
    risk_level: str  # "low", "medium", "high"
    human_decision: str
    final_result: str


def task_analyzer(state: DynamicInterruptState) -> dict:
    """작업 분석 및 위험도 평가"""
    task = state.get("task", "")

    # 위험도 평가 (시뮬레이션)
    high_risk_keywords = ["삭제", "결제", "전송", "발송", "취소", "변경"]
    medium_risk_keywords = ["수정", "업데이트", "편집"]

    task_lower = task.lower()

    if any(keyword in task_lower for keyword in high_risk_keywords):
        risk_level = "high"
    elif any(keyword in task_lower for keyword in medium_risk_keywords):
        risk_level = "medium"
    else:
        risk_level = "low"

    return {
        "risk_level": risk_level,
        "messages": [AIMessage(content=f"[Analyzer] 위험도: {risk_level}")],
    }


def draft_with_interrupt(state: DynamicInterruptState) -> dict:
    """초안 생성 + 조건부 중단"""
    task = state.get("task", "")
    risk_level = state.get("risk_level", "low")

    # 초안 생성
    response = llm.invoke(
        [
            SystemMessage(content="주어진 요청에 대한 초안을 작성하세요."),
            HumanMessage(content=task),
        ]
    )

    draft = response.content

    # 위험도가 높으면 중단하여 사람의 승인 요청
    if risk_level == "high":
        # interrupt()를 사용하여 동적으로 중단
        human_decision = interrupt(
            {
                "message": "⚠️ 고위험 작업입니다. 계속 진행하시겠습니까?",
                "draft": draft,
                "options": ["승인", "거부", "수정"],
            }
        )
        return {
            "draft": draft,
            "human_decision": human_decision,
            "messages": [AIMessage(content=f"[Draft] 사람의 결정: {human_decision}")],
        }

    elif risk_level == "medium":
        # 중간 위험도는 알림만
        human_decision = interrupt(
            {
                "message": "ℹ️ 중간 위험도 작업입니다. 확인해주세요.",
                "draft": draft,
                "options": ["확인", "취소"],
            }
        )
        return {
            "draft": draft,
            "human_decision": human_decision,
            "messages": [AIMessage(content=f"[Draft] 사람의 결정: {human_decision}")],
        }

    # 낮은 위험도는 자동 진행
    return {
        "draft": draft,
        "human_decision": "auto_approved",
        "messages": [AIMessage(content="[Draft] 자동 승인 (저위험)")],
    }


def execute_task(state: DynamicInterruptState) -> dict:
    """작업 실행"""
    draft = state.get("draft", "")
    human_decision = state.get("human_decision", "")

    if human_decision in ["승인", "확인", "auto_approved"]:
        return {
            "final_result": f"✅ 실행 완료:\n{draft}",
            "messages": [AIMessage(content="[Execute] 작업 실행 완료")],
        }
    elif human_decision == "수정":
        # 수정된 내용으로 실행 (실제로는 수정된 draft를 받아야 함)
        return {
            "final_result": f"✅ 수정 후 실행 완료:\n{draft}",
            "messages": [AIMessage(content="[Execute] 수정된 작업 실행 완료")],
        }
    else:
        return {
            "final_result": "❌ 작업이 거부되었습니다.",
            "messages": [AIMessage(content="[Execute] 작업 거부됨")],
        }


def create_dynamic_interrupt_graph():
    """동적 Interrupt 그래프"""

    graph_builder = StateGraph(DynamicInterruptState)

    graph_builder.add_node("analyzer", task_analyzer)
    graph_builder.add_node("drafter", draft_with_interrupt)
    graph_builder.add_node("executor", execute_task)

    graph_builder.add_edge(START, "analyzer")
    graph_builder.add_edge("analyzer", "drafter")
    graph_builder.add_edge("drafter", "executor")
    graph_builder.add_edge("executor", END)

    memory = MemorySaver()
    return graph_builder.compile(checkpointer=memory)


# =============================================================================
# 예제 3: 승인/거부/수정 워크플로우
# =============================================================================


class ApprovalWorkflowState(TypedDict):
    """승인 워크플로우 상태"""

    messages: Annotated[list[BaseMessage], add_messages]
    task: str
    draft: str
    review_comments: str
    revision_count: int
    status: str  # "drafting", "reviewing", "approved", "rejected"
    final_result: str


def create_draft(state: ApprovalWorkflowState) -> dict:
    """초안 생성"""
    task = state.get("task", "")
    review_comments = state.get("review_comments", "")
    revision_count = state.get("revision_count", 0)

    if review_comments:
        # 피드백 반영하여 수정
        prompt = f"""원본 요청: {task}

이전 피드백: {review_comments}

피드백을 반영하여 개선된 버전을 작성하세요."""
    else:
        prompt = task

    response = llm.invoke(
        [
            SystemMessage(content="요청에 대한 초안을 작성하세요."),
            HumanMessage(content=prompt),
        ]
    )

    return {
        "draft": response.content,
        "status": "reviewing",
        "revision_count": revision_count + 1,
        "messages": [
            AIMessage(content=f"[Draft] 버전 {revision_count + 1} 생성 완료")
        ],
    }


def await_review(state: ApprovalWorkflowState) -> dict:
    """
    사람의 검토 대기
    interrupt()를 사용하여 사람의 입력 대기
    """
    draft = state.get("draft", "")
    revision_count = state.get("revision_count", 0)

    # 사람의 검토 결과 대기
    review_result = interrupt(
        {
            "message": f"📋 검토 요청 (버전 {revision_count})",
            "draft": draft,
            "instruction": "다음 중 하나를 선택하세요:",
            "options": {
                "approve": "승인 - 이대로 진행",
                "reject": "거부 - 작업 취소",
                "revise": "수정 요청 - 피드백과 함께 재작성 요청",
            },
        }
    )

    # review_result는 {"decision": "approve/reject/revise", "comments": "..."} 형태로 예상
    if isinstance(review_result, dict):
        decision = review_result.get("decision", "reject")
        comments = review_result.get("comments", "")
    else:
        decision = str(review_result)
        comments = ""

    if decision == "approve":
        return {
            "status": "approved",
            "messages": [AIMessage(content="[Review] ✅ 승인됨")],
        }
    elif decision == "revise":
        return {
            "status": "drafting",
            "review_comments": comments,
            "messages": [AIMessage(content=f"[Review] 🔄 수정 요청: {comments}")],
        }
    else:
        return {
            "status": "rejected",
            "messages": [AIMessage(content="[Review] ❌ 거부됨")],
        }


def finalize_result(state: ApprovalWorkflowState) -> dict:
    """결과 확정"""
    status = state.get("status", "")
    draft = state.get("draft", "")

    if status == "approved":
        return {
            "final_result": f"✅ 승인된 결과:\n\n{draft}",
            "messages": [AIMessage(content="[Final] 작업 완료")],
        }
    else:
        return {
            "final_result": "❌ 작업이 거부되었습니다.",
            "messages": [AIMessage(content="[Final] 작업 거부됨")],
        }


def route_after_review(state: ApprovalWorkflowState) -> Literal["create_draft", "finalize"]:
    """검토 후 라우팅"""
    status = state.get("status", "")
    revision_count = state.get("revision_count", 0)

    # 수정 요청이고 아직 3회 미만이면 다시 초안 작성
    if status == "drafting" and revision_count < 3:
        return "create_draft"

    return "finalize"


def create_approval_workflow_graph():
    """승인 워크플로우 그래프"""

    graph_builder = StateGraph(ApprovalWorkflowState)

    graph_builder.add_node("create_draft", create_draft)
    graph_builder.add_node("await_review", await_review)
    graph_builder.add_node("finalize", finalize_result)

    graph_builder.add_edge(START, "create_draft")
    graph_builder.add_edge("create_draft", "await_review")

    graph_builder.add_conditional_edges(
        "await_review",
        route_after_review,
        {
            "create_draft": "create_draft",
            "finalize": "finalize",
        },
    )

    graph_builder.add_edge("finalize", END)

    memory = MemorySaver()
    return graph_builder.compile(checkpointer=memory)


# =============================================================================
# 예제 4: Command를 사용한 상태 업데이트
# =============================================================================


class CommandDemoState(TypedDict):
    """Command 데모 상태"""

    messages: Annotated[list[BaseMessage], add_messages]
    value: int
    human_override: int | None


def increment_value(state: CommandDemoState) -> dict:
    """값 증가"""
    current = state.get("value", 0)
    return {
        "value": current + 1,
        "messages": [AIMessage(content=f"[Increment] 값: {current} -> {current + 1}")],
    }


def check_value(state: CommandDemoState) -> dict:
    """값 확인 및 사람 개입 요청"""
    value = state.get("value", 0)

    # 값이 5 이상이면 사람에게 확인 요청
    if value >= 5:
        result = interrupt(
            {
                "message": f"현재 값: {value}. 계속하시겠습니까?",
                "options": ["계속", "값 수정", "중단"],
            }
        )

        if isinstance(result, dict):
            decision = result.get("decision", "중단")
            new_value = result.get("new_value")
        else:
            decision = str(result)
            new_value = None

        if decision == "값 수정" and new_value is not None:
            return {
                "value": new_value,
                "human_override": new_value,
                "messages": [AIMessage(content=f"[Check] 값 수정됨: {new_value}")],
            }
        elif decision == "중단":
            return {
                "messages": [AIMessage(content="[Check] 중단됨")],
            }

    return {
        "messages": [AIMessage(content=f"[Check] 값 확인: {value}")],
    }


def create_command_demo_graph():
    """Command 데모 그래프"""

    graph_builder = StateGraph(CommandDemoState)

    graph_builder.add_node("increment", increment_value)
    graph_builder.add_node("check", check_value)

    graph_builder.add_edge(START, "increment")
    graph_builder.add_edge("increment", "check")
    graph_builder.add_edge("check", END)

    memory = MemorySaver()
    return graph_builder.compile(checkpointer=memory)


# =============================================================================
# 실행 함수들
# =============================================================================


def demo_basic_interrupt():
    """기본 Interrupt 데모"""
    print("\n" + "=" * 70)
    print("데모 1: 기본 Interrupt (interrupt_before)")
    print("=" * 70)

    graph = create_basic_interrupt_graph()
    config = {"configurable": {"thread_id": "basic-interrupt-1"}}

    initial_state = {
        "messages": [],
        "task": "회사 신년 인사 이메일을 작성해주세요.",
        "draft": "",
        "approved": False,
        "final_result": "",
    }

    print(f"\n📝 작업: {initial_state['task']}")
    print("-" * 70)

    # 첫 번째 실행 (human_review 전에 중단됨)
    print("\n[1단계] 초안 생성 중...")
    for event in graph.stream(initial_state, config, stream_mode="values"):
        messages = event.get("messages", [])
        if messages:
            print(f"  {messages[-1].content}")

        if event.get("draft"):
            print(f"\n📄 생성된 초안:\n{event['draft'][:300]}...")

    # 현재 상태 확인
    state = graph.get_state(config)
    print(f"\n⏸️  중단됨 - 다음 노드: {state.next}")

    # 사람의 입력 시뮬레이션
    print("\n👤 [사람] 초안을 검토하고 승인합니다...")

    # 상태 업데이트 후 재개
    graph.update_state(config, {"approved": True})

    print("\n[2단계] 워크플로우 재개...")
    for event in graph.stream(None, config, stream_mode="values"):
        messages = event.get("messages", [])
        if messages:
            print(f"  {messages[-1].content}")

    # 최종 결과
    final_state = graph.get_state(config)
    print(f"\n✅ 최종 결과: {final_state.values.get('final_result', '')[:200]}...")


def demo_dynamic_interrupt():
    """동적 Interrupt 데모"""
    print("\n" + "=" * 70)
    print("데모 2: 동적 Interrupt (NodeInterrupt)")
    print("=" * 70)

    graph = create_dynamic_interrupt_graph()

    # 테스트 케이스들
    test_cases = [
        ("저위험", "오늘의 날씨에 대한 짧은 글을 작성해주세요."),
        ("중위험", "프로필 정보를 수정해주세요."),
        ("고위험", "모든 데이터를 삭제하고 초기화해주세요."),
    ]

    for risk_label, task in test_cases:
        print(f"\n--- {risk_label} 작업 테스트 ---")
        print(f"📝 작업: {task}")

        config = {"configurable": {"thread_id": f"dynamic-{risk_label}"}}

        initial_state = {
            "messages": [],
            "task": task,
            "draft": "",
            "risk_level": "",
            "human_decision": "",
            "final_result": "",
        }

        # 첫 번째 실행
        for event in graph.stream(initial_state, config, stream_mode="values"):
            messages = event.get("messages", [])
            if messages:
                print(f"  {messages[-1].content}")

            if event.get("final_result"):
                print(f"\n  결과: {event['final_result'][:100]}...")

        # 중단 여부 확인
        state = graph.get_state(config)
        if state.next:
            print(f"\n  ⏸️  중단됨 - 사람의 입력 필요")

            # 사람의 결정 시뮬레이션
            if "고위험" in risk_label:
                print("  👤 [사람] '거부' 선택")
                human_decision = "거부"
            else:
                print("  👤 [사람] '확인' 선택")
                human_decision = "확인"

            # Command를 사용하여 재개
            for event in graph.stream(
                Command(resume=human_decision), config, stream_mode="values"
            ):
                messages = event.get("messages", [])
                if messages:
                    print(f"  {messages[-1].content}")

                if event.get("final_result"):
                    print(f"\n  결과: {event['final_result'][:100]}...")


def demo_approval_workflow():
    """승인 워크플로우 데모"""
    print("\n" + "=" * 70)
    print("데모 3: 승인/거부/수정 워크플로우")
    print("=" * 70)

    graph = create_approval_workflow_graph()
    config = {"configurable": {"thread_id": "approval-workflow-1"}}

    initial_state = {
        "messages": [],
        "task": "프로젝트 제안서 초안을 작성해주세요. 주제: AI 기반 고객 서비스 자동화",
        "draft": "",
        "review_comments": "",
        "revision_count": 0,
        "status": "drafting",
        "final_result": "",
    }

    print(f"\n📝 작업: {initial_state['task']}")
    print("-" * 70)

    # 시뮬레이션된 검토 시나리오
    review_decisions = [
        {"decision": "revise", "comments": "좀 더 구체적인 비용 분석을 추가해주세요."},
        {"decision": "revise", "comments": "기대 효과 섹션을 보강해주세요."},
        {"decision": "approve", "comments": ""},
    ]

    decision_index = 0
    is_first_run = True
    last_revision_count = 0

    while True:
        # 실행 입력 결정
        if is_first_run:
            stream_input = initial_state
            is_first_run = False
        else:
            # 시뮬레이션된 검토 결정 사용
            if decision_index < len(review_decisions):
                decision = review_decisions[decision_index]
                print(f"\n👤 [검토자] {decision['decision'].upper()}")
                if decision["comments"]:
                    print(f"   코멘트: {decision['comments']}")
                decision_index += 1
                stream_input = Command(resume=decision)
            else:
                print("\n❌ 최대 검토 횟수 초과")
                break

        for update in graph.stream(stream_input, config, stream_mode="updates"):
            # updates 모드: {노드이름: 노드출력} 형태의 dict
            for _, node_output in update.items():
                if not isinstance(node_output, dict):
                    continue

                messages = node_output.get("messages", [])
                if messages:
                    print(f"\n  {messages[-1].content}")

                # 초안이 생성되고 reviewing 상태일 때만 출력 (중복 방지)
                revision_count = node_output.get("revision_count", 0)
                if (
                    node_output.get("draft")
                    and node_output.get("status") == "reviewing"
                    and revision_count > last_revision_count
                ):
                    print(f"\n📄 초안 (버전 {revision_count}):")
                    print(f"  {node_output['draft'][:200]}...")
                    last_revision_count = revision_count

                if node_output.get("final_result"):
                    print(f"\n✅ 최종 결과:\n{node_output['final_result'][:300]}...")
                    return

        # 그래프가 중단되었는지 확인
        state = graph.get_state(config)
        if not state.next:
            break


def demo_interactive():
    """실제 사용자 입력을 받는 인터랙티브 데모"""
    print("\n" + "=" * 70)
    print("데모 4: 인터랙티브 Human-in-the-Loop")
    print("=" * 70)

    graph = create_approval_workflow_graph()
    config = {"configurable": {"thread_id": "interactive-demo"}}

    task = input("\n📝 작업을 입력하세요: ").strip()
    if not task:
        task = "간단한 자기소개서를 작성해주세요."

    initial_state = {
        "messages": [],
        "task": task,
        "draft": "",
        "review_comments": "",
        "revision_count": 0,
        "status": "drafting",
        "final_result": "",
    }

    print(f"\n작업 시작: {task}")
    print("-" * 70)

    is_first_run = True

    while True:
        # 실행 (첫 실행은 initial_state, 이후는 Command로 재개)
        if is_first_run:
            stream_input = initial_state
            is_first_run = False
        else:
            # 사용자 입력 받기
            print("\n" + "-" * 50)
            print("👤 검토가 필요합니다.")
            print("  1: 승인 (approve)")
            print("  2: 수정 요청 (revise)")
            print("  3: 거부 (reject)")

            choice = input("\n선택 (1/2/3): ").strip()

            if choice == "1":
                review_result = {"decision": "approve", "comments": ""}
            elif choice == "2":
                comments = input("수정 요청 사항: ").strip()
                review_result = {"decision": "revise", "comments": comments}
            else:
                review_result = {"decision": "reject", "comments": ""}

            # Command를 사용하여 interrupt에 응답하고 재개
            stream_input = Command(resume=review_result)

        for event in graph.stream(stream_input, config, stream_mode="values"):
            messages = event.get("messages", [])
            if messages:
                print(f"\n{messages[-1].content}")

            if event.get("draft") and event.get("status") == "reviewing":
                print(f"\n{'='*50}")
                print(f"📄 초안 (버전 {event.get('revision_count', 1)}):")
                print("-" * 50)
                print(event["draft"])
                print("=" * 50)

            if event.get("final_result"):
                print(f"\n✅ 완료!\n{event['final_result']}")
                return

        # 그래프가 중단되었는지 확인
        state = graph.get_state(config)
        if not state.next:
            # 다음 노드가 없으면 완료
            break


# =============================================================================
# 메인 실행
# =============================================================================


def main():
    print("=" * 70)
    print("Human-in-the-Loop (HITL) 패턴 데모")
    print("=" * 70)
    print("\nAI 워크플로우에서 사람의 개입을 허용하는 패턴입니다.")

    demos = {
        "1": ("기본 Interrupt (interrupt_before)", demo_basic_interrupt),
        "2": ("동적 Interrupt (NodeInterrupt)", demo_dynamic_interrupt),
        "3": ("승인 워크플로우", demo_approval_workflow),
        "4": ("인터랙티브 데모 (실제 입력)", demo_interactive),
        "a": ("전체 실행 (4번 제외)", None),
    }

    print("\n실행할 데모를 선택하세요:")
    for key, (name, _) in demos.items():
        print(f"  {key}: {name}")

    choice = input("\n선택 (기본값: 1): ").strip() or "1"

    if choice == "a":
        demo_basic_interrupt()
        demo_dynamic_interrupt()
        demo_approval_workflow()
    elif choice in demos and demos[choice][1]:
        demos[choice][1]()
    else:
        print("잘못된 선택입니다.")


if __name__ == "__main__":
    main()
