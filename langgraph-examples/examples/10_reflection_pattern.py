"""
예제 10: Reflection / Self-Critique 패턴

Reflection 패턴은 LLM이 자신의 출력을 스스로 평가하고 개선하는 패턴입니다:
1. Generate (생성): 초기 응답 생성
2. Reflect (반성): 자신의 출력을 비판적으로 평가
3. Revise (수정): 피드백을 바탕으로 개선
4. (품질이 충분할 때까지 2-3 반복)

활용 사례:
- 코드 작성 후 버그/개선점 검토
- 글쓰기 품질 향상
- 논리적 오류 검출
- 답변의 정확성/완전성 검증

장점:
- 단일 생성보다 높은 품질의 출력
- 자동화된 품질 관리
- 다양한 관점에서의 검토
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
from pydantic import BaseModel, Field

load_dotenv()

# =============================================================================
# 상태 정의
# =============================================================================


class Critique(BaseModel):
    """반성/비평 결과"""

    strengths: list[str] = Field(description="잘된 점")
    weaknesses: list[str] = Field(description="개선이 필요한 점")
    suggestions: list[str] = Field(description="구체적인 개선 제안")
    score: int = Field(description="품질 점수 (1-10)", ge=1, le=10)
    is_sufficient: bool = Field(description="충분한 품질인지 여부")


class ReflectionState(TypedDict):
    """Reflection 패턴 상태"""

    messages: Annotated[list[BaseMessage], add_messages]
    # 원본 요청
    task: str
    # 작업 유형 (code, writing, analysis, general)
    task_type: str
    # 현재 응답
    current_response: str
    # 반성/비평 내역
    critiques: Annotated[list[str], operator.add]
    # 수정 이력
    revision_history: Annotated[list[str], operator.add]
    # 현재 반복 횟수
    iteration: int
    # 최대 반복 횟수
    max_iterations: int
    # 최종 응답
    final_response: str
    # 최종 점수
    final_score: int


# =============================================================================
# LLM 설정
# =============================================================================

llm = AzureChatOpenAI(
    azure_deployment=os.getenv("AZURE_DEPLOYMENT_NAME", "gpt-4o"),
    api_version=os.getenv("AZURE_API_VERSION", "2024-02-15-preview"),
    temperature=0.7,
)

# 비평용 LLM (더 엄격하게)
critic_llm = AzureChatOpenAI(
    azure_deployment=os.getenv("AZURE_DEPLOYMENT_NAME", "gpt-4o"),
    api_version=os.getenv("AZURE_API_VERSION", "2024-02-15-preview"),
    temperature=0.3,
)


# =============================================================================
# 작업 유형별 프롬프트
# =============================================================================

TASK_TYPE_PROMPTS = {
    "code": {
        "generate": """당신은 전문 프로그래머입니다.
주어진 요청에 대해 깔끔하고 효율적인 코드를 작성하세요.
- 명확한 변수명과 함수명 사용
- 적절한 주석 추가
- 에러 처리 포함
- 모범 사례(best practices) 준수""",
        "reflect": """당신은 시니어 코드 리뷰어입니다.
다음 관점에서 코드를 엄격하게 평가하세요:
1. 정확성: 요구사항을 올바르게 구현했는가?
2. 효율성: 시간/공간 복잡도가 적절한가?
3. 가독성: 코드가 이해하기 쉬운가?
4. 견고성: 에러 처리와 엣지 케이스를 고려했는가?
5. 모범 사례: 언어/프레임워크의 관례를 따르는가?""",
        "revise": """이전 코드와 피드백을 바탕으로 개선된 버전을 작성하세요.
피드백에서 지적된 모든 문제를 해결하세요.""",
    },
    "writing": {
        "generate": """당신은 전문 작가입니다.
주어진 주제에 대해 명확하고 설득력 있는 글을 작성하세요.
- 논리적인 구조
- 풍부한 표현
- 독자를 고려한 톤""",
        "reflect": """당신은 편집자입니다.
다음 관점에서 글을 평가하세요:
1. 명확성: 메시지가 분명한가?
2. 구조: 논리적 흐름이 있는가?
3. 문체: 적절한 톤과 표현을 사용했는가?
4. 완전성: 주제를 충분히 다루었는가?
5. 독창성: 흥미롭고 참신한가?""",
        "revise": """피드백을 반영하여 글을 개선하세요.
문체와 구조를 다듬고, 부족한 부분을 보완하세요.""",
    },
    "analysis": {
        "generate": """당신은 분석 전문가입니다.
주어진 주제를 체계적으로 분석하세요.
- 다양한 관점 고려
- 데이터/근거 기반
- 명확한 결론 도출""",
        "reflect": """당신은 비평적 검토자입니다.
다음 관점에서 분석을 평가하세요:
1. 논리성: 추론 과정이 타당한가?
2. 근거: 주장을 뒷받침하는 증거가 있는가?
3. 균형: 다양한 관점을 고려했는가?
4. 깊이: 충분히 심층적인 분석인가?
5. 실용성: 유용한 인사이트를 제공하는가?""",
        "revise": """피드백을 바탕으로 분석을 개선하세요.
논리적 허점을 보완하고 근거를 강화하세요.""",
    },
    "general": {
        "generate": """주어진 요청에 대해 최선의 응답을 작성하세요.
- 정확하고 도움이 되는 정보 제공
- 명확한 설명
- 필요시 예시 포함""",
        "reflect": """다음 관점에서 응답을 평가하세요:
1. 정확성: 정보가 정확한가?
2. 완전성: 질문에 충분히 답했는가?
3. 명확성: 이해하기 쉬운가?
4. 유용성: 실제로 도움이 되는가?
5. 적절성: 톤과 길이가 적절한가?""",
        "revise": """피드백을 반영하여 응답을 개선하세요.""",
    },
}


# =============================================================================
# 노드 정의
# =============================================================================


def task_classifier_node(state: ReflectionState) -> dict:
    """작업 유형 분류 노드"""
    task = state.get("task", "")

    classification_prompt = f"""다음 작업의 유형을 분류하세요.

작업: {task}

유형 (하나만 선택):
- code: 코드 작성, 프로그래밍 관련
- writing: 글쓰기, 에세이, 이메일 등
- analysis: 분석, 비교, 평가
- general: 그 외 일반적인 질문/요청

유형만 출력하세요 (예: code)"""

    response = llm.invoke([HumanMessage(content=classification_prompt)])
    task_type = response.content.strip().lower()

    # 유효한 유형인지 확인
    if task_type not in TASK_TYPE_PROMPTS:
        task_type = "general"

    return {
        "task_type": task_type,
        "messages": [AIMessage(content=f"[Classifier] 작업 유형: {task_type}")],
    }


def generator_node(state: ReflectionState) -> dict:
    """
    Generator 노드: 초기 응답 또는 수정된 응답 생성
    """
    task = state.get("task", "")
    task_type = state.get("task_type", "general")
    iteration = state.get("iteration", 0)
    critiques = state.get("critiques", [])

    prompts = TASK_TYPE_PROMPTS[task_type]

    if iteration == 0:
        # 초기 생성
        system_prompt = prompts["generate"]
        user_prompt = task
    else:
        # 수정 생성 (이전 피드백 반영)
        system_prompt = prompts["revise"]
        previous_response = state.get("current_response", "")
        last_critique = critiques[-1] if critiques else "없음"

        user_prompt = f"""원본 요청: {task}

이전 응답:
{previous_response}

피드백:
{last_critique}

위 피드백을 반영하여 개선된 버전을 작성하세요."""

    response = llm.invoke(
        [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]
    )

    return {
        "current_response": response.content,
        "revision_history": [f"[v{iteration + 1}] {response.content[:200]}..."],
        "messages": [
            AIMessage(content=f"[Generator] 버전 {iteration + 1} 생성 완료")
        ],
    }


def reflector_node(state: ReflectionState) -> dict:
    """
    Reflector 노드: 현재 응답을 비판적으로 평가
    """
    task = state.get("task", "")
    task_type = state.get("task_type", "general")
    current_response = state.get("current_response", "")
    iteration = state.get("iteration", 0)

    prompts = TASK_TYPE_PROMPTS[task_type]

    reflection_prompt = f"""원본 요청: {task}

현재 응답:
{current_response}

위 응답을 다음 형식으로 평가하세요:

## 잘된 점
- (구체적인 장점들)

## 개선이 필요한 점
- (구체적인 문제점들)

## 개선 제안
- (실행 가능한 구체적 제안들)

## 품질 점수
(1-10 사이 점수와 이유)

## 판정
(7점 이상이면 "충분함", 미만이면 "개선 필요")"""

    # 구조화된 출력 시도
    try:
        critic_with_structure = critic_llm.with_structured_output(Critique)
        critique = critic_with_structure.invoke(
            [
                SystemMessage(content=prompts["reflect"]),
                HumanMessage(content=reflection_prompt),
            ]
        )

        critique_text = f"""## 잘된 점
{chr(10).join(f"- {s}" for s in critique.strengths)}

## 개선이 필요한 점
{chr(10).join(f"- {w}" for w in critique.weaknesses)}

## 개선 제안
{chr(10).join(f"- {s}" for s in critique.suggestions)}

## 품질 점수: {critique.score}/10

## 판정: {"충분함" if critique.is_sufficient else "개선 필요"}"""

        is_sufficient = critique.is_sufficient
        score = critique.score

    except Exception:
        # 구조화 실패 시 일반 응답 사용
        response = critic_llm.invoke(
            [
                SystemMessage(content=prompts["reflect"]),
                HumanMessage(content=reflection_prompt),
            ]
        )
        critique_text = response.content

        # 점수 추출 시도
        import re

        score_match = re.search(r"(\d+)\s*/\s*10", critique_text)
        score = int(score_match.group(1)) if score_match else 5
        is_sufficient = score >= 7

    return {
        "critiques": [f"[Iteration {iteration + 1}]\n{critique_text}"],
        "iteration": iteration + 1,
        "final_score": score,
        "messages": [
            AIMessage(
                content=f"[Reflector] 평가 완료 - 점수: {score}/10, {'충분' if is_sufficient else '개선 필요'}"
            )
        ],
    }


def should_continue(state: ReflectionState) -> Literal["generator", "finalizer"]:
    """계속 반복할지 결정"""
    iteration = state.get("iteration", 0)
    max_iterations = state.get("max_iterations", 3)
    final_score = state.get("final_score", 0)

    # 종료 조건:
    # 1. 충분한 품질 (7점 이상)
    # 2. 최대 반복 횟수 도달
    if final_score >= 7 or iteration >= max_iterations:
        return "finalizer"

    return "generator"


def finalizer_node(state: ReflectionState) -> dict:
    """
    Finalizer 노드: 최종 응답 정리
    """
    current_response = state.get("current_response", "")
    iteration = state.get("iteration", 0)
    final_score = state.get("final_score", 0)

    # 최종 정리 (선택적으로 마지막 다듬기)
    if final_score < 7:
        # 점수가 낮으면 간단한 개선 시도
        polish_prompt = f"""다음 응답을 간결하게 다듬어 주세요.
큰 변경 없이 문체와 명확성만 개선하세요.

{current_response}"""

        response = llm.invoke([HumanMessage(content=polish_prompt)])
        final_response = response.content
    else:
        final_response = current_response

    return {
        "final_response": final_response,
        "messages": [
            AIMessage(
                content=f"[Finalizer] 완료 - {iteration}회 반복, 최종 점수: {final_score}/10"
            )
        ],
    }


# =============================================================================
# 그래프 생성
# =============================================================================


def create_reflection_graph():
    """Reflection 패턴 그래프 생성"""

    graph_builder = StateGraph(ReflectionState)

    # 노드 추가
    graph_builder.add_node("classifier", task_classifier_node)
    graph_builder.add_node("generator", generator_node)
    graph_builder.add_node("reflector", reflector_node)
    graph_builder.add_node("finalizer", finalizer_node)

    # 엣지 설정
    # 시작 -> 분류
    graph_builder.add_edge(START, "classifier")

    # 분류 -> 생성
    graph_builder.add_edge("classifier", "generator")

    # 생성 -> 반성
    graph_builder.add_edge("generator", "reflector")

    # 반성 -> 조건부 (계속 또는 종료)
    graph_builder.add_conditional_edges(
        "reflector",
        should_continue,
        {
            "generator": "generator",
            "finalizer": "finalizer",
        },
    )

    # 최종 -> 종료
    graph_builder.add_edge("finalizer", END)

    return graph_builder.compile()


# =============================================================================
# 실행 함수
# =============================================================================


def run_reflection(task: str, max_iterations: int = 3, verbose: bool = True) -> str:
    """Reflection 에이전트 실행"""

    graph = create_reflection_graph()

    initial_state = {
        "messages": [HumanMessage(content=task)],
        "task": task,
        "task_type": "general",
        "current_response": "",
        "critiques": [],
        "revision_history": [],
        "iteration": 0,
        "max_iterations": max_iterations,
        "final_response": "",
        "final_score": 0,
    }

    if verbose:
        print(f"\n{'='*70}")
        print(f"작업: {task}")
        print(f"최대 반복: {max_iterations}회")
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

            # 비평 출력
            critiques = event.get("critiques", [])
            if critiques and len(critiques) > 0:
                print(f"\n📝 비평:\n{critiques[-1][:500]}...")

    # 최종 결과
    final_state = graph.invoke(initial_state)

    if verbose:
        print(f"\n{'='*70}")
        print("✅ 최종 응답:")
        print("-" * 70)
        print(final_state.get("final_response", "응답 없음"))
        print("=" * 70)

        # 통계
        print(f"\n📊 통계:")
        print(f"   - 작업 유형: {final_state.get('task_type', 'unknown')}")
        print(f"   - 반복 횟수: {final_state.get('iteration', 0)}")
        print(f"   - 최종 점수: {final_state.get('final_score', 0)}/10")

        # 개선 이력
        history = final_state.get("revision_history", [])
        if len(history) > 1:
            print(f"   - 버전 수: {len(history)}")

    return final_state.get("final_response", "")


# =============================================================================
# 특화된 Reflection 함수들
# =============================================================================


def reflect_on_code(code_request: str, max_iterations: int = 3) -> str:
    """코드 작성 + Reflection"""
    print("\n🔧 코드 Reflection 모드")
    return run_reflection(code_request, max_iterations)


def reflect_on_writing(writing_request: str, max_iterations: int = 3) -> str:
    """글쓰기 + Reflection"""
    print("\n✍️ 글쓰기 Reflection 모드")
    return run_reflection(writing_request, max_iterations)


def reflect_on_analysis(analysis_request: str, max_iterations: int = 3) -> str:
    """분석 + Reflection"""
    print("\n🔍 분석 Reflection 모드")
    return run_reflection(analysis_request, max_iterations)


# =============================================================================
# 메인 실행
# =============================================================================


def main():
    print("=" * 70)
    print("Reflection / Self-Critique 패턴 데모")
    print("=" * 70)
    print("\n이 패턴은 LLM이 자신의 출력을 평가하고 개선합니다.")

    # 테스트 작업들
    test_tasks = [
        # 코드 작성
        "Python으로 피보나치 수열을 계산하는 함수를 작성해줘. 메모이제이션을 사용해서 효율적으로 구현해줘.",
        # 글쓰기
        "인공지능이 교육에 미치는 영향에 대해 짧은 에세이를 작성해줘.",
        # 분석
        "재택근무와 사무실 근무의 장단점을 분석해줘.",
        # 일반
        "좋은 프로그래머가 되기 위한 5가지 핵심 습관을 알려줘.",
    ]

    print("\n실행할 작업을 선택하세요:")
    for i, task in enumerate(test_tasks, 1):
        print(f"  {i}: {task[:50]}...")
    print("  5: 직접 입력")
    print("  a: 전체 실행")

    choice = input("\n선택 (기본값: 1): ").strip() or "1"

    # 반복 횟수 설정
    max_iter = input("최대 반복 횟수 (기본값: 3): ").strip()
    max_iterations = int(max_iter) if max_iter.isdigit() else 3

    if choice == "a":
        for task in test_tasks:
            run_reflection(task, max_iterations)
            print("\n" + "-" * 70 + "\n")
    elif choice == "5":
        task = input("작업을 입력하세요: ").strip()
        if task:
            run_reflection(task, max_iterations)
    elif choice.isdigit() and 1 <= int(choice) <= len(test_tasks):
        run_reflection(test_tasks[int(choice) - 1], max_iterations)
    else:
        print("잘못된 선택입니다.")


if __name__ == "__main__":
    main()
