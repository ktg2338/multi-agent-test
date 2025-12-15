"""
예제 7: 고급 LangGraph 패턴

이 예제는 더 고급 LangGraph 패턴들을 보여줍니다:
- 서브그래프 (Subgraphs): 복잡한 워크플로우를 모듈화
- Map-Reduce 패턴: 여러 항목을 병렬로 처리하고 결과 집계
- 동적 라우팅: 런타임에 경로 결정
- 상태 지속성 및 시간 여행 (Time Travel)
- 오류 처리 및 재시도 로직
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import os
import operator
import asyncio
from typing import Annotated, Literal, TypedDict, Sequence, Any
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

load_dotenv()

# LLM 설정
llm = AzureChatOpenAI(
    azure_deployment=os.getenv("AZURE_DEPLOYMENT_NAME", "gpt-4o"),
    api_version=os.getenv("AZURE_API_VERSION", "2024-02-15-preview"),
    temperature=0.7,
)


# =============================================================================
# 패턴 1: 서브그래프 (Subgraph)
# =============================================================================


class SubTaskState(TypedDict):
    """서브태스크 상태"""

    input_text: str
    processed_text: str
    quality_score: float


class MainState(TypedDict):
    """메인 그래프 상태"""

    messages: Annotated[list[BaseMessage], add_messages]
    documents: list[str]
    processed_documents: Annotated[list[str], operator.add]
    final_summary: str


def create_processing_subgraph():
    """문서 처리 서브그래프 생성"""

    def extract_keywords(state: SubTaskState) -> dict:
        """키워드 추출"""
        text = state.get("input_text", "")
        response = llm.invoke(
            [
                SystemMessage(
                    content="텍스트에서 핵심 키워드 5개를 추출하세요. 쉼표로 구분하세요."
                ),
                HumanMessage(content=text),
            ]
        )
        return {"processed_text": f"키워드: {response.content}"}

    def summarize(state: SubTaskState) -> dict:
        """요약"""
        text = state.get("input_text", "")
        processed = state.get("processed_text", "")
        response = llm.invoke(
            [
                SystemMessage(content="텍스트를 2-3문장으로 요약하세요."),
                HumanMessage(content=f"원본: {text}\n추출된 정보: {processed}"),
            ]
        )
        return {"processed_text": f"{processed}\n요약: {response.content}"}

    def score_quality(state: SubTaskState) -> dict:
        """품질 점수 매기기"""
        # 간단한 품질 스코어 (실제로는 더 복잡한 로직)
        processed = state.get("processed_text", "")
        score = min(1.0, len(processed) / 500)  # 길이 기반 간단 점수
        return {"quality_score": score}

    # 서브그래프 빌더
    subgraph_builder = StateGraph(SubTaskState)

    subgraph_builder.add_node("extract", extract_keywords)
    subgraph_builder.add_node("summarize", summarize)
    subgraph_builder.add_node("score", score_quality)

    subgraph_builder.add_edge(START, "extract")
    subgraph_builder.add_edge("extract", "summarize")
    subgraph_builder.add_edge("summarize", "score")
    subgraph_builder.add_edge("score", END)

    return subgraph_builder.compile()


def create_main_graph_with_subgraph():
    """서브그래프를 포함하는 메인 그래프"""

    processing_subgraph = create_processing_subgraph()

    def input_handler(state: MainState) -> dict:
        """입력 처리"""
        return {"messages": [AIMessage(content="문서 처리를 시작합니다.")]}

    def process_documents(state: MainState) -> dict:
        """각 문서를 서브그래프로 처리"""
        documents = state.get("documents", [])
        processed = []

        for doc in documents:
            # 서브그래프 실행
            result = processing_subgraph.invoke(
                {"input_text": doc, "processed_text": "", "quality_score": 0.0}
            )
            processed.append(result["processed_text"])

        return {"processed_documents": processed}

    def generate_summary(state: MainState) -> dict:
        """최종 요약 생성"""
        processed = state.get("processed_documents", [])

        response = llm.invoke(
            [
                SystemMessage(
                    content="다음 처리된 문서들을 종합하여 최종 요약을 작성하세요."
                ),
                HumanMessage(content="\n---\n".join(processed)),
            ]
        )

        return {
            "final_summary": response.content,
            "messages": [AIMessage(content="문서 처리가 완료되었습니다.")],
        }

    # 메인 그래프 빌더
    main_builder = StateGraph(MainState)

    main_builder.add_node("input", input_handler)
    main_builder.add_node("process", process_documents)
    main_builder.add_node("summarize", generate_summary)

    main_builder.add_edge(START, "input")
    main_builder.add_edge("input", "process")
    main_builder.add_edge("process", "summarize")
    main_builder.add_edge("summarize", END)

    return main_builder.compile()


# =============================================================================
# 패턴 2: Map-Reduce
# =============================================================================


class MapReduceState(TypedDict):
    """Map-Reduce 상태"""

    items: list[str]
    mapped_results: Annotated[list[dict], operator.add]
    reduced_result: str


def create_map_reduce_graph():
    """Map-Reduce 패턴 그래프"""

    def mapper(state: MapReduceState) -> dict:
        """
        Map 단계: 각 항목을 병렬로 처리
        실제 병렬 처리는 Send API를 사용
        """
        items = state.get("items", [])
        results = []

        for item in items:
            response = llm.invoke(
                [
                    SystemMessage(
                        content='다음 항목을 분석하고 JSON 형식으로 응답하세요: {"sentiment": "positive/negative/neutral", "score": 0-10}'
                    ),
                    HumanMessage(content=item),
                ]
            )
            results.append({"item": item, "analysis": response.content})

        return {"mapped_results": results}

    def reducer(state: MapReduceState) -> dict:
        """
        Reduce 단계: Map 결과를 집계
        """
        mapped = state.get("mapped_results", [])

        summary = f"총 {len(mapped)}개 항목 분석 완료:\n"
        for result in mapped:
            summary += f"- {result['item'][:30]}...: {result['analysis'][:50]}\n"

        return {"reduced_result": summary}

    # 그래프 빌더
    builder = StateGraph(MapReduceState)

    builder.add_node("map", mapper)
    builder.add_node("reduce", reducer)

    builder.add_edge(START, "map")
    builder.add_edge("map", "reduce")
    builder.add_edge("reduce", END)

    return builder.compile()


# =============================================================================
# 패턴 3: 동적 라우팅 (Send API 활용)
# =============================================================================

from langgraph.types import Send


class DynamicRoutingState(TypedDict):
    """동적 라우팅 상태"""

    query: str
    query_type: str
    responses: Annotated[list[str], operator.add]
    final_response: str


def create_dynamic_routing_graph():
    """동적 라우팅 그래프"""

    def classify_query(state: DynamicRoutingState) -> dict:
        """쿼리 분류"""
        query = state.get("query", "")

        response = llm.invoke(
            [
                SystemMessage(
                    content="다음 쿼리를 분류하세요: technical, creative, analytical, conversational 중 하나만 응답"
                ),
                HumanMessage(content=query),
            ]
        )

        return {"query_type": response.content.strip().lower()}

    def technical_handler(state: DynamicRoutingState) -> dict:
        """기술 질문 처리"""
        response = llm.invoke(
            [
                SystemMessage(
                    content="당신은 기술 전문가입니다. 정확하고 상세한 기술 설명을 제공하세요."
                ),
                HumanMessage(content=state["query"]),
            ]
        )
        return {"responses": [f"[Technical] {response.content}"]}

    def creative_handler(state: DynamicRoutingState) -> dict:
        """창의적 요청 처리"""
        response = llm.invoke(
            [
                SystemMessage(
                    content="당신은 창의적인 작가입니다. 상상력 넘치는 응답을 제공하세요."
                ),
                HumanMessage(content=state["query"]),
            ]
        )
        return {"responses": [f"[Creative] {response.content}"]}

    def analytical_handler(state: DynamicRoutingState) -> dict:
        """분석 요청 처리"""
        response = llm.invoke(
            [
                SystemMessage(
                    content="당신은 데이터 분석가입니다. 논리적이고 체계적인 분석을 제공하세요."
                ),
                HumanMessage(content=state["query"]),
            ]
        )
        return {"responses": [f"[Analytical] {response.content}"]}

    def conversational_handler(state: DynamicRoutingState) -> dict:
        """일반 대화 처리"""
        response = llm.invoke(
            [
                SystemMessage(
                    content="당신은 친근한 대화 상대입니다. 자연스럽게 대화하세요."
                ),
                HumanMessage(content=state["query"]),
            ]
        )
        return {"responses": [f"[Conversational] {response.content}"]}

    def finalize(state: DynamicRoutingState) -> dict:
        """최종 응답 생성"""
        responses = state.get("responses", [])
        return {"final_response": "\n".join(responses)}

    def route_by_type(state: DynamicRoutingState) -> str:
        """쿼리 타입에 따른 라우팅"""
        query_type = state.get("query_type", "conversational")

        routing_map = {
            "technical": "technical_handler",
            "creative": "creative_handler",
            "analytical": "analytical_handler",
            "conversational": "conversational_handler",
        }

        return routing_map.get(query_type, "conversational_handler")

    # 그래프 빌더
    builder = StateGraph(DynamicRoutingState)

    builder.add_node("classify", classify_query)
    builder.add_node("technical_handler", technical_handler)
    builder.add_node("creative_handler", creative_handler)
    builder.add_node("analytical_handler", analytical_handler)
    builder.add_node("conversational_handler", conversational_handler)
    builder.add_node("finalize", finalize)

    builder.add_edge(START, "classify")

    builder.add_conditional_edges(
        "classify",
        route_by_type,
        {
            "technical_handler": "technical_handler",
            "creative_handler": "creative_handler",
            "analytical_handler": "analytical_handler",
            "conversational_handler": "conversational_handler",
        },
    )

    builder.add_edge("technical_handler", "finalize")
    builder.add_edge("creative_handler", "finalize")
    builder.add_edge("analytical_handler", "finalize")
    builder.add_edge("conversational_handler", "finalize")
    builder.add_edge("finalize", END)

    return builder.compile()


# =============================================================================
# 패턴 4: 재시도 및 오류 처리
# =============================================================================


class RetryState(TypedDict):
    """재시도 상태"""

    input_data: str
    attempt: int
    max_attempts: int
    result: str
    error: str
    success: bool


def create_retry_graph():
    """재시도 로직이 있는 그래프"""

    def process_with_retry(state: RetryState) -> dict:
        """재시도 가능한 처리"""
        attempt = state.get("attempt", 0) + 1

        try:
            # 시뮬레이션: 50% 확률로 실패
            import random

            if random.random() < 0.5 and attempt < state.get("max_attempts", 3):
                raise Exception("일시적 오류 발생!")

            # 성공 케이스
            response = llm.invoke(
                [
                    SystemMessage(content="다음 텍스트를 처리하세요."),
                    HumanMessage(content=state["input_data"]),
                ]
            )

            return {
                "attempt": attempt,
                "result": response.content,
                "success": True,
                "error": "",
            }

        except Exception as e:
            return {"attempt": attempt, "error": str(e), "success": False}

    def check_result(state: RetryState) -> Literal["success", "retry", "fail"]:
        """결과 확인 및 다음 단계 결정"""
        if state.get("success", False):
            return "success"
        elif state.get("attempt", 0) < state.get("max_attempts", 3):
            return "retry"
        else:
            return "fail"

    def success_handler(state: RetryState) -> dict:
        """성공 처리"""
        return {"result": f"성공 (시도 {state['attempt']}회): {state['result']}"}

    def fail_handler(state: RetryState) -> dict:
        """실패 처리"""
        return {"result": f"최대 시도 횟수 초과. 마지막 오류: {state['error']}"}

    # 그래프 빌더
    builder = StateGraph(RetryState)

    builder.add_node("process", process_with_retry)
    builder.add_node("success", success_handler)
    builder.add_node("fail", fail_handler)

    builder.add_edge(START, "process")

    builder.add_conditional_edges(
        "process",
        check_result,
        {"success": "success", "retry": "process", "fail": "fail"},  # 재시도 루프
    )

    builder.add_edge("success", END)
    builder.add_edge("fail", END)

    return builder.compile()


# =============================================================================
# 패턴 5: 시간 여행 (Time Travel) - 체크포인트 활용
# =============================================================================


class TimeTraveState(TypedDict):
    """시간 여행 데모 상태"""

    messages: Annotated[list[BaseMessage], add_messages]
    step: int
    history: Annotated[list[str], operator.add]


def create_time_travel_demo_graph():
    """시간 여행 데모 그래프"""

    def step_1(state: TimeTraveState) -> dict:
        return {
            "step": 1,
            "history": ["Step 1 완료"],
            "messages": [AIMessage(content="1단계 처리 완료")],
        }

    def step_2(state: TimeTraveState) -> dict:
        return {
            "step": 2,
            "history": ["Step 2 완료"],
            "messages": [AIMessage(content="2단계 처리 완료")],
        }

    def step_3(state: TimeTraveState) -> dict:
        return {
            "step": 3,
            "history": ["Step 3 완료"],
            "messages": [AIMessage(content="3단계 처리 완료")],
        }

    builder = StateGraph(TimeTraveState)

    builder.add_node("step_1", step_1)
    builder.add_node("step_2", step_2)
    builder.add_node("step_3", step_3)

    builder.add_edge(START, "step_1")
    builder.add_edge("step_1", "step_2")
    builder.add_edge("step_2", "step_3")
    builder.add_edge("step_3", END)

    memory = MemorySaver()
    return builder.compile(checkpointer=memory)


# =============================================================================
# 메인 실행
# =============================================================================


def demo_subgraph():
    """서브그래프 데모"""
    print("\n" + "=" * 70)
    print("패턴 1: 서브그래프 (Subgraph)")
    print("=" * 70)

    graph = create_main_graph_with_subgraph()

    result = graph.invoke(
        {
            "messages": [],
            "documents": [
                "인공지능은 기계가 인간의 지능을 모방하는 기술입니다.",
                "머신러닝은 데이터로부터 학습하는 AI의 하위 분야입니다.",
            ],
            "processed_documents": [],
            "final_summary": "",
        }
    )

    print(f"\n최종 요약:\n{result['final_summary']}")


def demo_map_reduce():
    """Map-Reduce 데모"""
    print("\n" + "=" * 70)
    print("패턴 2: Map-Reduce")
    print("=" * 70)

    graph = create_map_reduce_graph()

    result = graph.invoke(
        {
            "items": [
                "이 제품은 정말 훌륭합니다!",
                "별로 추천하지 않습니다.",
                "보통 수준입니다.",
            ],
            "mapped_results": [],
            "reduced_result": "",
        }
    )

    print(f"\n집계 결과:\n{result['reduced_result']}")


def demo_dynamic_routing():
    """동적 라우팅 데모"""
    print("\n" + "=" * 70)
    print("패턴 3: 동적 라우팅")
    print("=" * 70)

    graph = create_dynamic_routing_graph()

    queries = [
        "Python에서 비동기 프로그래밍은 어떻게 하나요?",
        "우주를 여행하는 고양이에 대한 짧은 이야기를 써주세요.",
        "이 데이터의 트렌드를 분석해주세요: [10, 15, 12, 18, 22, 25]",
    ]

    for query in queries:
        print(f"\n쿼리: {query[:50]}...")
        result = graph.invoke(
            {"query": query, "query_type": "", "responses": [], "final_response": ""}
        )
        print(f"분류: {result.get('query_type', 'unknown')}")
        print(f"응답: {result['final_response'][:200]}...")


def demo_retry():
    """재시도 데모"""
    print("\n" + "=" * 70)
    print("패턴 4: 재시도 및 오류 처리")
    print("=" * 70)

    graph = create_retry_graph()

    result = graph.invoke(
        {
            "input_data": "이 텍스트를 처리해주세요.",
            "attempt": 0,
            "max_attempts": 3,
            "result": "",
            "error": "",
            "success": False,
        }
    )

    print(f"\n결과: {result['result']}")
    print(f"시도 횟수: {result['attempt']}")


def demo_time_travel():
    """시간 여행 데모"""
    print("\n" + "=" * 70)
    print("패턴 5: 시간 여행 (체크포인트)")
    print("=" * 70)

    graph = create_time_travel_demo_graph()
    config = {"configurable": {"thread_id": "time-travel-demo"}}

    # 전체 실행
    result = graph.invoke(
        {"messages": [HumanMessage(content="시작")], "step": 0, "history": []}, config
    )

    print(f"\n전체 실행 완료:")
    print(f"현재 단계: {result['step']}")
    print(f"히스토리: {result['history']}")

    # 과거 상태 확인
    print("\n체크포인트 히스토리:")
    for state in graph.get_state_history(config):
        print(
            f"  - Step {state.values.get('step', 0)}: {state.values.get('history', [])}"
        )


def main():
    """모든 패턴 데모 실행"""
    print("=" * 70)
    print("고급 LangGraph 패턴 데모")
    print("=" * 70)

    # 각 패턴 선택 실행
    demos = {
        "1": ("서브그래프", demo_subgraph),
        "2": ("Map-Reduce", demo_map_reduce),
        "3": ("동적 라우팅", demo_dynamic_routing),
        "4": ("재시도", demo_retry),
        "5": ("시간 여행", demo_time_travel),
        "a": ("전체 실행", None),
    }

    print("\n실행할 데모를 선택하세요:")
    for key, (name, _) in demos.items():
        print(f"  {key}: {name}")

    choice = input("\n선택 (기본값: a): ").strip() or "a"

    if choice == "a":
        demo_subgraph()
        demo_map_reduce()
        demo_dynamic_routing()
        demo_retry()
        demo_time_travel()
    elif choice in demos and demos[choice][1]:
        demos[choice][1]()
    else:
        print("잘못된 선택입니다.")


if __name__ == "__main__":
    main()
