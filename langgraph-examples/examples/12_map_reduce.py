"""
예제 12: Map-Reduce 패턴

Map-Reduce는 대량의 데이터를 병렬로 처리하고 결과를 집계하는 패턴입니다:
1. Map (분산): 여러 항목을 병렬로 처리
2. Reduce (집계): 처리된 결과를 하나로 합침

LangGraph에서의 구현 방법:
1. Send API: 런타임에 동적으로 병렬 노드 생성
2. Fan-out/Fan-in: 정적 병렬 처리
3. Annotated + operator.add: 결과 자동 병합

활용 사례:
- 여러 문서 동시 요약
- 대량 데이터 병렬 분석
- 다중 소스에서 정보 수집
- 배치 처리 작업
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import os
import operator
import asyncio
from typing import Annotated, TypedDict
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
from langgraph.types import Send
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()

# =============================================================================
# LLM 설정
# =============================================================================

llm = AzureChatOpenAI(
    azure_deployment=os.getenv("AZURE_DEPLOYMENT_NAME", "gpt-4o"),
    api_version=os.getenv("AZURE_API_VERSION", "2024-02-15-preview"),
    temperature=0.7,
)


# =============================================================================
# 예제 1: 기본 Map-Reduce (정적 Fan-out)
# =============================================================================


class BasicMapReduceState(TypedDict):
    """기본 Map-Reduce 상태"""

    messages: Annotated[list[BaseMessage], add_messages]
    # 입력 항목들
    items: list[str]
    # 처리된 결과 (자동 병합)
    results: Annotated[list[str], operator.add]
    # 최종 집계 결과
    final_summary: str


def process_item_a(state: BasicMapReduceState) -> dict:
    """항목 A 처리"""
    items = state.get("items", [])
    if len(items) > 0:
        item = items[0]
        response = llm.invoke(
            [
                SystemMessage(content="다음 항목을 분석하고 핵심을 요약하세요."),
                HumanMessage(content=item),
            ]
        )
        return {"results": [f"[A] {response.content}"]}
    return {"results": []}


def process_item_b(state: BasicMapReduceState) -> dict:
    """항목 B 처리"""
    items = state.get("items", [])
    if len(items) > 1:
        item = items[1]
        response = llm.invoke(
            [
                SystemMessage(content="다음 항목을 분석하고 핵심을 요약하세요."),
                HumanMessage(content=item),
            ]
        )
        return {"results": [f"[B] {response.content}"]}
    return {"results": []}


def process_item_c(state: BasicMapReduceState) -> dict:
    """항목 C 처리"""
    items = state.get("items", [])
    if len(items) > 2:
        item = items[2]
        response = llm.invoke(
            [
                SystemMessage(content="다음 항목을 분석하고 핵심을 요약하세요."),
                HumanMessage(content=item),
            ]
        )
        return {"results": [f"[C] {response.content}"]}
    return {"results": []}


def reduce_results(state: BasicMapReduceState) -> dict:
    """결과 집계 (Reduce)"""
    results = state.get("results", [])

    if not results:
        return {"final_summary": "처리된 결과가 없습니다."}

    # 모든 결과를 종합
    combined = "\n\n".join(results)

    response = llm.invoke(
        [
            SystemMessage(
                content="다음 여러 분석 결과를 종합하여 하나의 통합된 요약을 작성하세요."
            ),
            HumanMessage(content=combined),
        ]
    )

    return {
        "final_summary": response.content,
        "messages": [AIMessage(content="[Reduce] 결과 집계 완료")],
    }


def create_basic_map_reduce_graph():
    """기본 Map-Reduce 그래프 (정적 Fan-out)"""

    graph_builder = StateGraph(BasicMapReduceState)

    # 노드 추가
    graph_builder.add_node("process_a", process_item_a)
    graph_builder.add_node("process_b", process_item_b)
    graph_builder.add_node("process_c", process_item_c)
    graph_builder.add_node("reduce", reduce_results)

    # Fan-out: START에서 모든 처리 노드로 병렬 분기
    graph_builder.add_edge(START, "process_a")
    graph_builder.add_edge(START, "process_b")
    graph_builder.add_edge(START, "process_c")

    # Fan-in: 모든 처리 노드에서 reduce로 수렴
    graph_builder.add_edge("process_a", "reduce")
    graph_builder.add_edge("process_b", "reduce")
    graph_builder.add_edge("process_c", "reduce")

    graph_builder.add_edge("reduce", END)

    return graph_builder.compile()


# =============================================================================
# 예제 2: Send API를 사용한 동적 Map-Reduce
# =============================================================================


class DynamicMapReduceState(TypedDict):
    """동적 Map-Reduce 상태"""

    messages: Annotated[list[BaseMessage], add_messages]
    # 처리할 문서들
    documents: list[str]
    # 각 문서의 처리 결과
    doc_summaries: Annotated[list[dict], operator.add]
    # 최종 종합 요약
    final_report: str


class DocumentProcessState(TypedDict):
    """개별 문서 처리 상태"""

    doc_id: int
    content: str
    summary: str


def route_to_documents(state: DynamicMapReduceState) -> list[Send]:
    """
    문서 분배를 위한 라우팅 함수 (conditional edge에서 사용)
    Send API를 사용하여 각 문서를 병렬 처리 노드로 전송
    """
    documents = state.get("documents", [])

    # 각 문서에 대해 Send 생성
    sends = []
    for idx, doc in enumerate(documents):
        sends.append(
            Send(
                "process_document",  # 대상 노드
                {"doc_id": idx, "content": doc, "summary": ""},  # 노드에 전달할 상태
            )
        )

    return sends


def process_document(state: DocumentProcessState) -> dict:
    """
    개별 문서 처리 (Map 작업)
    각 문서를 요약
    """
    doc_id = state.get("doc_id", 0)
    content = state.get("content", "")

    response = llm.invoke(
        [
            SystemMessage(
                content="다음 문서를 3줄 이내로 요약하세요. 핵심 내용만 포함하세요."
            ),
            HumanMessage(content=content),
        ]
    )

    return {
        "doc_summaries": [
            {
                "doc_id": doc_id,
                "original_length": len(content),
                "summary": response.content,
            }
        ]
    }


def aggregate_summaries(state: DynamicMapReduceState) -> dict:
    """
    요약 집계 (Reduce)
    모든 문서 요약을 하나의 보고서로 통합
    """
    summaries = state.get("doc_summaries", [])

    if not summaries:
        return {"final_report": "처리된 문서가 없습니다."}

    # 요약들을 정렬하여 결합
    sorted_summaries = sorted(summaries, key=lambda x: x.get("doc_id", 0))

    summary_text = "\n\n".join(
        f"[문서 {s['doc_id'] + 1}] (원본 {s['original_length']}자)\n{s['summary']}"
        for s in sorted_summaries
    )

    # 최종 종합 보고서 생성
    response = llm.invoke(
        [
            SystemMessage(
                content="""다음은 여러 문서의 개별 요약입니다.
이들을 종합하여 하나의 통합 보고서를 작성하세요.

형식:
1. 전체 개요
2. 주요 발견 사항
3. 공통 주제/패턴
4. 결론"""
            ),
            HumanMessage(content=summary_text),
        ]
    )

    return {
        "final_report": f"## 문서 분석 보고서\n\n"
        f"총 {len(summaries)}개 문서 처리됨\n\n"
        f"### 개별 요약\n{summary_text}\n\n"
        f"### 종합 분석\n{response.content}",
        "messages": [
            AIMessage(content=f"[Aggregate] {len(summaries)}개 문서 종합 완료")
        ],
    }


def create_dynamic_map_reduce_graph():
    """동적 Map-Reduce 그래프 (Send API 사용)"""

    graph_builder = StateGraph(DynamicMapReduceState)

    # 노드 추가 (distribute 노드 없이 Send API로 직접 분배)
    graph_builder.add_node("process_document", process_document)
    graph_builder.add_node("aggregate", aggregate_summaries)

    # START에서 conditional edge를 통해 Send로 문서 분배
    graph_builder.add_conditional_edges(
        START,
        route_to_documents,  # Send 리스트를 반환하는 라우팅 함수
    )

    # 모든 process_document 완료 후 aggregate로
    graph_builder.add_edge("process_document", "aggregate")
    graph_builder.add_edge("aggregate", END)

    return graph_builder.compile()


# =============================================================================
# 예제 3: 다단계 Map-Reduce (Hierarchical)
# =============================================================================


class HierarchicalMapReduceState(TypedDict):
    """계층적 Map-Reduce 상태"""

    messages: Annotated[list[BaseMessage], add_messages]
    # 원본 텍스트 청크들
    chunks: list[str]
    # 1차 요약 결과
    level1_summaries: Annotated[list[str], operator.add]
    # 2차 요약 결과 (1차 요약들을 다시 요약)
    level2_summaries: Annotated[list[str], operator.add]
    # 최종 요약
    final_summary: str
    # 현재 처리 레벨
    current_level: int


def chunk_processor(state: HierarchicalMapReduceState) -> list[Send] | dict:
    """청크 처리 분배"""
    chunks = state.get("chunks", [])
    current_level = state.get("current_level", 1)

    if current_level == 1:
        # 1차: 원본 청크 처리
        return [
            Send("summarize_chunk", {"chunk_id": i, "content": chunk, "level": 1})
            for i, chunk in enumerate(chunks)
        ]
    else:
        # 2차: 1차 요약들 처리
        level1 = state.get("level1_summaries", [])
        # 3개씩 그룹화
        groups = [level1[i : i + 3] for i in range(0, len(level1), 3)]
        return [
            Send(
                "summarize_chunk",
                {"chunk_id": i, "content": "\n\n".join(group), "level": 2},
            )
            for i, group in enumerate(groups)
        ]


class ChunkState(TypedDict):
    """청크 처리 상태"""

    chunk_id: int
    content: str
    level: int


def summarize_chunk(state: ChunkState) -> dict:
    """청크 요약"""
    content = state.get("content", "")
    level = state.get("level", 1)
    chunk_id = state.get("chunk_id", 0)

    response = llm.invoke(
        [
            SystemMessage(
                content=f"다음 텍스트를 {'간단히' if level == 1 else '종합적으로'} 요약하세요."
            ),
            HumanMessage(content=content),
        ]
    )

    if level == 1:
        return {"level1_summaries": [f"[Chunk {chunk_id}] {response.content}"]}
    else:
        return {"level2_summaries": [f"[Group {chunk_id}] {response.content}"]}


def check_reduction_complete(
    state: HierarchicalMapReduceState,
) -> str:
    """감소가 완료되었는지 확인"""
    level1 = state.get("level1_summaries", [])
    level2 = state.get("level2_summaries", [])
    current_level = state.get("current_level", 1)

    if current_level == 1 and len(level1) > 3:
        # 아직 더 줄여야 함
        return "continue"
    elif current_level == 2 and len(level2) > 1:
        return "continue"
    else:
        return "finalize"


def final_reduce(state: HierarchicalMapReduceState) -> dict:
    """최종 감소"""
    level2 = state.get("level2_summaries", [])
    level1 = state.get("level1_summaries", [])

    # 가장 최근 레벨의 요약 사용
    summaries = level2 if level2 else level1

    combined = "\n\n".join(summaries)

    response = llm.invoke(
        [
            SystemMessage(
                content="다음 요약들을 하나의 최종 요약으로 통합하세요. 핵심 내용만 포함하세요."
            ),
            HumanMessage(content=combined),
        ]
    )

    return {
        "final_summary": response.content,
        "messages": [AIMessage(content="[Final] 계층적 요약 완료")],
    }


# =============================================================================
# 예제 4: 병렬 분석 (다중 관점)
# =============================================================================


class MultiPerspectiveState(TypedDict):
    """다중 관점 분석 상태"""

    messages: Annotated[list[BaseMessage], add_messages]
    # 분석 대상
    topic: str
    # 각 관점별 분석 결과
    perspective_analyses: Annotated[list[dict], operator.add]
    # 통합 분석
    integrated_analysis: str


def analyze_technical(state: MultiPerspectiveState) -> dict:
    """기술적 관점 분석"""
    topic = state.get("topic", "")

    response = llm.invoke(
        [
            SystemMessage(
                content="""당신은 기술 전문가입니다.
주어진 주제를 기술적 관점에서 분석하세요:
- 기술적 구현 가능성
- 필요한 기술 스택
- 기술적 도전과제
- 혁신 포인트"""
            ),
            HumanMessage(content=topic),
        ]
    )

    return {
        "perspective_analyses": [
            {"perspective": "기술", "analysis": response.content}
        ],
        "messages": [AIMessage(content="[Technical] 기술 분석 완료")],
    }


def analyze_business(state: MultiPerspectiveState) -> dict:
    """비즈니스 관점 분석"""
    topic = state.get("topic", "")

    response = llm.invoke(
        [
            SystemMessage(
                content="""당신은 비즈니스 전략가입니다.
주어진 주제를 비즈니스 관점에서 분석하세요:
- 시장 기회
- 수익 모델
- 경쟁 우위
- 리스크 요인"""
            ),
            HumanMessage(content=topic),
        ]
    )

    return {
        "perspective_analyses": [
            {"perspective": "비즈니스", "analysis": response.content}
        ],
        "messages": [AIMessage(content="[Business] 비즈니스 분석 완료")],
    }


def analyze_user(state: MultiPerspectiveState) -> dict:
    """사용자 관점 분석"""
    topic = state.get("topic", "")

    response = llm.invoke(
        [
            SystemMessage(
                content="""당신은 UX 전문가입니다.
주어진 주제를 사용자 관점에서 분석하세요:
- 사용자 니즈
- 사용자 경험
- 접근성
- 채택 장벽"""
            ),
            HumanMessage(content=topic),
        ]
    )

    return {
        "perspective_analyses": [
            {"perspective": "사용자", "analysis": response.content}
        ],
        "messages": [AIMessage(content="[User] 사용자 분석 완료")],
    }


def analyze_ethics(state: MultiPerspectiveState) -> dict:
    """윤리적 관점 분석"""
    topic = state.get("topic", "")

    response = llm.invoke(
        [
            SystemMessage(
                content="""당신은 기술 윤리 전문가입니다.
주어진 주제를 윤리적 관점에서 분석하세요:
- 프라이버시 고려사항
- 공정성 이슈
- 사회적 영향
- 윤리적 가이드라인"""
            ),
            HumanMessage(content=topic),
        ]
    )

    return {
        "perspective_analyses": [
            {"perspective": "윤리", "analysis": response.content}
        ],
        "messages": [AIMessage(content="[Ethics] 윤리 분석 완료")],
    }


def integrate_perspectives(state: MultiPerspectiveState) -> dict:
    """관점 통합"""
    analyses = state.get("perspective_analyses", [])
    topic = state.get("topic", "")

    # 모든 분석 결합
    combined = "\n\n".join(
        f"### {a['perspective']} 관점\n{a['analysis']}" for a in analyses
    )

    response = llm.invoke(
        [
            SystemMessage(
                content="""다음은 여러 관점에서의 분석입니다.
이들을 종합하여 균형 잡힌 최종 분석을 작성하세요.

형식:
1. 종합 요약
2. 관점 간 시너지
3. 주요 고려사항
4. 권장 사항"""
            ),
            HumanMessage(content=f"주제: {topic}\n\n{combined}"),
        ]
    )

    return {
        "integrated_analysis": f"# {topic} - 다중 관점 분석\n\n"
        f"{combined}\n\n"
        f"## 종합 분석\n{response.content}",
        "messages": [AIMessage(content="[Integrate] 관점 통합 완료")],
    }


def create_multi_perspective_graph():
    """다중 관점 분석 그래프"""

    graph_builder = StateGraph(MultiPerspectiveState)

    # 노드 추가
    graph_builder.add_node("technical", analyze_technical)
    graph_builder.add_node("business", analyze_business)
    graph_builder.add_node("user", analyze_user)
    graph_builder.add_node("ethics", analyze_ethics)
    graph_builder.add_node("integrate", integrate_perspectives)

    # 병렬 분기 (Fan-out)
    graph_builder.add_edge(START, "technical")
    graph_builder.add_edge(START, "business")
    graph_builder.add_edge(START, "user")
    graph_builder.add_edge(START, "ethics")

    # 통합으로 수렴 (Fan-in)
    graph_builder.add_edge("technical", "integrate")
    graph_builder.add_edge("business", "integrate")
    graph_builder.add_edge("user", "integrate")
    graph_builder.add_edge("ethics", "integrate")

    graph_builder.add_edge("integrate", END)

    return graph_builder.compile()


# =============================================================================
# 실행 함수들
# =============================================================================


def demo_basic_map_reduce():
    """기본 Map-Reduce 데모"""
    print("\n" + "=" * 70)
    print("데모 1: 기본 Map-Reduce (정적 Fan-out)")
    print("=" * 70)

    graph = create_basic_map_reduce_graph()

    items = [
        "인공지능(AI)은 컴퓨터 시스템이 인간의 지능을 모방하여 학습, 추론, 문제 해결을 수행하는 기술입니다.",
        "머신러닝은 데이터로부터 패턴을 학습하여 예측하는 AI의 하위 분야입니다.",
        "딥러닝은 인공 신경망을 사용하여 복잡한 패턴을 학습하는 머신러닝 기법입니다.",
    ]

    initial_state = {
        "messages": [],
        "items": items,
        "results": [],
        "final_summary": "",
    }

    print(f"\n📝 입력 항목 {len(items)}개:")
    for i, item in enumerate(items):
        print(f"  {i + 1}. {item[:50]}...")

    print("\n⚙️ 병렬 처리 중...")

    for event in graph.stream(initial_state, stream_mode="values"):
        messages = event.get("messages", [])
        if messages:
            print(f"  {messages[-1].content}")

        results = event.get("results", [])
        if results and not event.get("final_summary"):
            print(f"  처리됨: {len(results)}개")

    final_state = graph.invoke(initial_state)
    print(f"\n📊 최종 요약:\n{final_state['final_summary']}")


def demo_dynamic_map_reduce():
    """동적 Map-Reduce 데모"""
    print("\n" + "=" * 70)
    print("데모 2: 동적 Map-Reduce (Send API)")
    print("=" * 70)

    graph = create_dynamic_map_reduce_graph()

    documents = [
        """Python은 1991년 귀도 반 로섬이 개발한 프로그래밍 언어입니다.
        간결하고 읽기 쉬운 문법이 특징이며, 다양한 분야에서 활용됩니다.
        데이터 과학, 웹 개발, 자동화 등에 널리 사용됩니다.""",
        """JavaScript는 웹 브라우저에서 실행되는 스크립트 언어입니다.
        현재는 Node.js를 통해 서버 사이드에서도 사용됩니다.
        React, Vue, Angular 등 다양한 프레임워크가 있습니다.""",
        """Rust는 시스템 프로그래밍 언어로 메모리 안전성이 특징입니다.
        C/C++의 성능을 유지하면서 메모리 버그를 방지합니다.
        WebAssembly 개발에도 많이 사용됩니다.""",
        """Go는 Google이 개발한 프로그래밍 언어입니다.
        간결한 문법과 빠른 컴파일 속도가 특징입니다.
        동시성 처리가 언어 차원에서 지원됩니다.""",
    ]

    initial_state = {
        "messages": [],
        "documents": documents,
        "doc_summaries": [],
        "final_report": "",
    }

    print(f"\n📄 입력 문서 {len(documents)}개")
    print("⚙️ 동적 병렬 처리 중...")

    for event in graph.stream(initial_state, stream_mode="values"):
        messages = event.get("messages", [])
        if messages:
            print(f"  {messages[-1].content}")

        summaries = event.get("doc_summaries", [])
        if summaries:
            print(f"  처리됨: {len(summaries)}개 문서")

    final_state = graph.invoke(initial_state)
    print(f"\n📊 최종 보고서:\n{final_state['final_report'][:1000]}...")


def demo_multi_perspective():
    """다중 관점 분석 데모"""
    print("\n" + "=" * 70)
    print("데모 3: 다중 관점 병렬 분석")
    print("=" * 70)

    graph = create_multi_perspective_graph()

    topic = "AI 기반 의료 진단 시스템의 도입"

    initial_state = {
        "messages": [],
        "topic": topic,
        "perspective_analyses": [],
        "integrated_analysis": "",
    }

    print(f"\n📝 분석 주제: {topic}")
    print("⚙️ 4개 관점에서 병렬 분석 중...")
    print("   - 기술적 관점")
    print("   - 비즈니스 관점")
    print("   - 사용자 관점")
    print("   - 윤리적 관점")

    for event in graph.stream(initial_state, stream_mode="values"):
        messages = event.get("messages", [])
        if messages:
            print(f"  {messages[-1].content}")

    final_state = graph.invoke(initial_state)
    print(f"\n📊 통합 분석:\n{final_state['integrated_analysis'][:1500]}...")


def demo_batch_processing():
    """배치 처리 데모"""
    print("\n" + "=" * 70)
    print("데모 4: 배치 처리 (감성 분석)")
    print("=" * 70)

    # 간단한 배치 처리 그래프
    class BatchState(TypedDict):
        reviews: list[str]
        sentiments: Annotated[list[dict], operator.add]
        summary: str

    def route_to_reviews(state: BatchState) -> list[Send]:
        """리뷰 분배를 위한 라우팅 함수 (conditional edge에서 사용)"""
        reviews = state.get("reviews", [])
        return [
            Send("process_review", {"review_id": i, "text": review})
            for i, review in enumerate(reviews)
        ]

    class ReviewState(TypedDict):
        review_id: int
        text: str

    def process_review(state: ReviewState) -> dict:
        """개별 리뷰 처리"""
        review_id = state.get("review_id", 0)
        text = state.get("text", "")

        response = llm.invoke(
            [
                SystemMessage(
                    content="다음 리뷰의 감성을 분석하세요. 'positive', 'negative', 'neutral' 중 하나와 간단한 이유를 답하세요."
                ),
                HumanMessage(content=text),
            ]
        )

        return {
            "sentiments": [
                {"review_id": review_id, "text": text[:30], "result": response.content}
            ]
        }

    def summarize_batch(state: BatchState) -> dict:
        """배치 요약"""
        sentiments = state.get("sentiments", [])

        positive = sum(1 for s in sentiments if "positive" in s["result"].lower())
        negative = sum(1 for s in sentiments if "negative" in s["result"].lower())
        neutral = len(sentiments) - positive - negative

        return {
            "summary": f"총 {len(sentiments)}개 리뷰 분석 완료\n"
            f"- Positive: {positive}\n"
            f"- Negative: {negative}\n"
            f"- Neutral: {neutral}"
        }

    # 그래프 생성
    graph_builder = StateGraph(BatchState)
    graph_builder.add_node("process_review", process_review)
    graph_builder.add_node("summarize", summarize_batch)

    # START에서 conditional edge를 통해 Send로 리뷰 분배
    graph_builder.add_conditional_edges(START, route_to_reviews)
    graph_builder.add_edge("process_review", "summarize")
    graph_builder.add_edge("summarize", END)

    graph = graph_builder.compile()

    # 테스트 리뷰
    reviews = [
        "이 제품 정말 훌륭합니다! 강력 추천해요.",
        "별로예요. 기대에 못 미쳤습니다.",
        "그냥 보통이에요. 가격 대비 적당합니다.",
        "최고의 구매였어요! 다시 살 의향 있습니다.",
        "실망했습니다. 환불 요청할 예정입니다.",
    ]

    initial_state = {"reviews": reviews, "sentiments": [], "summary": ""}

    print(f"\n📝 리뷰 {len(reviews)}개 배치 처리")

    for event in graph.stream(initial_state, stream_mode="values"):
        sentiments = event.get("sentiments", [])
        if sentiments:
            print(f"  처리됨: {len(sentiments)}개")

    final_state = graph.invoke(initial_state)
    print(f"\n📊 결과:\n{final_state['summary']}")


# =============================================================================
# 메인 실행
# =============================================================================


def main():
    print("=" * 70)
    print("Map-Reduce 패턴 데모")
    print("=" * 70)
    print("\n대량 데이터를 병렬 처리하고 결과를 집계하는 패턴입니다.")

    demos = {
        "1": ("기본 Map-Reduce (정적 Fan-out)", demo_basic_map_reduce),
        "2": ("동적 Map-Reduce (Send API)", demo_dynamic_map_reduce),
        "3": ("다중 관점 병렬 분석", demo_multi_perspective),
        "4": ("배치 처리 (감성 분석)", demo_batch_processing),
        "a": ("전체 실행", None),
    }

    print("\n실행할 데모를 선택하세요:")
    for key, (name, _) in demos.items():
        print(f"  {key}: {name}")

    choice = input("\n선택 (기본값: 1): ").strip() or "1"

    if choice == "a":
        demo_basic_map_reduce()
        demo_dynamic_map_reduce()
        demo_multi_perspective()
        demo_batch_processing()
    elif choice in demos and demos[choice][1]:
        demos[choice][1]()
    else:
        print("잘못된 선택입니다.")


if __name__ == "__main__":
    main()
