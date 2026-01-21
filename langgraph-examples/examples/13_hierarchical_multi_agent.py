"""
예제 13: Hierarchical Multi-Agent 패턴

계층적 멀티 에이전트는 에이전트들을 계층 구조로 조직하는 패턴입니다:
1. Top-level Supervisor: 전체 작업 조율
2. Mid-level Managers: 특정 도메인/팀 관리
3. Worker Agents: 실제 작업 수행

구조:
┌─────────────────────────────────────────────┐
│              Top Supervisor                 │
│         (전체 프로젝트 관리)                   │
└─────────────┬───────────────┬───────────────┘
              │               │
    ┌─────────▼─────┐   ┌─────▼─────────┐
    │ Research Team │   │ Development   │
    │   Manager     │   │ Team Manager  │
    └───┬───────┬───┘   └───┬───────┬───┘
        │       │           │       │
    ┌───▼──┐ ┌──▼───┐  ┌───▼──┐ ┌──▼───┐
    │Search│ │Analyze│  │ Code │ │ Test │
    │Agent │ │Agent  │  │Agent │ │Agent │
    └──────┘ └───────┘  └──────┘ └──────┘

활용 사례:
- 대규모 프로젝트 관리
- 복잡한 조직 구조 시뮬레이션
- 전문 분야별 에이전트 협업
- 단계적 권한 위임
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
# 상태 정의
# =============================================================================


class TeamResult(TypedDict):
    """팀 작업 결과"""

    team: str
    status: str
    output: str
    workers_used: list[str]


class HierarchicalState(TypedDict):
    """계층적 멀티 에이전트 상태"""

    messages: Annotated[list[BaseMessage], add_messages]
    # 원본 프로젝트 요청
    project_request: str
    # Top Supervisor의 계획
    project_plan: str
    # 현재 활성 팀
    active_team: str
    # 각 팀의 결과
    team_results: Annotated[list[TeamResult], operator.add]
    # 최종 산출물
    final_deliverable: str
    # 프로젝트 상태
    project_status: str  # "planning", "executing", "reviewing", "completed"
    # 반복 카운터
    iteration: int


# =============================================================================
# Worker 에이전트 정의
# =============================================================================


# --- Research Team Workers ---
def search_agent(query: str) -> str:
    """검색 에이전트: 정보 검색 담당"""
    response = llm.invoke(
        [
            SystemMessage(
                content="""당신은 정보 검색 전문가입니다.
주어진 주제에 대해 관련 정보를 검색하고 정리하세요.
실제 검색을 시뮬레이션하여 관련 정보를 제공하세요."""
            ),
            HumanMessage(content=f"검색 요청: {query}"),
        ]
    )
    return f"[Search Agent]\n{response.content}"


def analysis_agent(data: str) -> str:
    """분석 에이전트: 데이터 분석 담당"""
    response = llm.invoke(
        [
            SystemMessage(
                content="""당신은 데이터 분석 전문가입니다.
주어진 정보를 분석하고 인사이트를 도출하세요.
- 패턴 식별
- 트렌드 분석
- 핵심 발견 사항"""
            ),
            HumanMessage(content=f"분석 요청:\n{data}"),
        ]
    )
    return f"[Analysis Agent]\n{response.content}"


# --- Development Team Workers ---
def architect_agent(requirements: str) -> str:
    """아키텍트 에이전트: 설계 담당"""
    response = llm.invoke(
        [
            SystemMessage(
                content="""당신은 소프트웨어 아키텍트입니다.
주어진 요구사항에 대한 시스템 설계를 작성하세요.
- 컴포넌트 구조
- 데이터 흐름
- 기술 스택 선택"""
            ),
            HumanMessage(content=f"설계 요청:\n{requirements}"),
        ]
    )
    return f"[Architect Agent]\n{response.content}"


def code_agent(spec: str) -> str:
    """코드 에이전트: 구현 담당"""
    response = llm.invoke(
        [
            SystemMessage(
                content="""당신은 시니어 개발자입니다.
주어진 스펙에 따라 코드를 작성하세요.
- 클린 코드 원칙 준수
- 적절한 에러 처리
- 주석 포함"""
            ),
            HumanMessage(content=f"구현 요청:\n{spec}"),
        ]
    )
    return f"[Code Agent]\n{response.content}"


def test_agent(code: str) -> str:
    """테스트 에이전트: 테스트 담당"""
    response = llm.invoke(
        [
            SystemMessage(
                content="""당신은 QA 엔지니어입니다.
주어진 코드/기능에 대한 테스트 계획과 테스트 케이스를 작성하세요.
- 단위 테스트
- 통합 테스트
- 엣지 케이스"""
            ),
            HumanMessage(content=f"테스트 요청:\n{code}"),
        ]
    )
    return f"[Test Agent]\n{response.content}"


# --- Documentation Team Workers ---
def technical_writer_agent(content: str) -> str:
    """테크니컬 라이터: 기술 문서 작성"""
    response = llm.invoke(
        [
            SystemMessage(
                content="""당신은 테크니컬 라이터입니다.
주어진 내용을 바탕으로 명확한 기술 문서를 작성하세요.
- 구조화된 형식
- 명확한 설명
- 예제 포함"""
            ),
            HumanMessage(content=f"문서화 요청:\n{content}"),
        ]
    )
    return f"[Technical Writer]\n{response.content}"


def review_agent(document: str) -> str:
    """리뷰 에이전트: 문서 검토"""
    response = llm.invoke(
        [
            SystemMessage(
                content="""당신은 기술 문서 리뷰어입니다.
주어진 문서를 검토하고 피드백을 제공하세요.
- 정확성 검증
- 명확성 평가
- 개선 제안"""
            ),
            HumanMessage(content=f"검토 요청:\n{document}"),
        ]
    )
    return f"[Review Agent]\n{response.content}"


# =============================================================================
# Team Manager 노드
# =============================================================================


class ResearchTeamState(TypedDict):
    """Research Team 내부 상태"""

    task: str
    search_result: str
    analysis_result: str
    team_output: str


def research_team_manager(state: HierarchicalState) -> dict:
    """
    Research Team Manager
    검색과 분석 작업을 조율
    """
    project_plan = state.get("project_plan", "")
    team_results = state.get("team_results", [])

    # 팀 매니저의 작업 계획
    manager_prompt = f"""당신은 Research Team의 매니저입니다.

프로젝트 계획:
{project_plan}

이전 결과:
{[r for r in team_results if r.get('team') != 'research']}

Research Team의 작업을 수행하세요:
1. 필요한 정보를 검색합니다
2. 검색 결과를 분석합니다
3. 팀의 결과물을 정리합니다

검색할 주제와 분석 방향을 결정하세요."""

    manager_response = llm.invoke(
        [
            SystemMessage(content="당신은 Research Team 매니저입니다."),
            HumanMessage(content=manager_prompt),
        ]
    )

    # Worker들에게 작업 위임
    search_result = search_agent(manager_response.content)
    analysis_result = analysis_agent(search_result)

    # 팀 결과 종합
    team_output = f"""## Research Team 결과

### 검색 결과
{search_result}

### 분석 결과
{analysis_result}
"""

    return {
        "team_results": [
            TeamResult(
                team="research",
                status="completed",
                output=team_output,
                workers_used=["search_agent", "analysis_agent"],
            )
        ],
        "messages": [AIMessage(content="[Research Team] 작업 완료")],
    }


def development_team_manager(state: HierarchicalState) -> dict:
    """
    Development Team Manager
    설계, 구현, 테스트 작업을 조율
    """
    project_plan = state.get("project_plan", "")
    team_results = state.get("team_results", [])

    # Research Team의 결과 활용
    research_output = ""
    for result in team_results:
        if result.get("team") == "research":
            research_output = result.get("output", "")

    manager_prompt = f"""당신은 Development Team의 매니저입니다.

프로젝트 계획:
{project_plan}

Research Team 결과:
{research_output[:1000]}

Development Team의 작업을 수행하세요:
1. 시스템 아키텍처를 설계합니다
2. 핵심 기능을 구현합니다
3. 테스트를 수행합니다

구현 범위와 우선순위를 결정하세요."""

    manager_response = llm.invoke(
        [
            SystemMessage(content="당신은 Development Team 매니저입니다."),
            HumanMessage(content=manager_prompt),
        ]
    )

    # Worker들에게 작업 위임
    architecture = architect_agent(manager_response.content)
    implementation = code_agent(architecture)
    test_results = test_agent(implementation)

    team_output = f"""## Development Team 결과

### 아키텍처 설계
{architecture}

### 구현
{implementation}

### 테스트 결과
{test_results}
"""

    return {
        "team_results": [
            TeamResult(
                team="development",
                status="completed",
                output=team_output,
                workers_used=["architect_agent", "code_agent", "test_agent"],
            )
        ],
        "messages": [AIMessage(content="[Development Team] 작업 완료")],
    }


def documentation_team_manager(state: HierarchicalState) -> dict:
    """
    Documentation Team Manager
    문서화 작업을 조율
    """
    project_plan = state.get("project_plan", "")
    team_results = state.get("team_results", [])

    # 다른 팀들의 결과 수집
    all_outputs = "\n\n".join(
        f"=== {r['team']} ===\n{r['output'][:500]}..." for r in team_results
    )

    manager_prompt = f"""당신은 Documentation Team의 매니저입니다.

프로젝트 계획:
{project_plan}

다른 팀 결과:
{all_outputs}

Documentation Team의 작업을 수행하세요:
1. 기술 문서를 작성합니다
2. 문서를 검토합니다

문서화 범위와 형식을 결정하세요."""

    manager_response = llm.invoke(
        [
            SystemMessage(content="당신은 Documentation Team 매니저입니다."),
            HumanMessage(content=manager_prompt),
        ]
    )

    # Worker들에게 작업 위임
    documentation = technical_writer_agent(all_outputs)
    review = review_agent(documentation)

    team_output = f"""## Documentation Team 결과

### 기술 문서
{documentation}

### 리뷰 결과
{review}
"""

    return {
        "team_results": [
            TeamResult(
                team="documentation",
                status="completed",
                output=team_output,
                workers_used=["technical_writer_agent", "review_agent"],
            )
        ],
        "messages": [AIMessage(content="[Documentation Team] 작업 완료")],
    }


# =============================================================================
# Top Supervisor 노드
# =============================================================================


def top_supervisor_planner(state: HierarchicalState) -> dict:
    """
    Top Supervisor: 프로젝트 계획 수립
    """
    project_request = state.get("project_request", "")

    planning_prompt = f"""당신은 프로젝트의 Top Supervisor입니다.

프로젝트 요청:
{project_request}

다음 팀들을 관리합니다:
1. Research Team: 정보 검색 및 분석
2. Development Team: 설계, 구현, 테스트
3. Documentation Team: 문서화

프로젝트 계획을 수립하세요:
- 프로젝트 목표
- 각 팀의 역할과 책임
- 작업 순서 및 의존성
- 예상 산출물"""

    response = llm.invoke(
        [
            SystemMessage(content="당신은 경험 많은 프로젝트 매니저입니다."),
            HumanMessage(content=planning_prompt),
        ]
    )

    return {
        "project_plan": response.content,
        "project_status": "executing",
        "messages": [AIMessage(content="[Top Supervisor] 프로젝트 계획 수립 완료")],
    }


def top_supervisor_coordinator(state: HierarchicalState) -> dict:
    """
    Top Supervisor: 팀 작업 조율 및 다음 팀 결정
    """
    project_plan = state.get("project_plan", "")
    team_results = state.get("team_results", [])
    iteration = state.get("iteration", 0)

    completed_teams = [r["team"] for r in team_results]

    # 다음 팀 결정
    coordination_prompt = f"""당신은 Top Supervisor입니다.

프로젝트 계획:
{project_plan}

완료된 팀: {completed_teams}
현재 반복: {iteration}

다음에 어떤 팀이 작업해야 하는지 결정하세요.
선택지:
- research: Research Team (아직 안 했으면)
- development: Development Team (research 완료 후)
- documentation: Documentation Team (development 완료 후)
- complete: 모든 작업 완료

팀 이름만 응답하세요."""

    response = llm.invoke(
        [
            SystemMessage(content="당신은 프로젝트 조율자입니다."),
            HumanMessage(content=coordination_prompt),
        ]
    )

    next_team = response.content.strip().lower()

    # 유효성 검증
    valid_teams = ["research", "development", "documentation", "complete"]
    if next_team not in valid_teams:
        # 기본 순서 적용
        if "research" not in completed_teams:
            next_team = "research"
        elif "development" not in completed_teams:
            next_team = "development"
        elif "documentation" not in completed_teams:
            next_team = "documentation"
        else:
            next_team = "complete"

    return {
        "active_team": next_team,
        "iteration": iteration + 1,
        "messages": [AIMessage(content=f"[Top Supervisor] 다음 팀: {next_team}")],
    }


def top_supervisor_finalizer(state: HierarchicalState) -> dict:
    """
    Top Supervisor: 최종 산출물 정리
    """
    project_request = state.get("project_request", "")
    team_results = state.get("team_results", [])

    # 모든 팀 결과 종합
    all_results = "\n\n".join(
        f"{'='*50}\n{r['team'].upper()} TEAM\n{'='*50}\n{r['output']}"
        for r in team_results
    )

    final_prompt = f"""당신은 Top Supervisor입니다.

원본 프로젝트 요청:
{project_request}

모든 팀의 작업 결과:
{all_results}

최종 프로젝트 산출물을 정리하세요:
1. 프로젝트 요약
2. 주요 성과
3. 각 팀의 기여
4. 다음 단계 제안"""

    response = llm.invoke(
        [
            SystemMessage(content="당신은 프로젝트 총괄 매니저입니다."),
            HumanMessage(content=final_prompt),
        ]
    )

    return {
        "final_deliverable": response.content,
        "project_status": "completed",
        "messages": [AIMessage(content="[Top Supervisor] 프로젝트 완료")],
    }


# =============================================================================
# 라우팅 함수
# =============================================================================


def route_to_team(
    state: HierarchicalState,
) -> Literal["research_team", "development_team", "documentation_team", "finalizer"]:
    """활성 팀으로 라우팅"""
    active_team = state.get("active_team", "")

    if active_team == "research":
        return "research_team"
    elif active_team == "development":
        return "development_team"
    elif active_team == "documentation":
        return "documentation_team"
    else:
        return "finalizer"


def check_project_status(state: HierarchicalState) -> Literal["coordinator", "finalizer"]:
    """프로젝트 상태 확인"""
    team_results = state.get("team_results", [])
    iteration = state.get("iteration", 0)

    completed_teams = set(r["team"] for r in team_results)
    required_teams = {"research", "development", "documentation"}

    if required_teams.issubset(completed_teams) or iteration >= 5:
        return "finalizer"

    return "coordinator"


# =============================================================================
# 그래프 생성
# =============================================================================


def create_hierarchical_graph():
    """계층적 멀티 에이전트 그래프 생성"""

    graph_builder = StateGraph(HierarchicalState)

    # Top Supervisor 노드
    graph_builder.add_node("planner", top_supervisor_planner)
    graph_builder.add_node("coordinator", top_supervisor_coordinator)
    graph_builder.add_node("finalizer", top_supervisor_finalizer)

    # Team Manager 노드
    graph_builder.add_node("research_team", research_team_manager)
    graph_builder.add_node("development_team", development_team_manager)
    graph_builder.add_node("documentation_team", documentation_team_manager)

    # 엣지 설정
    # 시작 -> 계획 수립
    graph_builder.add_edge(START, "planner")

    # 계획 -> 조율
    graph_builder.add_edge("planner", "coordinator")

    # 조율 -> 팀 선택
    graph_builder.add_conditional_edges(
        "coordinator",
        route_to_team,
        {
            "research_team": "research_team",
            "development_team": "development_team",
            "documentation_team": "documentation_team",
            "finalizer": "finalizer",
        },
    )

    # 각 팀 완료 후 상태 확인
    graph_builder.add_conditional_edges(
        "research_team",
        check_project_status,
        {"coordinator": "coordinator", "finalizer": "finalizer"},
    )
    graph_builder.add_conditional_edges(
        "development_team",
        check_project_status,
        {"coordinator": "coordinator", "finalizer": "finalizer"},
    )
    graph_builder.add_conditional_edges(
        "documentation_team",
        check_project_status,
        {"coordinator": "coordinator", "finalizer": "finalizer"},
    )

    # 최종 -> 종료
    graph_builder.add_edge("finalizer", END)

    memory = MemorySaver()
    return graph_builder.compile(checkpointer=memory)


# =============================================================================
# 서브그래프를 사용한 더 깊은 계층 구조
# =============================================================================


def create_research_subgraph():
    """Research Team 서브그래프"""

    class ResearchSubState(TypedDict):
        task: str
        search_results: Annotated[list[str], operator.add]
        analysis: str
        final_output: str

    def search_node(state: ResearchSubState) -> dict:
        task = state.get("task", "")
        result = search_agent(task)
        return {"search_results": [result]}

    def analyze_node(state: ResearchSubState) -> dict:
        results = state.get("search_results", [])
        combined = "\n".join(results)
        analysis = analysis_agent(combined)
        return {"analysis": analysis}

    def summarize_node(state: ResearchSubState) -> dict:
        analysis = state.get("analysis", "")
        return {"final_output": f"Research Summary:\n{analysis}"}

    builder = StateGraph(ResearchSubState)
    builder.add_node("search", search_node)
    builder.add_node("analyze", analyze_node)
    builder.add_node("summarize", summarize_node)

    builder.add_edge(START, "search")
    builder.add_edge("search", "analyze")
    builder.add_edge("analyze", "summarize")
    builder.add_edge("summarize", END)

    return builder.compile()


def create_development_subgraph():
    """Development Team 서브그래프"""

    class DevSubState(TypedDict):
        requirements: str
        architecture: str
        code: str
        tests: str
        final_output: str

    def design_node(state: DevSubState) -> dict:
        reqs = state.get("requirements", "")
        arch = architect_agent(reqs)
        return {"architecture": arch}

    def implement_node(state: DevSubState) -> dict:
        arch = state.get("architecture", "")
        code = code_agent(arch)
        return {"code": code}

    def test_node(state: DevSubState) -> dict:
        code = state.get("code", "")
        tests = test_agent(code)
        return {"tests": tests}

    def package_node(state: DevSubState) -> dict:
        return {
            "final_output": f"Development Package:\n"
            f"Architecture: {state.get('architecture', '')[:200]}...\n"
            f"Code: {state.get('code', '')[:200]}...\n"
            f"Tests: {state.get('tests', '')[:200]}..."
        }

    builder = StateGraph(DevSubState)
    builder.add_node("design", design_node)
    builder.add_node("implement", implement_node)
    builder.add_node("test", test_node)
    builder.add_node("package", package_node)

    builder.add_edge(START, "design")
    builder.add_edge("design", "implement")
    builder.add_edge("implement", "test")
    builder.add_edge("test", "package")
    builder.add_edge("package", END)

    return builder.compile()


# =============================================================================
# 실행 함수
# =============================================================================


def run_hierarchical_project(project_request: str, verbose: bool = True) -> str:
    """계층적 멀티 에이전트 프로젝트 실행"""

    graph = create_hierarchical_graph()
    config = {"configurable": {"thread_id": "hierarchical-project-1"}}

    initial_state = {
        "messages": [],
        "project_request": project_request,
        "project_plan": "",
        "active_team": "",
        "team_results": [],
        "final_deliverable": "",
        "project_status": "planning",
        "iteration": 0,
    }

    if verbose:
        print(f"\n{'='*70}")
        print("🏢 계층적 멀티 에이전트 프로젝트 시작")
        print("=" * 70)
        print(f"\n📋 프로젝트 요청:\n{project_request}")
        print("\n" + "-" * 70)

    # 실행
    for event in graph.stream(initial_state, config, stream_mode="values"):
        if verbose:
            messages = event.get("messages", [])
            if messages:
                print(f"\n{messages[-1].content}")

            # 팀 결과 출력
            results = event.get("team_results", [])
            if results:
                latest = results[-1]
                print(f"   └─ Workers: {', '.join(latest.get('workers_used', []))}")

    # 최종 결과
    final_state = graph.get_state(config)

    if verbose:
        print(f"\n{'='*70}")
        print("✅ 프로젝트 완료")
        print("=" * 70)
        print(f"\n{final_state.values.get('final_deliverable', '')}")

        # 통계
        print(f"\n{'='*70}")
        print("📊 프로젝트 통계")
        print("-" * 70)
        team_results = final_state.values.get("team_results", [])
        for result in team_results:
            print(f"  • {result['team'].upper()} Team: {result['status']}")
            print(f"    Workers: {', '.join(result['workers_used'])}")
        print(f"  • Total Iterations: {final_state.values.get('iteration', 0)}")

    return final_state.values.get("final_deliverable", "")


def demo_simple_hierarchy():
    """단순 계층 구조 데모"""
    print("\n" + "=" * 70)
    print("데모 1: 기본 계층적 멀티 에이전트")
    print("=" * 70)

    project = """
    AI 기반 고객 서비스 챗봇 개발 프로젝트

    요구사항:
    - 자연어 이해 및 응답 생성
    - FAQ 자동 응답
    - 상담원 연결 기능
    - 대화 이력 관리
    """

    run_hierarchical_project(project)


def demo_with_subgraphs():
    """서브그래프를 활용한 깊은 계층 구조 데모"""
    print("\n" + "=" * 70)
    print("데모 2: 서브그래프 활용 (Deep Hierarchy)")
    print("=" * 70)

    # 서브그래프 생성
    research_graph = create_research_subgraph()
    dev_graph = create_development_subgraph()

    # Research 실행
    print("\n📚 Research Team 서브그래프 실행")
    research_result = research_graph.invoke(
        {
            "task": "AI 챗봇 기술 동향 조사",
            "search_results": [],
            "analysis": "",
            "final_output": "",
        }
    )
    print(f"   결과: {research_result['final_output'][:200]}...")

    # Development 실행
    print("\n💻 Development Team 서브그래프 실행")
    dev_result = dev_graph.invoke(
        {
            "requirements": f"챗봇 구현\n{research_result['final_output'][:500]}",
            "architecture": "",
            "code": "",
            "tests": "",
            "final_output": "",
        }
    )
    print(f"   결과: {dev_result['final_output'][:200]}...")


def demo_custom_project():
    """사용자 정의 프로젝트"""
    print("\n" + "=" * 70)
    print("데모 3: 사용자 정의 프로젝트")
    print("=" * 70)

    project = input("\n프로젝트 요청을 입력하세요:\n> ").strip()
    if not project:
        project = "모바일 앱용 사용자 인증 시스템 개발"

    run_hierarchical_project(project)


# =============================================================================
# 메인 실행
# =============================================================================


def main():
    print("=" * 70)
    print("Hierarchical Multi-Agent 패턴 데모")
    print("=" * 70)
    print(
        """
계층 구조:
┌─────────────────────────────────────────────┐
│              Top Supervisor                 │
│         (프로젝트 계획 및 조율)               │
└─────────────┬───────────────┬───────────────┘
              │               │               │
    ┌─────────▼─────┐ ┌───────▼─────┐ ┌───────▼───────┐
    │   Research    │ │ Development │ │ Documentation │
    │     Team      │ │    Team     │ │     Team      │
    └───┬───────┬───┘ └──┬────┬────┘ └───┬───────┬───┘
        │       │        │    │    │     │       │
      Search  Analyze  Arch  Code Test  Writer Review
    """
    )

    demos = {
        "1": ("기본 계층적 멀티 에이전트", demo_simple_hierarchy),
        "2": ("서브그래프 활용 (Deep)", demo_with_subgraphs),
        "3": ("사용자 정의 프로젝트", demo_custom_project),
        "a": ("전체 실행 (3번 제외)", None),
    }

    print("\n실행할 데모를 선택하세요:")
    for key, (name, _) in demos.items():
        print(f"  {key}: {name}")

    choice = input("\n선택 (기본값: 1): ").strip() or "1"

    if choice == "a":
        demo_simple_hierarchy()
        demo_with_subgraphs()
    elif choice in demos and demos[choice][1]:
        demos[choice][1]()
    else:
        print("잘못된 선택입니다.")


if __name__ == "__main__":
    main()
