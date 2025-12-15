# LangGraph 정석 구현

LangGraph를 사용한 AI 챗봇 및 에이전트 패턴 구현 예제입니다.

## 구현된 패턴 목록

| # | 패턴 | 예제 파일 | 설명 |
|---|------|----------|------|
| 1 | **Sequential Chain** | `01_basic_chat.py`, `07_advanced_patterns.py` | 순차적 노드 실행 |
| 2 | **Conditional Routing** | `05_conditional_edges.py`, `07_advanced_patterns.py` | 조건에 따른 동적 분기 |
| 3 | **Parallel Execution** | `06_complex_multi_agent.py` | 여러 노드 병렬 실행 |
| 4 | **Human-in-the-Loop** | `06_complex_multi_agent.py` | 사람 승인/개입 |
| 5 | **ReAct Pattern** | `08_react_pattern.py` | Reasoning + Acting 사이클 |
| 6 | **Multi-Agent Collaboration** | `06_complex_multi_agent.py` | Supervisor 기반 멀티 에이전트 |
| 7 | **Subgraph Pattern** | `07_advanced_patterns.py` | 모듈화된 서브그래프 |
| 8 | **Memory/State Persistence** | `04_with_checkpointer.py`, `07_advanced_patterns.py` | 체크포인트 및 시간 여행 |

## 프로젝트 구조

```
langgraph-examples/
├── main.py                       # 메인 진입점 (대화형 챗봇)
├── requirements.txt              # 의존성 패키지
├── src/
│   ├── __init__.py
│   ├── state.py                  # State 정의
│   ├── nodes.py                  # 노드 함수들
│   └── graph.py                  # 그래프 구성
├── examples/
│   ├── 01_basic_chat.py          # 기본 채팅
│   ├── 02_multi_turn_chat.py     # 멀티턴 대화
│   ├── 03_streaming.py           # 스트리밍 출력
│   ├── 04_with_checkpointer.py   # 체크포인터 (상태 지속성)
│   ├── 05_conditional_edges.py   # 조건부 엣지
│   ├── 06_complex_multi_agent.py # 멀티 에이전트 시스템
│   ├── 07_advanced_patterns.py   # 고급 패턴 모음
│   └── 08_react_pattern.py       # ReAct 패턴
└── tests/
    └── test_graph.py             # 테스트 코드
```

## 설치

```bash
# 가상환경 생성 및 활성화 (부모 디렉토리 venv 사용)
cd langgraph-examples
source ../venv/bin/activate  # Windows: ..\venv\Scripts\activate

# 의존성 설치
pip install -r requirements.txt
```

## 환경 변수 설정

부모 디렉토리의 `.env` 파일을 사용합니다:

```env
AZURE_OPENAI_API_KEY=your-api-key
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/
AZURE_DEPLOYMENT_NAME=gpt-4o
AZURE_API_VERSION=2025-01-01-preview
```

## 실행 방법

### 대화형 챗봇 실행

```bash
cd langgraph-examples
source ../venv/bin/activate
python main.py
```

### 예제 실행

```bash
# 01. 기본 채팅
python examples/01_basic_chat.py

# 02. 멀티턴 대화
python examples/02_multi_turn_chat.py

# 03. 스트리밍 출력
python examples/03_streaming.py

# 04. 체크포인터 (대화 지속성)
python examples/04_with_checkpointer.py

# 05. 조건부 엣지
python examples/05_conditional_edges.py

# 06. 멀티 에이전트 시스템 (Supervisor 패턴)
python examples/06_complex_multi_agent.py

# 07. 고급 패턴 (서브그래프, Map-Reduce, 재시도 등)
python examples/07_advanced_patterns.py

# 08. ReAct 패턴 (Reasoning + Acting)
python examples/08_react_pattern.py
```

### 테스트 실행

```bash
# pytest 설치 (필요시)
pip install pytest

# 단위 테스트만 실행
pytest tests/ -v -m "not integration"

# 통합 테스트 포함 (API 호출 발생)
pytest tests/ -v
```

## LangGraph 핵심 개념

### 1. State (상태)

```python
from typing import Annotated, TypedDict
from langgraph.graph.message import add_messages

class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
```

- `TypedDict`: 타입 안전성을 위한 상태 정의
- `Annotated` + `add_messages`: 메시지가 누적되도록 reducer 설정

### 2. Node (노드)

```python
def chatbot_node(state: AgentState) -> dict:
    messages = state["messages"]
    response = llm.invoke(messages)
    return {"messages": [response]}
```

- State를 받아 State 업데이트를 반환하는 함수
- 반환값은 State의 일부 키만 포함 가능

### 3. Graph (그래프)

```python
from langgraph.graph import StateGraph, START, END

graph_builder = StateGraph(AgentState)
graph_builder.add_node("chatbot", chatbot_node)
graph_builder.add_edge(START, "chatbot")
graph_builder.add_edge("chatbot", END)
graph = graph_builder.compile()
```

- `StateGraph`: 상태 기반 그래프 빌더
- `add_node()`: 노드 추가
- `add_edge()`: 노드 간 연결
- `add_conditional_edges()`: 조건부 분기
- `compile()`: 실행 가능한 그래프로 컴파일

### 4. 그래프 실행

```python
# 동기 실행
result = graph.invoke({"messages": [HumanMessage(content="안녕")]})

# 스트리밍 실행
for event in graph.stream({"messages": [...]}):
    print(event)
```

## 그래프 흐름

```
┌─────────┐     ┌─────────┐     ┌─────┐
│  START  │ ──▶ │ chatbot │ ──▶ │ END │
└─────────┘     └─────────┘     └─────┘
```

## 확장하기

### 새 노드 추가

1. `src/nodes.py`에 노드 함수 추가
2. `src/graph.py`에서 `add_node()` 및 `add_edge()` 호출

### 조건부 분기 추가

```python
def router(state: AgentState) -> str:
    # 조건에 따라 다음 노드 이름 반환
    return "node_a" if condition else "node_b"

graph_builder.add_conditional_edges(
    "current_node",
    router,
    {"node_a": "node_a", "node_b": "node_b"}
)
```

### 체크포인터 추가 (대화 지속성)

```python
from langgraph.checkpoint.memory import MemorySaver

memory = MemorySaver()
graph = graph_builder.compile(checkpointer=memory)

# thread_id로 대화 세션 구분
config = {"configurable": {"thread_id": "user-123"}}
result = graph.invoke({"messages": [...]}, config=config)
```

## 패턴별 상세 설명

### 1. Sequential Chain (순차 체인)
노드가 순서대로 실행되는 가장 기본적인 패턴입니다.
```
START → Node A → Node B → Node C → END
```

### 2. Conditional Routing (조건부 라우팅)
상태에 따라 다른 노드로 분기합니다.
```
         ┌→ greeting_node ─┐
START ──→│→ question_node ─┼→ END
         └→ other_node ────┘
```

### 3. Parallel Execution (병렬 실행)
여러 노드가 동시에 실행되고 결과가 집계됩니다.
```
       ┌→ Task A ─┐
START ─┼→ Task B ─┼→ Aggregator → END
       └→ Task C ─┘
```

### 4. Human-in-the-Loop (휴먼 개입)
중요한 결정 시점에 사람의 승인을 요청합니다.
```
... → human_review_node → (사용자 승인) → 다음 단계
```

### 5. ReAct Pattern (Reasoning + Acting)
LLM이 생각-행동-관찰 사이클을 반복하며 문제를 해결합니다.
```
┌────────────────────────────────┐
│  Thought → Action → Observation │ (반복)
└────────────────────────────────┘
                ↓
          Final Answer
```

### 6. Multi-Agent Collaboration (멀티 에이전트)
Supervisor가 작업을 분배하고 여러 에이전트가 협업합니다.
```
           ┌→ Researcher ─┐
Supervisor ┼→ Analyst ────┼→ Supervisor (반복)
           └→ Writer ─────┘
```

### 7. Subgraph Pattern (서브그래프)
복잡한 워크플로우를 재사용 가능한 모듈로 분리합니다.
```
Main Graph
    └→ Subgraph (extract → summarize → score)
```

### 8. Memory/State Persistence (상태 지속성)
체크포인터로 상태를 저장하고 시간 여행(Time Travel)이 가능합니다.
```
Step 1 → Step 2 → Step 3
  ↑         ↑        ↑
  └─ 체크포인트 저장 ─┘ (되돌리기 가능)
```

## 참고 자료

- [LangGraph 공식 문서](https://langchain-ai.github.io/langgraph/)
- [LangChain 공식 문서](https://python.langchain.com/)
- [Pydantic AI 비교](../README.md)

## 라이선스

MIT License
