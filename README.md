# LangGraph 정석 구현

LangGraph를 사용한 AI 챗봇 구현 예제입니다.

## 프로젝트 구조

```
LangGraph-test/
├── main.py                    # 메인 진입점 (대화형 챗봇)
├── requirements.txt           # 의존성 패키지
├── .env                       # 환경 변수 (API 키)
├── src/
│   ├── __init__.py
│   ├── state.py              # State 정의
│   ├── nodes.py              # 노드 함수들
│   └── graph.py              # 그래프 구성
├── examples/
│   ├── 01_basic_chat.py      # 기본 채팅
│   ├── 02_multi_turn_chat.py # 멀티턴 대화
│   ├── 03_streaming.py       # 스트리밍 출력
│   ├── 04_with_checkpointer.py # 체크포인터 사용
│   └── 05_conditional_edges.py # 조건부 엣지
└── tests/
    └── test_graph.py         # 테스트 코드
```

## 설치

```bash
# 가상환경 생성 및 활성화
python3 -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 의존성 설치
pip install -r requirements.txt
```

## 환경 변수 설정

`.env` 파일을 생성하고 Azure OpenAI 설정을 추가하세요:

```env
AZURE_OPENAI_API_KEY=your-api-key
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/
AZURE_DEPLOYMENT_NAME=gpt-4o
AZURE_API_VERSION=2025-01-01-preview
```

## 실행 방법

### 대화형 챗봇 실행

```bash
source venv/bin/activate
python main.py
```

### 예제 실행

```bash
# 기본 채팅
python examples/01_basic_chat.py

# 멀티턴 대화
python examples/02_multi_turn_chat.py

# 스트리밍 출력
python examples/03_streaming.py

# 체크포인터 (대화 지속성)
python examples/04_with_checkpointer.py

# 조건부 엣지
python examples/05_conditional_edges.py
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
