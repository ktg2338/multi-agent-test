# Pydantic AI 정석 구현

Pydantic AI를 사용한 구조화된 AI 에이전트 패턴 구현 예제입니다.

## 주요 특징

- **타입 안전성**: Pydantic 모델을 통한 구조화된 출력
- **검증 자동화**: 자동 데이터 검증 및 에러 처리
- **도구 통합**: 커스텀 도구 정의 및 사용
- **의존성 주입**: 런타임 컨텍스트 제공
- **스트리밍**: 실시간 응답 생성
- **대화 메모리**: 대화 히스토리 관리

## 프로젝트 구조

```
pydantic-ai-examples/
├── requirements.txt          # 의존성 패키지
├── src/
│   ├── __init__.py
│   ├── models.py            # Pydantic 모델 정의
│   └── agents.py            # 에이전트 정의
├── examples/
│   ├── 01_simple_qa.py              # 간단한 Q&A
│   ├── 02_search_agent.py           # 검색 에이전트
│   ├── 03_text_analysis.py          # 텍스트 분석
│   ├── 04_task_planning.py          # 작업 계획
│   ├── 05_code_review.py            # 코드 리뷰
│   ├── 06_decision_making.py        # 의사결정
│   ├── 07_streaming_agent.py        # 스트리밍
│   ├── 08_multi_agent_system.py     # 멀티 에이전트
│   ├── 09_dependency_injection.py   # 의존성 주입
│   ├── 10_tool_usage.py             # 커스텀 도구
│   ├── 11_validation_retry.py       # 검증 및 재시도
│   └── 12_conversation_memory.py    # 대화 메모리
└── tests/
```

## 설치

```bash
# 가상환경 생성 및 활성화 (부모 디렉토리 venv 사용)
cd pydantic-ai-examples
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

### 예제 실행

```bash
cd pydantic-ai-examples

# 01. Simple Q&A
python examples/01_simple_qa.py

# 02. Search Agent
python examples/02_search_agent.py

# 03. Text Analysis
python examples/03_text_analysis.py

# 04. Task Planning
python examples/04_task_planning.py

# 05. Code Review
python examples/05_code_review.py

# 06. Decision Making
python examples/06_decision_making.py

# 07. Streaming Agent
python examples/07_streaming_agent.py

# 08. Multi-Agent System
python examples/08_multi_agent_system.py

# 09. Dependency Injection
python examples/09_dependency_injection.py

# 10. Tool Usage
python examples/10_tool_usage.py

# 11. Validation and Retry
python examples/11_validation_retry.py

# 12. Conversation Memory
python examples/12_conversation_memory.py
```

## 구현된 패턴 목록

| # | 패턴 | 예제 파일 | 설명 |
|---|------|----------|------|
| 1 | **Simple Q&A** | `01_simple_qa.py` | 구조화된 응답 생성 |
| 2 | **Search Agent** | `02_search_agent.py` | 검색 결과 구조화 |
| 3 | **Text Analysis** | `03_text_analysis.py` | 감정 분석 및 요약 |
| 4 | **Task Planning** | `04_task_planning.py` | 작업 분해 및 계획 |
| 5 | **Code Review** | `05_code_review.py` | 코드 품질 분석 |
| 6 | **Decision Making** | `06_decision_making.py` | 상황 분석 및 의사결정 |
| 7 | **Streaming** | `07_streaming_agent.py` | 실시간 응답 생성 |
| 8 | **Multi-Agent** | `08_multi_agent_system.py` | 여러 에이전트 협업 |
| 9 | **Dependency Injection** | `09_dependency_injection.py` | 런타임 컨텍스트 제공 |
| 10 | **Tool Usage** | `10_tool_usage.py` | 커스텀 도구 정의 및 사용 |
| 11 | **Validation & Retry** | `11_validation_retry.py` | 자동 검증 및 재시도 |
| 12 | **Conversation Memory** | `12_conversation_memory.py` | 대화 히스토리 관리 |

## Pydantic AI 핵심 개념

### 1. Agent 정의

```python
from pydantic_ai import Agent
from pydantic import BaseModel

class Response(BaseModel):
    answer: str
    confidence: float

agent = Agent(
    model='openai:gpt-4',
    result_type=Response,
    system_prompt="You are a helpful assistant."
)
```

### 2. 구조화된 출력

```python
result = await agent.run("What is the capital of France?")
print(result.data.answer)  # Pydantic 모델로 자동 변환
print(result.data.confidence)
```

### 3. 커스텀 도구

```python
@agent.tool
async def search_web(query: str) -> str:
    """Search the web for information"""
    return f"Results for: {query}"
```

### 4. 의존성 주입

```python
@agent.system_prompt
async def add_context(ctx: RunContext[UserContext]) -> str:
    return f"Current user: {ctx.deps.user_id}"

result = await agent.run("Hello", deps=user_context)
```

### 5. 스트리밍

```python
async with agent.run_stream("Explain AI") as result:
    async for message in result.stream():
        print(message, end='', flush=True)
```

## 패턴별 상세 설명

### 1. Simple Q&A (간단한 질의응답)
구조화된 응답을 생성합니다.
```python
SimpleResponse(answer="Paris", confidence=0.95)
```

### 2. Search Agent (검색 에이전트)
검색 결과를 구조화된 형태로 반환합니다.
```python
SearchResult(
    query="Python libraries",
    results=["NumPy", "Pandas", "Scikit-learn"],
    total_count=3
)
```

### 3. Text Analysis (텍스트 분석)
텍스트를 분석하여 요약, 감정, 태그를 추출합니다.
```python
AnalysisResult(
    summary="...",
    sentiment="positive",
    key_points=[...],
    tags=["AI", "technology"]
)
```

### 4. Task Planning (작업 계획)
복잡한 작업을 하위 작업으로 분해합니다.
```python
TaskDecomposition(
    task="Build web app",
    subtasks=["Setup", "Backend", "Frontend"],
    dependencies=["Database setup required first"]
)
```

### 5. Code Review (코드 리뷰)
코드를 분석하고 개선 제안을 제공합니다.
```python
CodeReview(
    file_path="login.py",
    issues=["SQL injection vulnerability"],
    suggestions=["Use parameterized queries"],
    security_concerns=["Password not hashed"],
    overall_score=65
)
```

### 6. Decision Making (의사결정)
상황을 분석하고 최적의 결정을 제안합니다.
```python
AgentDecision(
    decision="Invest in marketing",
    reasoning="Need customer acquisition",
    next_action="Create marketing campaign",
    confidence=0.85
)
```

### 7. Streaming (스트리밍)
실시간으로 응답을 생성합니다.
```
[Streaming] Neural networks work by...
```

### 8. Multi-Agent System (멀티 에이전트)
여러 에이전트가 협업하여 작업을 수행합니다.
```
Analysis → Planning → Decision
```

### 9. Dependency Injection (의존성 주입)
런타임 컨텍스트를 에이전트에 제공합니다.
```python
DatabaseContext(
    user_id="admin_001",
    permissions=["read", "write"],
    session_id="session_123"
)
```

### 10. Tool Usage (도구 사용)
커스텀 도구를 정의하고 사용합니다.
```python
@agent.tool
async def get_weather(location: str) -> WeatherInfo:
    return WeatherInfo(...)
```

### 11. Validation & Retry (검증 및 재시도)
자동으로 출력을 검증하고 실패 시 재시도합니다.
```python
@field_validator('emails')
def validate_emails(cls, v):
    # 검증 로직
    return v
```

### 12. Conversation Memory (대화 메모리)
대화 히스토리를 관리하고 컨텍스트를 유지합니다.
```python
result = await agent.run(
    user_message,
    message_history=message_history
)
```

## LangGraph vs Pydantic AI 비교

| 특징 | LangGraph | Pydantic AI |
|-----|-----------|-------------|
| **주요 목적** | 복잡한 워크플로우 구성 | 구조화된 출력 생성 |
| **그래프 구조** | 명시적 노드/엣지 | 암시적 (도구 호출) |
| **상태 관리** | TypedDict 기반 State | Pydantic 모델 |
| **타입 안전성** | 부분적 | 완전한 타입 안전성 |
| **검증** | 수동 | 자동 (Pydantic) |
| **도구 사용** | 수동 바인딩 | 데코레이터 기반 |
| **스트리밍** | 지원 | 지원 |
| **체크포인트** | 내장 | 별도 구현 필요 |
| **사용 사례** | 복잡한 멀티 에이전트 | 구조화된 데이터 추출 |

## 언제 어떤 것을 사용할까?

### LangGraph 사용 시기:
- 복잡한 워크플로우 (조건부 분기, 루프)
- 명시적인 상태 관리가 필요할 때
- Human-in-the-Loop 패턴
- 체크포인트/시간 여행 기능

### Pydantic AI 사용 시기:
- 구조화된 데이터 추출
- 타입 안전성이 중요할 때
- 자동 검증이 필요할 때
- 간단한 에이전트 구현

## 테스트

```bash
# 테스트 실행
pytest tests/ -v
```

## 참고 자료

- [Pydantic AI 공식 문서](https://ai.pydantic.dev/)
- [Pydantic 공식 문서](https://docs.pydantic.dev/)
- [LangGraph 비교](../README.md)

## 라이선스

MIT License
