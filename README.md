# LangGraph & Pydantic AI 정석 구현

LangGraph와 Pydantic AI를 사용한 AI 챗봇 및 에이전트 패턴 구현 예제입니다.

## 프로젝트 개요

이 저장소는 두 가지 주요 AI 프레임워크의 구현 예제를 포함합니다:

1. **LangGraph**: 복잡한 워크플로우와 멀티 에이전트 시스템
2. **Pydantic AI**: 구조화된 출력과 타입 안전한 에이전트

## 프로젝트 구조

```
LangGraph-test/
├── .env                          # 환경 변수 (API 키)
├── venv/                         # 공유 가상환경
│
├── langgraph-examples/           # LangGraph 예제
│   ├── README.md                 # LangGraph 문서
│   ├── requirements.txt          # LangGraph 의존성
│   ├── main.py                   # 메인 진입점 (대화형 챗봇)
│   ├── src/
│   │   ├── __init__.py
│   │   ├── state.py              # State 정의
│   │   ├── nodes.py              # 노드 함수들
│   │   └── graph.py              # 그래프 구성
│   ├── examples/
│   │   ├── 01_basic_chat.py      # 기본 채팅
│   │   ├── 02_multi_turn_chat.py # 멀티턴 대화
│   │   ├── 03_streaming.py       # 스트리밍 출력
│   │   ├── 04_with_checkpointer.py # 체크포인터
│   │   ├── 05_conditional_edges.py # 조건부 엣지
│   │   ├── 06_complex_multi_agent.py # 멀티 에이전트
│   │   ├── 07_advanced_patterns.py # 고급 패턴
│   │   └── 08_react_pattern.py   # ReAct 패턴
│   └── tests/
│       └── test_graph.py         # 테스트 코드
│
└── pydantic-ai-examples/         # Pydantic AI 예제
    ├── README.md                 # Pydantic AI 문서
    ├── requirements.txt          # Pydantic AI 의존성
    ├── src/
    │   ├── __init__.py
    │   ├── models.py             # Pydantic 모델
    │   └── agents.py             # 에이전트 정의
    └── examples/
        ├── 01_simple_qa.py       # 간단한 Q&A
        ├── 02_search_agent.py    # 검색 에이전트
        ├── 03_text_analysis.py   # 텍스트 분석
        ├── 04_task_planning.py   # 작업 계획
        ├── 05_code_review.py     # 코드 리뷰
        ├── 06_decision_making.py # 의사결정
        ├── 07_streaming_agent.py # 스트리밍
        ├── 08_multi_agent_system.py    # 멀티 에이전트
        ├── 09_dependency_injection.py  # 의존성 주입
        ├── 10_tool_usage.py      # 커스텀 도구
        ├── 11_validation_retry.py      # 검증 및 재시도
        └── 12_conversation_memory.py   # 대화 메모리
```

## 설치

```bash
# 프로젝트 루트에서 가상환경 생성 및 활성화
python3 -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# LangGraph 의존성 설치
cd langgraph-examples
pip install -r requirements.txt

# Pydantic AI 의존성 설치
cd ../pydantic-ai-examples
pip install -r requirements.txt
```

## 환경 변수 설정

프로젝트 루트에 `.env` 파일을 생성하고 Azure OpenAI 설정을 추가하세요:

```env
AZURE_OPENAI_API_KEY=your-api-key
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/
AZURE_DEPLOYMENT_NAME=gpt-4o
AZURE_API_VERSION=2025-01-01-preview
```

## 실행 방법

### LangGraph 예제 실행

```bash
cd langgraph-examples
source ../venv/bin/activate

# 대화형 챗봇
python main.py

# 예제 실행
python examples/01_basic_chat.py
python examples/08_react_pattern.py
```

자세한 내용은 [langgraph-examples/README.md](langgraph-examples/README.md)를 참조하세요.

### Pydantic AI 예제 실행

```bash
cd pydantic-ai-examples
source ../venv/bin/activate

# 예제 실행
python examples/01_simple_qa.py
python examples/10_tool_usage.py
```

자세한 내용은 [pydantic-ai-examples/README.md](pydantic-ai-examples/README.md)를 참조하세요.

---

# LangGraph vs Pydantic AI 비교

## 주요 차이점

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
- ReAct 패턴, Supervisor 패턴 등
- 멀티 에이전트 협업 시스템

### Pydantic AI 사용 시기:
- 구조화된 데이터 추출
- 타입 안전성이 중요할 때
- 자동 검증이 필요할 때
- 간단한 에이전트 구현
- API 응답 형식이 정해진 경우
- 빠른 프로토타이핑

## LangGraph 구현 패턴 (8개)

| # | 패턴 | 설명 |
|---|------|------|
| 1 | **Sequential Chain** | 순차적 노드 실행 |
| 2 | **Conditional Routing** | 조건에 따른 동적 분기 |
| 3 | **Parallel Execution** | 여러 노드 병렬 실행 |
| 4 | **Human-in-the-Loop** | 사람 승인/개입 |
| 5 | **ReAct Pattern** | Reasoning + Acting 사이클 |
| 6 | **Multi-Agent Collaboration** | Supervisor 기반 멀티 에이전트 |
| 7 | **Subgraph Pattern** | 모듈화된 서브그래프 |
| 8 | **Memory/State Persistence** | 체크포인트 및 시간 여행 |

## Pydantic AI 구현 패턴 (12개)

| # | 패턴 | 설명 |
|---|------|------|
| 1 | **Simple Q&A** | 구조화된 응답 생성 |
| 2 | **Search Agent** | 검색 결과 구조화 |
| 3 | **Text Analysis** | 감정 분석 및 요약 |
| 4 | **Task Planning** | 작업 분해 및 계획 |
| 5 | **Code Review** | 코드 품질 분석 |
| 6 | **Decision Making** | 상황 분석 및 의사결정 |
| 7 | **Streaming** | 실시간 응답 생성 |
| 8 | **Multi-Agent** | 여러 에이전트 협업 |
| 9 | **Dependency Injection** | 런타임 컨텍스트 제공 |
| 10 | **Tool Usage** | 커스텀 도구 정의 및 사용 |
| 11 | **Validation & Retry** | 자동 검증 및 재시도 |
| 12 | **Conversation Memory** | 대화 히스토리 관리 |

---

## 참고 자료

- [LangGraph 공식 문서](https://langchain-ai.github.io/langgraph/)
- [Pydantic AI 공식 문서](https://ai.pydantic.dev/)
- [LangChain 공식 문서](https://python.langchain.com/)

## 라이선스

MIT License
