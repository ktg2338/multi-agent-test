"""
Pydantic models for structured outputs
"""
from pydantic import BaseModel, Field
from typing import List, Optional
from datetime import datetime


class SimpleResponse(BaseModel):
    """간단한 응답 모델"""
    answer: str = Field(description="답변 내용")
    confidence: float = Field(ge=0.0, le=1.0, description="신뢰도 (0-1)")


class SearchResult(BaseModel):
    """검색 결과 모델"""
    query: str = Field(description="검색 쿼리")
    results: List[str] = Field(description="검색 결과 목록")
    total_count: int = Field(ge=0, description="총 결과 개수")


class AnalysisResult(BaseModel):
    """분석 결과 모델"""
    summary: str = Field(description="요약")
    key_points: List[str] = Field(description="핵심 포인트")
    sentiment: str = Field(description="감정 분석 결과")
    tags: List[str] = Field(description="태그 목록")


class TaskDecomposition(BaseModel):
    """작업 분해 모델"""
    task: str = Field(description="원본 작업")
    subtasks: List[str] = Field(description="하위 작업 목록")
    dependencies: List[str] = Field(default_factory=list, description="의존성")
    estimated_time: Optional[str] = Field(None, description="예상 소요 시간")


class CodeReview(BaseModel):
    """코드 리뷰 모델"""
    file_path: str = Field(description="파일 경로")
    issues: List[str] = Field(default_factory=list, description="발견된 이슈")
    suggestions: List[str] = Field(default_factory=list, description="개선 제안")
    security_concerns: List[str] = Field(default_factory=list, description="보안 우려사항")
    overall_score: int = Field(ge=0, le=100, description="전체 점수 (0-100)")


class ConversationHistory(BaseModel):
    """대화 히스토리 모델"""
    user_id: str = Field(description="사용자 ID")
    messages: List[dict] = Field(default_factory=list, description="메시지 목록")
    created_at: datetime = Field(default_factory=datetime.now, description="생성 시간")
    updated_at: datetime = Field(default_factory=datetime.now, description="업데이트 시간")


class AgentDecision(BaseModel):
    """에이전트 의사결정 모델"""
    decision: str = Field(description="결정 내용")
    reasoning: str = Field(description="결정 이유")
    next_action: str = Field(description="다음 행동")
    confidence: float = Field(ge=0.0, le=1.0, description="신뢰도")
    metadata: dict = Field(default_factory=dict, description="추가 메타데이터")
