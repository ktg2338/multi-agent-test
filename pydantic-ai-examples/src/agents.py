"""
Pydantic AI Agents with structured outputs
"""
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIModel
from dotenv import load_dotenv
import os
from .models import (
    SimpleResponse,
    SearchResult,
    AnalysisResult,
    TaskDecomposition,
    CodeReview,
    AgentDecision
)

load_dotenv()


def get_azure_model():
    """Azure OpenAI 모델 생성"""
    return OpenAIModel(
        model_name=os.getenv("AZURE_DEPLOYMENT_NAME", "gpt-4o"),
        api_key=os.getenv("AZURE_OPENAI_API_KEY"),
        base_url=f"{os.getenv('AZURE_OPENAI_ENDPOINT')}openai/deployments/{os.getenv('AZURE_DEPLOYMENT_NAME')}",
        http_client=None,
    )


# 1. Simple Q&A Agent
simple_agent = Agent(
    model=get_azure_model(),
    result_type=SimpleResponse,
    system_prompt=(
        "You are a helpful assistant. "
        "Provide clear answers with a confidence score."
    ),
)


# 2. Search Agent
search_agent = Agent(
    model=get_azure_model(),
    result_type=SearchResult,
    system_prompt=(
        "You are a search assistant. "
        "When given a query, return simulated search results."
    ),
)


# 3. Analysis Agent
analysis_agent = Agent(
    model=get_azure_model(),
    result_type=AnalysisResult,
    system_prompt=(
        "You are an analytical assistant. "
        "Analyze the given text and extract summary, key points, sentiment, and tags."
    ),
)


# 4. Task Planning Agent
task_planning_agent = Agent(
    model=get_azure_model(),
    result_type=TaskDecomposition,
    system_prompt=(
        "You are a task planning assistant. "
        "Break down complex tasks into smaller, manageable subtasks."
    ),
)


# 5. Code Review Agent
code_review_agent = Agent(
    model=get_azure_model(),
    result_type=CodeReview,
    system_prompt=(
        "You are a code review assistant. "
        "Review code for issues, suggest improvements, and identify security concerns. "
        "Provide an overall score from 0 to 100."
    ),
)


# 6. Decision Making Agent
decision_agent = Agent(
    model=get_azure_model(),
    result_type=AgentDecision,
    system_prompt=(
        "You are a decision-making assistant. "
        "Analyze situations and make reasoned decisions with clear next actions."
    ),
)
