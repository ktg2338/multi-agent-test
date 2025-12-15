"""
Example 10: Agent with Custom Tools
커스텀 도구를 사용하는 에이전트
"""
import asyncio
import sys
sys.path.append('..')

from pydantic import BaseModel, Field
from pydantic_ai import Agent, RunContext
from src.agents import get_azure_model
from datetime import datetime
import random


class WeatherInfo(BaseModel):
    """날씨 정보"""
    location: str
    temperature: float
    condition: str
    humidity: int
    timestamp: str


class CalculationResult(BaseModel):
    """계산 결과"""
    query: str
    result: float
    steps: list[str]


class ToolResponse(BaseModel):
    """도구 실행 결과"""
    answer: str
    tools_used: list[str] = Field(default_factory=list)
    data: dict = Field(default_factory=dict)


# Create agent with tools
tool_agent = Agent(
    model=get_azure_model(),
    result_type=ToolResponse,
    system_prompt=(
        "You are a helpful assistant with access to weather and calculator tools. "
        "Use the tools when needed to answer user queries accurately."
    ),
)


@tool_agent.tool
async def get_weather(ctx: RunContext[None], location: str) -> WeatherInfo:
    """
    Get current weather for a location.

    Args:
        location: City name or location to get weather for
    """
    # Simulate weather API call
    await asyncio.sleep(0.5)

    return WeatherInfo(
        location=location,
        temperature=round(random.uniform(15, 30), 1),
        condition=random.choice(["Sunny", "Cloudy", "Rainy", "Partly Cloudy"]),
        humidity=random.randint(40, 80),
        timestamp=datetime.now().isoformat()
    )


@tool_agent.tool
async def calculate(ctx: RunContext[None], expression: str) -> CalculationResult:
    """
    Perform mathematical calculations.

    Args:
        expression: Math expression to evaluate (e.g., "2 + 2", "10 * 5")
    """
    try:
        # Simple evaluation (in production, use safer alternatives)
        result = eval(expression, {"__builtins__": {}})
        return CalculationResult(
            query=expression,
            result=float(result),
            steps=[f"Evaluating: {expression}", f"Result: {result}"]
        )
    except Exception as e:
        return CalculationResult(
            query=expression,
            result=0.0,
            steps=[f"Error: {str(e)}"]
        )


@tool_agent.tool
async def get_current_time(ctx: RunContext[None]) -> str:
    """
    Get the current date and time.
    """
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


async def main():
    """Tool Usage 실행"""

    print("=" * 60)
    print("Pydantic AI - Agent with Custom Tools")
    print("=" * 60)

    queries = [
        "What's the weather like in Seoul?",
        "Calculate 25 * 4 + 10",
        "What time is it now?",
        "Compare the weather in Seoul and Tokyo",
        "What is 15% of 200?"
    ]

    for query in queries:
        print(f"\n[Query] {query}")
        print("-" * 60)

        result = await tool_agent.run(query)
        response = result.data

        print(f"Answer: {response.answer}")
        if response.tools_used:
            print(f"Tools Used: {', '.join(response.tools_used)}")
        if response.data:
            print(f"Data: {response.data}")
        print()


if __name__ == "__main__":
    asyncio.run(main())
