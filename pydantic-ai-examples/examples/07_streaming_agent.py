"""
Example 07: Streaming Agent
스트리밍 에이전트 - 실시간 응답 생성
"""
import asyncio
import sys
sys.path.append('..')

from pydantic_ai import Agent
from src.agents import get_azure_model
from src.models import SimpleResponse


async def main():
    """Streaming Agent 실행"""

    print("=" * 60)
    print("Pydantic AI - Streaming Agent")
    print("=" * 60)

    # Create streaming agent
    agent = Agent(
        model=get_azure_model(),
        result_type=SimpleResponse,
        system_prompt="You are a helpful assistant that provides detailed explanations.",
    )

    question = "Explain how neural networks work in detail"

    print(f"\n[Question] {question}")
    print("-" * 60)
    print("\n[Streaming Response]")

    # Stream response
    async with agent.run_stream(question) as result:
        async for message in result.stream():
            # 스트리밍 텍스트 출력
            print(message, end='', flush=True)

    print("\n")
    print("-" * 60)

    # Get final structured result
    final_result = await result.get_data()
    print(f"\n[Final Structured Output]")
    print(f"Answer: {final_result.answer}")
    print(f"Confidence: {final_result.confidence:.2%}")


if __name__ == "__main__":
    asyncio.run(main())
