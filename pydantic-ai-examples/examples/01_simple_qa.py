"""
Example 01: Simple Q&A with Structured Output
간단한 Q&A 에이전트 - 구조화된 응답
"""
import asyncio
import sys
sys.path.append('..')

from src.agents import simple_agent


async def main():
    """Simple Q&A 실행"""

    print("=" * 60)
    print("Pydantic AI - Simple Q&A with Structured Output")
    print("=" * 60)

    questions = [
        "What is the capital of France?",
        "Explain quantum computing in simple terms",
        "What are the benefits of exercise?"
    ]

    for i, question in enumerate(questions, 1):
        print(f"\n[Question {i}] {question}")
        print("-" * 60)

        # Run agent
        result = await simple_agent.run(question)

        # Pydantic model로 구조화된 출력
        response = result.data
        print(f"Answer: {response.answer}")
        print(f"Confidence: {response.confidence:.2%}")
        print()


if __name__ == "__main__":
    asyncio.run(main())
