"""
Example 03: Text Analysis Agent
텍스트 분석 에이전트 - 감정 분석 및 핵심 포인트 추출
"""
import asyncio
import sys
sys.path.append('..')

from src.agents import analysis_agent


async def main():
    """Text Analysis Agent 실행"""

    print("=" * 60)
    print("Pydantic AI - Text Analysis Agent")
    print("=" * 60)

    texts = [
        """
        The new AI model released today shows remarkable improvements in
        natural language understanding. Researchers are excited about its
        potential applications in healthcare and education. However, some
        concerns remain about ethical implications and data privacy.
        """,
        """
        Our company's quarterly results exceeded expectations with a 25%
        increase in revenue. The product launch was very successful, and
        customer satisfaction scores reached an all-time high. We're
        optimistic about the future growth trajectory.
        """,
    ]

    for i, text in enumerate(texts, 1):
        print(f"\n[Text {i}]")
        print(text.strip())
        print("-" * 60)

        # Run agent
        result = await analysis_agent.run(text)

        # Pydantic model로 구조화된 출력
        analysis = result.data
        print(f"\nSummary: {analysis.summary}")
        print(f"\nSentiment: {analysis.sentiment}")
        print("\nKey Points:")
        for j, point in enumerate(analysis.key_points, 1):
            print(f"  {j}. {point}")
        print(f"\nTags: {', '.join(analysis.tags)}")
        print()


if __name__ == "__main__":
    asyncio.run(main())
