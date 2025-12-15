"""
Example 02: Search Agent with Structured Results
검색 에이전트 - 구조화된 검색 결과
"""
import asyncio
import sys
sys.path.append('..')

from src.agents import search_agent


async def main():
    """Search Agent 실행"""

    print("=" * 60)
    print("Pydantic AI - Search Agent")
    print("=" * 60)

    queries = [
        "best Python libraries for machine learning",
        "how to optimize database queries",
        "latest AI trends 2024"
    ]

    for query in queries:
        print(f"\n[Search Query] {query}")
        print("-" * 60)

        # Run agent
        result = await search_agent.run(query)

        # Pydantic model로 구조화된 출력
        search_result = result.data
        print(f"Query: {search_result.query}")
        print(f"Total Results: {search_result.total_count}")
        print("\nTop Results:")
        for i, res in enumerate(search_result.results[:5], 1):
            print(f"  {i}. {res}")
        print()


if __name__ == "__main__":
    asyncio.run(main())
