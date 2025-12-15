"""
Example 06: Decision Making Agent
의사결정 에이전트 - 상황 분석 및 최적 결정
"""
import asyncio
import sys
sys.path.append('..')

from src.agents import decision_agent


async def main():
    """Decision Making Agent 실행"""

    print("=" * 60)
    print("Pydantic AI - Decision Making Agent")
    print("=" * 60)

    scenarios = [
        """
        Scenario: Your startup has $100,000 remaining and 3 months runway.
        You have two options:
        1. Hire 2 more developers to speed up product development
        2. Invest in marketing to acquire more customers
        What should you do?
        """,
        """
        Scenario: You're a team lead and one of your developers is consistently
        missing deadlines but produces high-quality code when they do deliver.
        How should you handle this situation?
        """,
        """
        Scenario: Your application is experiencing slow performance.
        You can either:
        1. Refactor the entire codebase (2 months)
        2. Optimize critical paths only (2 weeks)
        3. Scale horizontally by adding more servers
        What's the best approach?
        """
    ]

    for i, scenario in enumerate(scenarios, 1):
        print(f"\n[Scenario {i}]")
        print(scenario.strip())
        print("-" * 60)

        # Run agent
        result = await decision_agent.run(scenario)

        # Pydantic model로 구조화된 출력
        decision = result.data
        print(f"\nDecision: {decision.decision}")
        print(f"\nReasoning: {decision.reasoning}")
        print(f"\nNext Action: {decision.next_action}")
        print(f"Confidence: {decision.confidence:.2%}")

        if decision.metadata:
            print(f"\nAdditional Info:")
            for key, value in decision.metadata.items():
                print(f"  {key}: {value}")
        print()


if __name__ == "__main__":
    asyncio.run(main())
