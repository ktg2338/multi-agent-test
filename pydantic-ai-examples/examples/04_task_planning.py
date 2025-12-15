"""
Example 04: Task Planning Agent
작업 계획 에이전트 - 복잡한 작업을 하위 작업으로 분해
"""
import asyncio
import sys
sys.path.append('..')

from src.agents import task_planning_agent


async def main():
    """Task Planning Agent 실행"""

    print("=" * 60)
    print("Pydantic AI - Task Planning Agent")
    print("=" * 60)

    tasks = [
        "Build a full-stack web application with user authentication",
        "Organize a company conference for 200 people",
        "Launch a new product in the market"
    ]

    for task in tasks:
        print(f"\n[Task] {task}")
        print("-" * 60)

        # Run agent
        result = await task_planning_agent.run(task)

        # Pydantic model로 구조화된 출력
        plan = result.data
        print(f"\nOriginal Task: {plan.task}")
        print(f"\nSubtasks:")
        for i, subtask in enumerate(plan.subtasks, 1):
            print(f"  {i}. {subtask}")

        if plan.dependencies:
            print(f"\nDependencies:")
            for dep in plan.dependencies:
                print(f"  - {dep}")

        if plan.estimated_time:
            print(f"\nEstimated Time: {plan.estimated_time}")
        print()


if __name__ == "__main__":
    asyncio.run(main())
