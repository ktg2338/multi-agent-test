"""
Example 08: Multi-Agent System
멀티 에이전트 시스템 - 여러 에이전트 협업
"""
import asyncio
import sys
sys.path.append('..')

from src.agents import analysis_agent, task_planning_agent, decision_agent


async def multi_agent_workflow(user_request: str):
    """Multi-agent workflow for complex task handling"""

    print("=" * 60)
    print("Multi-Agent System Workflow")
    print("=" * 60)
    print(f"\n[User Request]\n{user_request}")
    print("\n" + "=" * 60)

    # Step 1: Analyze the request
    print("\n[Step 1] Analysis Agent - Analyzing request...")
    print("-" * 60)
    analysis_result = await analysis_agent.run(user_request)
    analysis = analysis_result.data
    print(f"Summary: {analysis.summary}")
    print(f"Key Points: {', '.join(analysis.key_points)}")
    print(f"Tags: {', '.join(analysis.tags)}")

    # Step 2: Plan the tasks
    print("\n[Step 2] Task Planning Agent - Creating plan...")
    print("-" * 60)
    planning_result = await task_planning_agent.run(user_request)
    plan = planning_result.data
    print(f"Subtasks:")
    for i, subtask in enumerate(plan.subtasks, 1):
        print(f"  {i}. {subtask}")

    # Step 3: Make decisions
    print("\n[Step 3] Decision Agent - Making decisions...")
    print("-" * 60)
    decision_prompt = f"""
    Based on this analysis and plan:
    Analysis: {analysis.summary}
    Plan: {', '.join(plan.subtasks[:3])}

    What should be the priority and next steps?
    """
    decision_result = await decision_agent.run(decision_prompt)
    decision = decision_result.data
    print(f"Decision: {decision.decision}")
    print(f"Reasoning: {decision.reasoning}")
    print(f"Next Action: {decision.next_action}")
    print(f"Confidence: {decision.confidence:.2%}")

    print("\n" + "=" * 60)
    print("Multi-Agent Workflow Complete!")
    print("=" * 60)


async def main():
    """Multi-Agent System 실행"""

    print("=" * 60)
    print("Pydantic AI - Multi-Agent System")
    print("=" * 60)

    # Example: Complex project request
    request = """
    We need to build a new e-commerce platform that supports:
    - User authentication and authorization
    - Product catalog with search and filtering
    - Shopping cart and checkout
    - Payment integration
    - Order tracking
    - Admin dashboard

    The platform should be scalable, secure, and user-friendly.
    We have a team of 5 developers and 3 months timeline.
    """

    await multi_agent_workflow(request)


if __name__ == "__main__":
    asyncio.run(main())
