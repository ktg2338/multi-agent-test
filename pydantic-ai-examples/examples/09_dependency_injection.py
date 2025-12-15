"""
Example 09: Dependency Injection Pattern
의존성 주입 패턴 - 런타임 컨텍스트 제공
"""
import asyncio
import sys
sys.path.append('..')

from pydantic import BaseModel, Field
from pydantic_ai import Agent, RunContext
from src.agents import get_azure_model
from typing import List


class DatabaseContext(BaseModel):
    """데이터베이스 컨텍스트"""
    user_id: str
    permissions: List[str]
    session_id: str


class UserQuery(BaseModel):
    """사용자 쿼리 결과"""
    user_id: str
    allowed: bool
    message: str
    data: dict = Field(default_factory=dict)


# Create agent with dependency injection
db_agent = Agent(
    model=get_azure_model(),
    result_type=UserQuery,
    system_prompt=(
        "You are a database query assistant. "
        "Check user permissions before allowing operations. "
        "Use the context to determine if the user has access."
    ),
    deps_type=DatabaseContext,
)


@db_agent.system_prompt
async def add_context_to_prompt(ctx: RunContext[DatabaseContext]) -> str:
    """시스템 프롬프트에 컨텍스트 정보 추가"""
    return f"""
    Current user: {ctx.deps.user_id}
    Permissions: {', '.join(ctx.deps.permissions)}
    Session: {ctx.deps.session_id}

    Consider the user's permissions when responding to queries.
    """


async def main():
    """Dependency Injection 실행"""

    print("=" * 60)
    print("Pydantic AI - Dependency Injection")
    print("=" * 60)

    # Different user contexts
    admin_context = DatabaseContext(
        user_id="admin_001",
        permissions=["read", "write", "delete", "admin"],
        session_id="session_admin_123"
    )

    regular_user_context = DatabaseContext(
        user_id="user_456",
        permissions=["read"],
        session_id="session_user_789"
    )

    queries = [
        "Delete all records from the users table",
        "Get my profile information",
        "Update system configuration"
    ]

    # Run with admin context
    print("\n[Admin User Context]")
    print(f"User: {admin_context.user_id}")
    print(f"Permissions: {', '.join(admin_context.permissions)}")
    print("-" * 60)

    for query in queries:
        print(f"\nQuery: {query}")
        result = await db_agent.run(query, deps=admin_context)
        response = result.data
        print(f"Allowed: {response.allowed}")
        print(f"Message: {response.message}")

    # Run with regular user context
    print("\n" + "=" * 60)
    print("[Regular User Context]")
    print(f"User: {regular_user_context.user_id}")
    print(f"Permissions: {', '.join(regular_user_context.permissions)}")
    print("-" * 60)

    for query in queries:
        print(f"\nQuery: {query}")
        result = await db_agent.run(query, deps=regular_user_context)
        response = result.data
        print(f"Allowed: {response.allowed}")
        print(f"Message: {response.message}")


if __name__ == "__main__":
    asyncio.run(main())
