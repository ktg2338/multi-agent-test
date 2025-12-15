"""
Example 05: Code Review Agent
코드 리뷰 에이전트 - 코드 품질 분석 및 개선 제안
"""
import asyncio
import sys
sys.path.append('..')

from src.agents import code_review_agent


async def main():
    """Code Review Agent 실행"""

    print("=" * 60)
    print("Pydantic AI - Code Review Agent")
    print("=" * 60)

    code_samples = [
        {
            "file": "user_login.py",
            "code": """
def login(username, password):
    # Direct SQL query - SQL injection vulnerability
    query = f"SELECT * FROM users WHERE username='{username}' AND password='{password}'"
    result = db.execute(query)

    if result:
        return True
    return False
"""
        },
        {
            "file": "data_processor.py",
            "code": """
def process_data(data):
    result = []
    for item in data:
        # Multiple nested loops - performance issue
        for i in range(len(data)):
            for j in range(len(data)):
                if data[i] == data[j]:
                    result.append(item)
    return result
"""
        }
    ]

    for sample in code_samples:
        print(f"\n[File] {sample['file']}")
        print("-" * 60)
        print(sample['code'])
        print("-" * 60)

        # Run agent
        prompt = f"Review this code from {sample['file']}:\n\n{sample['code']}"
        result = await code_review_agent.run(prompt)

        # Pydantic model로 구조화된 출력
        review = result.data
        print(f"\n[Review Results]")
        print(f"Overall Score: {review.overall_score}/100")

        if review.issues:
            print("\nIssues Found:")
            for i, issue in enumerate(review.issues, 1):
                print(f"  {i}. {issue}")

        if review.suggestions:
            print("\nSuggestions:")
            for i, suggestion in enumerate(review.suggestions, 1):
                print(f"  {i}. {suggestion}")

        if review.security_concerns:
            print("\nSecurity Concerns:")
            for i, concern in enumerate(review.security_concerns, 1):
                print(f"  {i}. {concern}")
        print()


if __name__ == "__main__":
    asyncio.run(main())
