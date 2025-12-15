"""
Example 11: Validation and Retry Logic
검증 및 재시도 로직 - 결과 검증 및 자동 재시도
"""
import asyncio
import sys
sys.path.append('..')

from pydantic import BaseModel, Field, field_validator
from pydantic_ai import Agent
from src.agents import get_azure_model
from typing import List


class EmailList(BaseModel):
    """이메일 목록 (검증 포함)"""
    emails: List[str] = Field(description="Valid email addresses")

    @field_validator('emails')
    @classmethod
    def validate_emails(cls, v: List[str]) -> List[str]:
        """이메일 형식 검증"""
        import re
        email_pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'

        validated = []
        for email in v:
            if re.match(email_pattern, email):
                validated.append(email)
            else:
                raise ValueError(f"Invalid email format: {email}")

        if not validated:
            raise ValueError("At least one valid email is required")

        return validated


class NumberRange(BaseModel):
    """숫자 범위 (검증 포함)"""
    min_value: int = Field(ge=0, le=100, description="Minimum value (0-100)")
    max_value: int = Field(ge=0, le=100, description="Maximum value (0-100)")
    count: int = Field(ge=1, le=10, description="Count of numbers (1-10)")

    @field_validator('max_value')
    @classmethod
    def validate_range(cls, v: int, info) -> int:
        """최대값이 최소값보다 큰지 검증"""
        if 'min_value' in info.data and v <= info.data['min_value']:
            raise ValueError(f"max_value ({v}) must be greater than min_value ({info.data['min_value']})")
        return v


# Create agents with validation
email_agent = Agent(
    model=get_azure_model(),
    result_type=EmailList,
    system_prompt="Extract and return valid email addresses from the text.",
)

number_agent = Agent(
    model=get_azure_model(),
    result_type=NumberRange,
    system_prompt="Extract number range information from the request.",
)


async def main():
    """Validation and Retry 실행"""

    print("=" * 60)
    print("Pydantic AI - Validation and Retry Logic")
    print("=" * 60)

    # Test 1: Email Validation
    print("\n[Test 1] Email Extraction with Validation")
    print("-" * 60)

    email_texts = [
        "Contact us at: support@example.com, sales@company.org",
        "Emails: valid@test.com, invalid-email, another@valid.io",
        "My email is john.doe@company.com"
    ]

    for text in email_texts:
        print(f"\nText: {text}")
        try:
            result = await email_agent.run(text)
            emails = result.data
            print(f"✓ Valid emails found: {', '.join(emails.emails)}")
        except Exception as e:
            print(f"✗ Validation failed: {str(e)}")

    # Test 2: Number Range Validation
    print("\n" + "=" * 60)
    print("[Test 2] Number Range with Validation")
    print("-" * 60)

    range_requests = [
        "Give me 5 numbers between 10 and 50",
        "Generate 3 numbers from 80 to 95",
        "I need 2 numbers between 30 and 25",  # Invalid: min > max
    ]

    for request in range_requests:
        print(f"\nRequest: {request}")
        try:
            # Retry up to 3 times on validation errors
            max_retries = 3
            for attempt in range(max_retries):
                try:
                    result = await number_agent.run(request)
                    num_range = result.data
                    print(f"✓ Range: {num_range.min_value}-{num_range.max_value}, Count: {num_range.count}")
                    break
                except ValueError as e:
                    if attempt < max_retries - 1:
                        print(f"  Attempt {attempt + 1} failed, retrying...")
                        await asyncio.sleep(1)
                    else:
                        raise
        except Exception as e:
            print(f"✗ Failed after retries: {str(e)}")

    print("\n" + "=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
