"""
Example 12: Conversation Memory and History
대화 메모리 및 히스토리 관리
"""
import asyncio
import sys
sys.path.append('..')

from pydantic import BaseModel
from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage, UserPrompt
from src.agents import get_azure_model
from typing import List


class ConversationResponse(BaseModel):
    """대화 응답"""
    response: str
    context_used: bool
    previous_topics: List[str]


class ConversationManager:
    """대화 메모리 관리"""

    def __init__(self):
        self.agent = Agent(
            model=get_azure_model(),
            result_type=ConversationResponse,
            system_prompt=(
                "You are a conversational assistant with memory. "
                "Reference previous messages when relevant. "
                "Track topics discussed in the conversation."
            ),
        )
        self.message_history: List[ModelMessage] = []

    async def chat(self, user_message: str) -> ConversationResponse:
        """Send message and get response with memory"""

        # Run agent with message history
        result = await self.agent.run(
            user_message,
            message_history=self.message_history
        )

        # Update message history
        self.message_history = result.all_messages()

        return result.data

    def get_history(self) -> List[dict]:
        """Get conversation history"""
        return [
            {
                "role": msg.role if hasattr(msg, 'role') else "unknown",
                "content": str(msg)[:100] + "..." if len(str(msg)) > 100 else str(msg)
            }
            for msg in self.message_history
        ]

    def clear_history(self):
        """Clear conversation history"""
        self.message_history = []


async def main():
    """Conversation Memory 실행"""

    print("=" * 60)
    print("Pydantic AI - Conversation Memory")
    print("=" * 60)

    manager = ConversationManager()

    # Simulated conversation
    conversation = [
        "Hi! My name is Alice and I'm a software engineer.",
        "What kind of programming languages do you recommend for beginners?",
        "Can you remind me what my name is?",
        "I'm interested in web development. What should I learn?",
        "Based on our conversation, what would you suggest I focus on first?"
    ]

    for i, message in enumerate(conversation, 1):
        print(f"\n[Turn {i}]")
        print(f"User: {message}")
        print("-" * 60)

        response = await manager.chat(message)

        print(f"Assistant: {response.response}")
        print(f"Used Context: {'Yes' if response.context_used else 'No'}")
        if response.previous_topics:
            print(f"Topics Discussed: {', '.join(response.previous_topics)}")

        # Show message count
        history = manager.get_history()
        print(f"Message History Count: {len(history)}")

    # Display full history
    print("\n" + "=" * 60)
    print("[Full Conversation History]")
    print("=" * 60)
    for i, msg in enumerate(manager.get_history(), 1):
        print(f"{i}. [{msg['role']}] {msg['content']}")


if __name__ == "__main__":
    asyncio.run(main())
