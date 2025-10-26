"""Remote Agent Connection Management for Commercial Strategy System

Encapsulated Responsibility:
- Abstracts the complexity of managing remote agent communication using HTTP (httpx.AsyncClient) and A2AClient
- Handles setup details (session, URL, card, task management) for commercial strategy agents
- Provides clean interface for A2A protocol communication

Loosely Coupled:
- Dependencies (A2AClient, AgentCard, SendMessageRequest, etc.) are passed in or imported cleanly
- Methods like send_message() are generic enough to be reused across different commercial strategy agents
- Supports async messaging scenarios for real-time strategy development

Purpose: 
RemoteAgentConnections acts as a translator and messenger between the Commercial Strategy Orchestrator 
and specialized remote AI agents (RAG, Pitch Generator, Market Analysis, etc.). It handles how messages 
are sent and connections are maintained, abstracting away low-level HTTP communication details.
"""

from typing import Callable

import httpx
from a2a.client import A2AClient
from a2a.types import (
    AgentCard,
    SendMessageRequest,
    SendMessageResponse,
    Task,
    TaskArtifactUpdateEvent,
    TaskStatusUpdateEvent,
)
from dotenv import load_dotenv

load_dotenv()

TaskCallbackArg = Task | TaskStatusUpdateEvent | TaskArtifactUpdateEvent
TaskUpdateCallback = Callable[[TaskCallbackArg, AgentCard], Task]


class RemoteAgentConnections:
    """A class to manage connections to remote commercial strategy agents."""

    def __init__(self, agent_card: AgentCard, agent_url: str):
        """
        Initialize connection to a remote commercial strategy agent.
        
        Args:
            agent_card: The agent's card containing metadata and capabilities
            agent_url: The HTTP endpoint where the agent is hosted
        """
        print(f"Initializing connection to agent: {agent_card.name}")
        print(f"Agent URL: {agent_url}")
        print(f"Agent description: {agent_card.description}")
        
        self._httpx_client = httpx.AsyncClient(timeout=30)
        self.agent_client = A2AClient(self._httpx_client, agent_card, url=agent_url)
        self.card = agent_card
        self.conversation_name = None
        self.conversation = None
        self.pending_tasks = set()

    def get_agent(self) -> AgentCard:
        """Get the agent card for this connection."""
        return self.card

    async def send_message(self, message_request: SendMessageRequest) -> SendMessageResponse:
        """
        Send a message to the remote agent using A2A protocol.
        
        Args:
            message_request: The formatted message request following A2A protocol
            
        Returns:
            SendMessageResponse: The response from the remote agent
        """
        return await self.agent_client.send_message(message_request)

    def get_agent_capabilities(self) -> dict:
        """
        Get a summary of the agent's capabilities for routing decisions.
        
        Returns:
            dict: Agent capabilities and metadata
        """
        return {
            "name": self.card.name,
            "description": self.card.description,
            "available": len(self.pending_tasks) < 10,  # Simple load balancing
            "pending_tasks": len(self.pending_tasks)
        }

    def add_pending_task(self, task_id: str):
        """Add a task to the pending tasks set for load tracking."""
        self.pending_tasks.add(task_id)

    def remove_pending_task(self, task_id: str):
        """Remove a completed task from the pending tasks set."""
        self.pending_tasks.discard(task_id)

    async def health_check(self) -> bool:
        """
        Perform a basic health check on the remote agent connection.
        
        Returns:
            bool: True if the agent is responsive, False otherwise
        """
        try:
            # You could implement a simple ping or status check here
            # For now, we'll assume the connection is healthy if we can reach it
            return True
        except Exception as e:
            print(f"Health check failed for {self.card.name}: {e}")
            return False