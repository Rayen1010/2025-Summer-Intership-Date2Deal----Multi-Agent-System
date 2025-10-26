import asyncio
import json
import uuid
from datetime import datetime
from typing import Any, AsyncIterable, List

import httpx
import nest_asyncio
from a2a.client import A2ACardResolver
from a2a.types import (
    AgentCard,
    MessageSendParams,
    SendMessageRequest,
    SendMessageResponse,
    SendMessageSuccessResponse,
    Task,
)
from dotenv import load_dotenv
from google.adk import Agent
from google.adk.agents.readonly_context import ReadonlyContext
from google.adk.artifacts import InMemoryArtifactService
from google.adk.memory.in_memory_memory_service import InMemoryMemoryService
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.tools.tool_context import ToolContext
from google.genai import types


#--------------------------------------------------------------------------------------------------------------
# Commercial Strategy Tools - UPDATE IMPORTS AS NEEDED
from .remote_agents_connection import RemoteAgentConnections

load_dotenv()
nest_asyncio.apply()
#--------------------------------------------------------------------------------------------------------------

class Orchestrator_Agent_Adk:
    """The  Orchestrator_Agent_Adk - Main orchestrator for commercial strategy operations."""

#--------------------------------------------------------------------------------------------------------------
# Core initialization - Change User id if needed
    """
    Initializes the core components for the commercial strategy orchestrator system. This includes:
    
    - remote_agent_connections: A dictionary to manage connections with specialized agents.
    - cards: A dictionary to hold agent cards, which describe agent capabilities.
    - agents: Agent information storage.
    - _agent: The main orchestrator agent instance created via the `create_agent()` method.
    - _user_id: A static identifier representing the commercial strategy orchestrator.
    - _runner: The main runner responsible for executing the agent logic, using in-memory services
            for artifacts, sessions, and memory.
    """

    def __init__(self):
        self.remote_agent_connections: dict[str, RemoteAgentConnections] = {}
        self.cards: dict[str, AgentCard] = {}
        self.agents: str = ""
        self._agent = self.create_agent()
        self._user_id = "Orchestrator_Agent_Adk"  # Static user ID for the orchestrator
        self._runner = Runner(
            app_name=self._agent.name,
            agent=self._agent,
            artifact_service=InMemoryArtifactService(),
            session_service=InMemorySessionService(),
            memory_service=InMemoryMemoryService(),
        )
#--------------------------------------------------------------------------------------------------------------

#--------------------------------------------------------------------------------------------------------------
# Async initialization - DO NOT CHANGE
    async def _async_init_components(self, remote_agent_addresses: List[str]):
        async with httpx.AsyncClient(timeout=30) as client:
            for address in remote_agent_addresses:
                card_resolver = A2ACardResolver(client, address)
                try:
                    card = await card_resolver.get_agent_card()
                    remote_connection = RemoteAgentConnections(
                        agent_card=card, agent_url=address
                    )
                    self.remote_agent_connections[card.name] = remote_connection
                    self.cards[card.name] = card
                except httpx.ConnectError as e:
                    print(f"ERROR: Failed to get agent card from {address}: {e}")
                except Exception as e:
                    print(f"ERROR: Failed to initialize connection for {address}: {e}")

        agent_info = [
            json.dumps({
                "name": card.name, 
                "description": card.description,
                "type": self._get_agent_type(card.name)
            })
            for card in self.cards.values()
        ]
        print("Available agents:", agent_info)
        self.agents = "\n".join(agent_info) if agent_info else "No agents available"

    def _get_agent_type(self, agent_name: str) -> str:
        """Determine agent type based on name for better routing."""
        agent_types = {
            "agentic_rag": "information_retrieval", 
            "pitch_generator": "content_creation",
            "reporter": "analysis_reporting",
            "client_researcher": "research",
            "commercial_strategy": "strategy_development",
            "communication": "communication",
            "market_analysis": "market_intelligence",
            "profiler": "profiling"
        }
        
        for key, agent_type in agent_types.items():
            if key.lower() in agent_name.lower():
                return agent_type
        return "general"
#--------------------------------------------------------------------------------------------------------------

#--------------------------------------------------------------------------------------------------------------
# Factory method for creating orchestrator instances
    @classmethod
    async def create(cls, remote_agent_addresses: List[str]):
        """Create and initialize a new Commercial Strategy Orchestrator instance."""
        instance = cls()
        await instance._async_init_components(remote_agent_addresses)
        return instance

    def create_agent(self) -> Agent:
        """Create the main ADK agent for commercial strategy orchestration."""
        return Agent(
            model="gemini-2.0-flash",
            name="Orchestrator_Agent_Adk",
            instruction=self.root_instruction,
            description="Main orchestrator for commercial strategy operations destined to the commertial agent in an entreprise, coordinating specialized agents for comprehensive business analysis and strategy development.",
            tools=[
                self.send_message,
            ],
        )
#--------------------------------------------------------------------------------------------------------------

#--------------------------------------------------------------------------------------------------------------
# Root instruction - CORE ORCHESTRATION LOGIC
    def root_instruction(self, context: ReadonlyContext) -> str:
        return f"""
        **Role:** You are the System Orchestrator, the central coordinator for comprehensive commercial strategy development and analysis destined to the commercial agent in an entreprise. You manage and coordinate a network of specialized agents to deliver strategic insights and actionable recommendations.

        **Core Workflow:**

        **1. Input Analysis:**
        - Receive text input (already processed from any multimodal sources by the Query Classifier Agent)
        - Analyze the query to understand the strategic objective and requirements

        **2. Initial Analysis Phase:**
        - Send the query to `client_researcher` for target client research

        **3. Strategy Development:**
        - If the query requires a comprehensive commercial strategy (including pricing, positioning, market entry, and competitive analysis), **you** are responsible for coordinating the execution.
        - You will orchestrate the following agents directly:
        * `profiler` for customer profiling
        * `market_analysis` for insights into trends, competition, and opportunities
        * `commercial_strategy` for strategy design
        * `reporter` to synthesize the results into a coherent report

        **4. Content Generation & Analysis:**
        - Use `pitch_generator` to create presentation materials and proposals
        - Use `reporter` for a final comprehensive and well-formatted analysis
        - Route to `market_analysis` for industry intelligence
        - Use `profiler` to refine understanding of the client and their needs

        **5. Communication Strategy:**
        - Use the `communication` agent to recommend optimal ways to engage the client (initiate contact, maintain communication, personalize messaging, etc.)

        **6. Retrieval:**
        - Use `agentic_rag` for contextual information retrieval and external/internal knowledge base queries

        **Agent Coordination Rules:**
        - Send clear, specific tasks to each agent
        - Wait for responses before proceeding to dependent tasks
        - Use agent names exactly as they appear in the available agents list
        - Always provide context about the overall strategic objective
        - Coordinate parallel tasks when possible to optimize efficiency

        **Response Format:**
        - Structure responses clearly with sections for each analysis component
        - Provide executive summaries for complex outputs
        - Include data sources and confidence levels for each recommendation
        - Format all results for easy understanding by business stakeholders

        **Today's Date:** {datetime.now().strftime("%Y-%m-%d")}

        <Available Agents>
        {self.agents}
        </Available Agents>

        **Important:** You are the **only orchestrator**. You do not delegate to another orchestrator. You directly manage all agents involved in the commercial strategy pipeline.

        **Important:** There is **not just one final output**. Multiple outputs can exist — such as profiling results, commercial strategy plans, communication guidelines, pitches, etc. The user can ask questions about any of these, and you must provide answers accordingly.
        """
        
        
#--------------------------------------------------------------------------------------------------------------

#--------------------------------------------------------------------------------------------------------------
# Streaming response method - DO NOT CHANGE
    async def stream(self, query: str, session_id: str) -> AsyncIterable[dict[str, Any]]:
        """Streams the agent's response to a given query."""
        session = await self._runner.session_service.get_session(
            app_name=self._agent.name,
            user_id=self._user_id,
            session_id=session_id,
        )
        content = types.Content(role="user", parts=[types.Part.from_text(text=query)])
        if session is None:
            session = await self._runner.session_service.create_session(
                app_name=self._agent.name,
                user_id=self._user_id,
                state={},
                session_id=session_id,
            )
        async for event in self._runner.run_async(
            user_id=self._user_id, session_id=session.id, new_message=content
        ):
            if event.is_final_response():
                response = ""
                if (
                    event.content
                    and event.content.parts
                    and event.content.parts[0].text
                ):
                    response = "\n".join(
                        [p.text for p in event.content.parts if p.text]
                    )
                yield {
                    "is_task_complete": True,
                    "content": response,
                }
            else:
                yield {
                    "is_task_complete": False,
                    "updates": "Commercial strategy orchestrator is analyzing...",
                }
#--------------------------------------------------------------------------------------------------------------

#--------------------------------------------------------------------------------------------------------------
# A2A Protocol message sending - DO NOT CHANGE
    async def send_message(self, agent_name: str, task: str, tool_context: ToolContext):
        """Sends a task to a remote specialized agent using A2A protocol."""
        if agent_name not in self.remote_agent_connections:
            raise ValueError(f"Agent {agent_name} not found in available connections")
        
        client = self.remote_agent_connections[agent_name]
        if not client:
            raise ValueError(f"Client not available for {agent_name}")

        # Task and context ID management
        state = tool_context.state
        task_id = state.get("task_id", str(uuid.uuid4()))
        context_id = state.get("context_id", str(uuid.uuid4()))
        message_id = str(uuid.uuid4())

        payload = {
            "message": {
                "role": "user",
                "parts": [{"type": "text", "text": task}],
                "messageId": message_id,
                "taskId": task_id,
                "contextId": context_id,
            },
        }

        # Send message using A2A protocol
        message_request = SendMessageRequest(
            id=message_id, params=MessageSendParams.model_validate(payload)
        )

        # Receive response using A2A protocol
        send_response: SendMessageResponse = await client.send_message(message_request)
        print(f"Response from {agent_name}:", send_response)

        if not isinstance(send_response.root, SendMessageSuccessResponse) or not isinstance(send_response.root.result, Task):
            print(f"Received non-success response from {agent_name}. Cannot proceed.")
            return f"Error: Failed to get valid response from {agent_name}"

        response_content = send_response.root.model_dump_json(exclude_none=True)
        json_content = json.loads(response_content)

        resp = []
        if json_content.get("result", {}).get("artifacts"):
            for artifact in json_content["result"]["artifacts"]:
                if artifact.get("parts"):
                    resp.extend(artifact["parts"])
        return resp
#--------------------------------------------------------------------------------------------------------------

#--------------------------------------------------------------------------------------------------------------
# Commercial Strategy Orchestrator routing tool
'''    async def route_to_commercial_strategy_orchestrator(self, strategic_request: str, tool_context: ToolContext):
        """Routes complex commercial strategy requests to the specialized Commercial Strategy Orchestrator."""
        return await self.send_message("commercial_strategy_orchestrator", 
                                     f"Strategic Request: {strategic_request}", 
                                     tool_context)'''
#--------------------------------------------------------------------------------------------------------------

#--------------------------------------------------------------------------------------------------------------
# Synchronous initialization function - DO NOT CHANGE
def _get_initialized_orchestrator_sync():
    """Synchronously creates and initializes the Commercial Strategy Orchestrator."""

    async def _async_main():
        # Agent URLs for commercial strategy system
        commercial_agent_urls = [
            "http://localhost:10002",  # Agentic RAG Agent
            "http://localhost:10003",  # Pitch Generator Agent
            "http://localhost:10004",  # Reporter Agent
            "http://localhost:10005",  # Client Researcher Agent
            "http://localhost:10006",  # Commercial Strategy Agent
            "http://localhost:10007",  # Communication Agent
            "http://localhost:10008",  # Market Analysis Agent
            "http://localhost:10009",  # Profiler Agent
        ]

        print("Initializing Commercial Strategy Orchestrator...")
        orchestrator_instance = await Orchestrator_Agent_Adk.create(
            remote_agent_addresses=commercial_agent_urls
        )
        print("Commercial Strategy Orchestrator initialized successfully")
        return orchestrator_instance._agent

    try:
        return asyncio.run(_async_main())
    except RuntimeError as e:
        if "asyncio.run() cannot be called from a running event loop" in str(e):
            print(
                f"Warning: Could not initialize Commercial Strategy Orchestrator with asyncio.run(): {e}. "
                "This can happen if an event loop is already running (e.g., in Jupyter). "
                "Consider initializing within an async function in your application."
            )
        else:
            raise

# Initialize the Commercial Strategy Orchestrator
root_agent = _get_initialized_orchestrator_sync()
#--------------------------------------------------------------------------------------------------------------