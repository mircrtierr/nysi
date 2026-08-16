"""
AgentCoordinator orchestrating multi-agent task planning, execution dispatching, and response synthesis.
"""

from typing import Any
from nysi.agents.executor import AgentExecutor
from nysi.agents.planner import AgentPlanner
from nysi.agents.schema import AgentCapability, AgentDefinition, AgentMessage
from nysi.agents.task import AgentTask
from nysi.inference.generator import TextGenerator
from nysi.memory.memory import MemoryManager
from nysi.rag.pipeline import RAGPipeline
from nysi.tools.registry import ToolRegistry


class AgentCoordinator:
    """
    Coordinator managing specialized agent team personas, task decomposition, inter-agent messaging, and result synthesis.
    """

    def __init__(self, agents: dict[str, AgentDefinition] | None = None) -> None:
        if agents is not None:
            self.agents = agents
        else:
            self.agents = self._create_default_agents()

        self.messages: list[AgentMessage] = []

    def _create_default_agents(self) -> dict[str, AgentDefinition]:
        """Creates standard specialized agent team personas."""
        return {
            "researcher": AgentDefinition(
                name="researcher",
                description="Specialized Knowledge Retrieval & Research Agent",
                system_prompt="You are NYSI Research Agent. Analyze information and document facts accurately.",
                capabilities=AgentCapability(can_use_tools=False, can_use_rag=True, can_use_memory=True),
            ),
            "calculator": AgentDefinition(
                name="calculator",
                description="Specialized Calculation & Mathematics Agent",
                system_prompt="You are NYSI Calculation Agent. Perform calculations using safe mathematical tools.",
                capabilities=AgentCapability(can_use_tools=True, can_use_rag=False, can_use_memory=False),
                allowed_tools=["calculator"],
            ),
            "writer": AgentDefinition(
                name="writer",
                description="Specialized Synthesis & Technical Writing Agent",
                system_prompt="You are NYSI Technical Writer Agent. Synthesize facts into clear, comprehensive answers.",
                capabilities=AgentCapability(can_use_tools=False, can_use_rag=False, can_use_memory=True),
            ),
            "general": AgentDefinition(
                name="general",
                description="General Purpose Reasoning & Task Execution Agent",
                system_prompt="You are NYSI General Assistant Agent. Execute user tasks intelligently.",
                capabilities=AgentCapability(can_use_tools=True, can_use_rag=True, can_use_memory=True),
            ),
        }

    def coordinate(
        self,
        objective: str,
        generator: TextGenerator,
        rag_pipeline: RAGPipeline | None = None,
        tool_registry: ToolRegistry | None = None,
        memory_mgr: MemoryManager | None = None,
    ) -> str:
        """
        Executes end-to-end multi-agent orchestration pipeline:
        1. Decomposes objective into task steps via AgentPlanner
        2. Dispatches tasks to assigned specialized agents
        3. Collects and routes inter-agent results
        4. Synthesizes final response
        """
        planned_tasks = AgentPlanner.plan_tasks(objective, self.agents)

        accumulated_results: list[str] = []
        prior_output = ""

        for task in planned_tasks:
            agent_name = task.assigned_agent
            agent_def = self.agents.get(agent_name, self.agents["general"])

            task.input_data = prior_output
            res_text = AgentExecutor.execute_task(
                task=task,
                agent_def=agent_def,
                generator=generator,
                rag_pipeline=rag_pipeline,
                tool_registry=tool_registry,
                memory_mgr=memory_mgr,
            )

            accumulated_results.append(f"[{agent_name.upper()}]: {res_text}")
            prior_output = res_text

            self.messages.append(
                AgentMessage(
                    task_id=task.task_id or "task",
                    from_agent=agent_name,
                    to_agent="coordinator",
                    message_type="result",
                    content=res_text,
                )
            )

        return "\n\n".join(accumulated_results)
