"""
AgentPlanner decomposing complex user objectives into ordered AgentTask step plans.
"""

from nysi.agents.schema import AgentDefinition
from nysi.agents.task import AgentTask


class AgentPlanner:
    """
    Deterministic Task Planner analyzing user objectives and producing structured AgentTask step plans.
    """

    @classmethod
    def plan_tasks(
        cls,
        objective: str,
        available_agents: dict[str, AgentDefinition],
    ) -> list[AgentTask]:
        """
        Decomposes objective string into ordered list of AgentTask objects.
        """
        if not objective or not objective.strip():
            raise ValueError("Objective cannot be empty")

        obj_lower = objective.lower()
        tasks: list[AgentTask] = []

        # Step 1: Retrieval / Research task if research or documentation keywords present
        if any(w in obj_lower for w in ("research", "retrieve", "find", "tokenizer", "architecture", "doc", "what is", "explain")):
            agent_name = "researcher" if "researcher" in available_agents else "general"
            tasks.append(
                AgentTask(
                    objective=f"Retrieve relevant knowledge and documentation for: {objective}",
                    assigned_agent=agent_name,
                )
            )

        # Step 2: Calculation / Analysis task if math or number keywords present
        if any(w in obj_lower for w in ("calculate", "math", "sum", "product", "*", "+", "/", "stats", "count")):
            agent_name = "calculator" if "calculator" in available_agents else "general"
            tasks.append(
                AgentTask(
                    objective=f"Perform requested calculations for: {objective}",
                    assigned_agent=agent_name,
                )
            )

        # Step 3: Synthesis / Writer task
        agent_name = "writer" if "writer" in available_agents else "general"
        tasks.append(
            AgentTask(
                objective=f"Synthesize final comprehensive response for: {objective}",
                assigned_agent=agent_name,
            )
        )

        return tasks
