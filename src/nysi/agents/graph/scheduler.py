"""
GraphScheduler identifying concurrent ready nodes in AgentGraph DAG.
"""

from nysi.agents.graph.graph import AgentGraph
from nysi.agents.graph.node import AgentNode


class GraphScheduler:
    """
    Identifies ready nodes for execution based on dependency resolution.
    """

    @staticmethod
    def schedule_next(graph: AgentGraph) -> list[AgentNode]:
        """Returns nodes ready for parallel execution."""
        return graph.get_ready_nodes()
