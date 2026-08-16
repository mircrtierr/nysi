"""
GraphVisualizer rendering ASCII text visualization of AgentGraph topology and execution state.
"""

from nysi.agents.graph.graph import AgentGraph


class GraphVisualizer:
    """
    Renders ASCII visual text layout of AgentGraph DAG topology and node statuses.
    """

    @classmethod
    def visualize_text(cls, graph: AgentGraph) -> str:
        """Returns string representation of graph DAG structure."""
        lines: list[str] = ["=== NYSI Agent Graph DAG Topology ==="]
        for node_id, node in graph.nodes.items():
            deps = f" -> depends on {node.dependencies}" if node.dependencies else ""
            lines.append(f"  [{node.status.upper()}] Node '{node_id}' ({node.assigned_agent}){deps}")
            lines.append(f"      Objective: {node.objective}")
        return "\n".join(lines)
