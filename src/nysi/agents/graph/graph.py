"""
AgentGraph representation of Directed Acyclic Graph (DAG) for Agent workflows.
"""

from collections import defaultdict, deque
from typing import Any
from nysi.agents.graph.edge import AgentEdge
from nysi.agents.graph.node import AgentNode


class AgentGraph:
    """
    Directed Acyclic Graph (DAG) managing agent task nodes and dependencies.
    """

    def __init__(self) -> None:
        self.nodes: dict[str, AgentNode] = {}
        self.edges: list[AgentEdge] = []

    def add_node(self, node: AgentNode) -> None:
        """Adds a node to the graph."""
        self.nodes[node.node_id] = node

    def add_edge(self, source_id: str, target_id: str) -> None:
        """Adds a directed dependency edge (source -> target). target depends on source."""
        if source_id not in self.nodes or target_id not in self.nodes:
            raise KeyError("Both source and target nodes must exist in graph")
        self.edges.append(AgentEdge(source_id=source_id, target_id=target_id))
        if source_id not in self.nodes[target_id].dependencies:
            self.nodes[target_id].dependencies.append(source_id)

    def has_cycle(self) -> bool:
        """Detects whether graph contains a cycle using Kahn's algorithm."""
        in_degree: dict[str, int] = {node_id: 0 for node_id in self.nodes}
        adj: dict[str, list[str]] = defaultdict(list)

        for edge in self.edges:
            adj[edge.source_id].append(edge.target_id)
            in_degree[edge.target_id] += 1

        queue = deque([n for n, d in in_degree.items() if d == 0])
        visited_count = 0

        while queue:
            node = queue.popleft()
            visited_count += 1
            for neighbor in adj[node]:
                in_degree[neighbor] -= 1
                if in_degree[neighbor] == 0:
                    queue.append(neighbor)

        return visited_count != len(self.nodes)

    def get_ready_nodes(self) -> list[AgentNode]:
        """Returns list of pending nodes whose dependencies are all completed."""
        ready: list[AgentNode] = []
        for node in self.nodes.values():
            if node.status == "pending":
                deps_met = all(
                    self.nodes[dep_id].status == "completed"
                    for dep_id in node.dependencies
                    if dep_id in self.nodes
                )
                if deps_met:
                    ready.append(node)
        return ready

    def is_finished(self) -> bool:
        """Returns True if all nodes are completed or failed."""
        return all(n.status in ("completed", "failed") for n in self.nodes.values())
