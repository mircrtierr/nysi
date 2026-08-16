"""
GraphExecutor providing parallel DAG node execution, dependency result routing, and fault recovery.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
import time
from typing import Any
from nysi.agents.coordinator import AgentCoordinator
from nysi.agents.executor import AgentExecutor as SingleAgentExecutor
from nysi.agents.graph.graph import AgentGraph
from nysi.agents.graph.node import AgentNode
from nysi.agents.graph.scheduler import GraphScheduler
from nysi.agents.graph.state import GraphState
from nysi.inference.generator import TextGenerator
from nysi.memory.memory import MemoryManager
from nysi.rag.pipeline import RAGPipeline
from nysi.tools.registry import ToolRegistry


class GraphExecutor:
    """
    Parallel DAG Executor running independent graph nodes concurrently using ThreadPoolExecutor.
    """

    def __init__(self, max_workers: int = 4) -> None:
        self.max_workers = max_workers

    def execute_graph(
        self,
        graph: AgentGraph,
        generator: TextGenerator,
        coordinator: AgentCoordinator | None = None,
        rag_pipeline: RAGPipeline | None = None,
        tool_registry: ToolRegistry | None = None,
        memory_mgr: MemoryManager | None = None,
    ) -> GraphState:
        """
        Executes AgentGraph DAG concurrently based on dependency resolution.
        """
        if graph.has_cycle():
            raise ValueError("Cannot execute graph: Cycle detected in DAG topology")

        coord = coordinator if coordinator is not None else AgentCoordinator()
        state = GraphState(graph_id="graph_run")
        t0 = time.time()

        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            while not graph.is_finished():
                ready_nodes = GraphScheduler.schedule_next(graph)
                if not ready_nodes:
                    break

                # Mark ready nodes as running
                for node in ready_nodes:
                    node.status = "running"

                # Submit ready nodes to ThreadPool
                futures = {}
                for node in ready_nodes:
                    # Gather parent node outputs as input_data
                    parent_outputs = [
                        graph.nodes[dep].output_data
                        for dep in node.dependencies
                        if dep in graph.nodes and graph.nodes[dep].output_data
                    ]
                    if parent_outputs:
                        node.input_data = "\n".join(parent_outputs)

                    agent_def = coord.agents.get(node.assigned_agent, coord.agents["general"])

                    fut = pool.submit(
                        self._execute_single_node,
                        node=node,
                        agent_def=agent_def,
                        generator=generator,
                        coordinator=coord,
                        rag_pipeline=rag_pipeline,
                        tool_registry=tool_registry,
                        memory_mgr=memory_mgr,
                    )
                    futures[fut] = node

                for fut in as_completed(futures):
                    target_node = futures[fut]
                    try:
                        res_text = fut.result()
                        target_node.mark_completed(res_text)
                        state.outputs[target_node.node_id] = res_text
                    except Exception as err:
                        target_node.mark_failed(str(err))
                        state.errors[target_node.node_id] = str(err)

        state.execution_time_sec = max(time.time() - t0, 1e-6)
        state.status = "completed" if not state.errors else "completed_with_errors"
        return state

    def _execute_single_node(
        self,
        node: AgentNode,
        agent_def: Any,
        generator: TextGenerator,
        coordinator: AgentCoordinator,
        rag_pipeline: RAGPipeline | None,
        tool_registry: ToolRegistry | None,
        memory_mgr: MemoryManager | None,
    ) -> str:
        """Executes a single node with retry and fallback agent support."""
        from nysi.agents.task import AgentTask

        task = AgentTask(
            objective=node.objective,
            assigned_agent=node.assigned_agent,
            input_data=node.input_data,
        )

        try:
            return SingleAgentExecutor.execute_task(
                task=task,
                agent_def=agent_def,
                generator=generator,
                rag_pipeline=rag_pipeline,
                tool_registry=tool_registry,
                memory_mgr=memory_mgr,
            )
        except Exception as err:
            if node.fallback_agent and node.fallback_agent in coordinator.agents:
                fallback_def = coordinator.agents[node.fallback_agent]
                return SingleAgentExecutor.execute_task(
                    task=task,
                    agent_def=fallback_def,
                    generator=generator,
                    rag_pipeline=rag_pipeline,
                    tool_registry=tool_registry,
                    memory_mgr=memory_mgr,
                )
            raise err
