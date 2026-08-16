"""
AgentExecutor executing individual AgentTasks with capability boundaries and safety limits.
"""

from typing import Any
from nysi.agents.memory import AgentMemoryContext
from nysi.agents.schema import AgentDefinition, AgentMessage
from nysi.agents.task import AgentTask
from nysi.agents.tools import AgentToolFilter
from nysi.inference.generation_config import GenerationConfig
from nysi.inference.generator import TextGenerator
from nysi.memory.memory import MemoryManager
from nysi.rag.pipeline import RAGPipeline
from nysi.tools.executor import ToolExecutor
from nysi.tools.parser import ToolParser
from nysi.tools.registry import ToolRegistry


class AgentExecutor:
    """
    Executes single AgentTask using assigned Agent persona, capabilities, tools, RAG, and Memory.
    """

    @classmethod
    def execute_task(
        cls,
        task: AgentTask,
        agent_def: AgentDefinition,
        generator: TextGenerator,
        rag_pipeline: RAGPipeline | None = None,
        tool_registry: ToolRegistry | None = None,
        memory_mgr: MemoryManager | None = None,
    ) -> str:
        """
        Executes task step and returns output string.
        """
        task.status = "in_progress"
        caps = agent_def.capabilities
        context_chunks: list[str] = []

        # 1. RAG Context Retrieval
        if caps.can_use_rag and rag_pipeline is not None:
            results = rag_pipeline.retriever.retrieve(task.objective, top_k=2)
            if results:
                rag_text = "\n".join(r.chunk.content for r in results)
                context_chunks.append(f"Retrieved Knowledge:\n{rag_text}")

        # 2. Memory Recall
        if caps.can_use_memory and memory_mgr is not None:
            mem_ctx = AgentMemoryContext(memory_mgr, agent_def)
            memories = mem_ctx.recall(task.objective, top_k=2)
            if memories:
                mem_text = "\n".join(memories)
                context_chunks.append(f"Recalled Memory:\n{mem_text}")

        # 3. Input Data from Previous Agent Steps
        if task.input_data:
            context_chunks.append(f"Prior Step Input:\n{task.input_data}")

        # Construct prompt
        prompt_body = task.objective
        if context_chunks:
            prompt_body = "\n\n".join(context_chunks) + f"\n\nObjective: {task.objective}"

        full_prompt = f"{agent_def.system_prompt}\n\nTask: {prompt_body}"

        # 4. Text Generation
        cfg = GenerationConfig(
            max_new_tokens=32,
            temperature=agent_def.temperature,
            seed=42,
        )
        gen_res = generator.generate(full_prompt, config=cfg)
        gen_text = gen_res.generated_text.strip()

        # 5. Tool Call Parsing and Execution
        if caps.can_use_tools and tool_registry is not None:
            parsed_calls = ToolParser.parse_tool_calls(gen_text)
            if parsed_calls:
                tool_executor = ToolExecutor(tool_registry)
                tool_results: list[str] = []

                for call in parsed_calls[:agent_def.max_iterations]:
                    exec_res = AgentToolFilter.execute_tool(agent_def, tool_executor, call)
                    if exec_res.success:
                        tool_results.append(f"Tool '{call.tool_name}' result: {exec_res.output}")
                    else:
                        tool_results.append(f"Tool '{call.tool_name}' error: {exec_res.error}")

                if tool_results:
                    synth_prompt = f"{full_prompt}\n\nTool Results:\n" + "\n".join(tool_results) + "\n\nProvide final answer:"
                    final_gen = generator.generate(synth_prompt, config=cfg)
                    gen_text = final_gen.generated_text.strip()

        task.mark_completed(gen_text)
        return gen_text
