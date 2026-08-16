"""
HTTP Request Handler for NYSI Production API Server supporting Phase 14 Subsystems.
"""

from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler
import json
import time
from typing import Any
from nysi.agents.coordinator import AgentCoordinator
from nysi.agents.graph.executor import GraphExecutor
from nysi.agents.graph.graph import AgentGraph
from nysi.agents.graph.node import AgentNode
from nysi.agents.planner import AgentPlanner
from nysi.alignment.data import Message
from nysi.chat.session import ChatSession
from nysi.context_compression.compressor import ContextCompressor, ContextSegment
from nysi.distributed.coordinator import DistributedCoordinator
from nysi.embeddings.model import DenseEmbeddingModel
from nysi.inference.generation_config import GenerationConfig
from nysi.inference.generator import TextGenerator
from nysi.inference.speculative import SpeculativeDecoder
from nysi.memory.memory import MemoryManager
from nysi.observability.metrics import RuntimeMetrics
from nysi.rag.pipeline import RAGPipeline
from nysi.server.schemas import (
    ChatCompletionRequest,
    GenerateRequest,
    GenerateResponse,
    HealthResponse,
    ModelsResponse,
)
from nysi.server.streaming import SSEFormatter


class NysiRequestHandler(BaseHTTPRequestHandler):
    """
    BaseHTTPRequestHandler routing GET and POST requests for NYSI API.
    """

    # Class-level reference handles set by server runner
    generator: TextGenerator | None = None
    embedding_model: DenseEmbeddingModel | None = None
    rag_pipeline: RAGPipeline | None = None
    memory_mgr: MemoryManager | None = None
    agent_coordinator: AgentCoordinator | None = None
    distributed_coordinator: DistributedCoordinator | None = None
    context_compressor: ContextCompressor | None = None
    draft_generator: TextGenerator | None = None
    start_time: float = time.time()

    def log_message(self, format: str, *args: Any) -> None:
        """Suppresses default stderr logging during unit tests unless needed."""
        pass

    def _send_json(self, data: Any, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)
        self.close_connection = True

    def _send_error_json(self, message: str, status: int = HTTPStatus.BAD_REQUEST) -> None:
        self._send_json({"error": {"message": message, "type": "invalid_request_error"}}, status=status)

    def do_GET(self) -> None:
        """Routes HTTP GET requests."""
        if self.path == "/v1/health":
            uptime = time.time() - self.start_time
            res = HealthResponse(uptime_sec=round(uptime, 2))
            self._send_json(asdict(res))
        elif self.path == "/v1/models":
            res = ModelsResponse(
                data=[
                    {
                        "id": "nysi-v14",
                        "object": "model",
                        "created": int(self.start_time),
                        "owned_by": "nysi-community",
                    }
                ]
            )
            self._send_json(asdict(res))
        elif self.path == "/v1/stats":
            if self.generator is None:
                self._send_error_json("Server uninitialized", HTTPStatus.INTERNAL_SERVER_ERROR)
                return
            model = self.generator.model
            stats = {
                "parameter_count": model.parameter_count(),
                "vocab_size": model.vocab_size,
                "d_model": getattr(model, "d_model", 16),
                "num_layers": getattr(model, "num_layers", 1),
                "num_heads": getattr(model, "num_heads", 2),
            }
            self._send_json(stats)
        elif self.path == "/v1/embeddings/stats":
            emb_model = self.embedding_model or DenseEmbeddingModel()
            self._send_json(emb_model.config.to_dict())
        elif self.path == "/v1/agents":
            coord = self.agent_coordinator or AgentCoordinator()
            agents_info = [a.to_dict() for a in coord.agents.values()]
            self._send_json({"agents": agents_info})
        elif self.path in ("/v1/distributed/status", "/v1/distributed/topology", "/v1/distributed/workers"):
            dist_coord = self.distributed_coordinator or DistributedCoordinator()
            self._send_json(dist_coord.get_cluster_status())
        elif self.path == "/v1/context/stats":
            self._send_json({"target_max_tokens": 256, "compression_enabled": True})
        else:
            self._send_error_json(f"Endpoint not found: {self.path}", HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        """Routes HTTP POST requests."""
        if self.generator is None:
            self._send_error_json("Generator uninitialized", HTTPStatus.INTERNAL_SERVER_ERROR)
            return

        content_length = int(self.headers.get("Content-Length", 0))
        body_bytes = self.rfile.read(content_length)

        try:
            payload = json.loads(body_bytes.decode("utf-8")) if body_bytes else {}
        except Exception as err:
            self._send_error_json(f"Invalid JSON payload: {err}")
            return

        if self.path == "/v1/generate":
            req = GenerateRequest(
                prompt=payload.get("prompt", ""),
                max_new_tokens=payload.get("max_new_tokens", 32),
                temperature=payload.get("temperature", 0.7),
                top_k=payload.get("top_k", 40),
                top_p=payload.get("top_p", 0.9),
                repetition_penalty=payload.get("repetition_penalty", 1.1),
                seed=payload.get("seed", 42),
                use_cache=payload.get("use_cache", True),
            )

            if not req.prompt:
                self._send_error_json("Prompt field cannot be empty")
                return

            cfg = GenerationConfig(
                max_new_tokens=req.max_new_tokens,
                temperature=req.temperature,
                top_k=req.top_k,
                top_p=req.top_p,
                repetition_penalty=req.repetition_penalty,
                seed=req.seed,
                use_cache=req.use_cache,
            )
            res = self.generator.generate(req.prompt, config=cfg)

            resp = GenerateResponse(
                prompt=res.prompt_text,
                generated_text=res.generated_text,
                full_text=res.full_text,
                generated_token_count=res.generated_token_count,
                generation_time_ms=res.generation_time_sec * 1000.0,
                tokens_per_second=res.tokens_per_second,
                finish_reason=res.finish_reason,
            )
            self._send_json(asdict(resp))

        elif self.path == "/v1/chat/completions":
            raw_msgs = payload.get("messages", [])
            if not raw_msgs:
                self._send_error_json("Messages list cannot be empty")
                return

            sys_prompt = payload.get("system_prompt", "You are NYSI, a helpful AI assistant.")
            session = ChatSession(system_prompt=sys_prompt)
            for m in raw_msgs:
                r = m.get("role", "user")
                c = m.get("content", "")
                if r == "user":
                    session.add_user_message(c)
                elif r == "assistant":
                    session.add_assistant_message(c)

            cfg = GenerationConfig(
                max_new_tokens=payload.get("max_new_tokens", 32),
                temperature=payload.get("temperature", 0.7),
                top_k=payload.get("top_k", 40),
                top_p=payload.get("top_p", 0.9),
            )

            if payload.get("stream", False):
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()

                for delta in session.stream_response(self.generator, config=cfg):
                    chunk = SSEFormatter.format_chunk(delta)
                    self.wfile.write(chunk.encode("utf-8"))
                    self.wfile.flush()

                self.wfile.write(SSEFormatter.format_done().encode("utf-8"))
                self.wfile.flush()
                self.close_connection = True
            else:
                resp_text = session.generate_response(self.generator, config=cfg)
                res_data = {
                    "id": f"chatcmpl-{int(time.time())}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": "nysi-v14",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": resp_text},
                            "finish_reason": "stop",
                        }
                    ],
                }
                self._send_json(res_data)

        elif self.path == "/v1/embeddings":
            text = payload.get("input", "")
            if not text:
                self._send_error_json("Input text cannot be empty")
                return
            emb_model = self.embedding_model or DenseEmbeddingModel()
            vec = emb_model.encode(text)
            self._send_json({"object": "embedding", "embedding": vec.tolist()})

        elif self.path == "/v1/agents/plan":
            obj = payload.get("objective", "")
            coord = self.agent_coordinator or AgentCoordinator()
            tasks = AgentPlanner.plan_tasks(obj, coord.agents)
            self._send_json({"tasks": [t.to_dict() for t in tasks]})

        elif self.path == "/v1/agents/run":
            obj = payload.get("objective", "")
            coord = self.agent_coordinator or AgentCoordinator()
            res = coord.coordinate(
                objective=obj,
                generator=self.generator,
                rag_pipeline=self.rag_pipeline,
                memory_mgr=self.memory_mgr,
            )
            self._send_json({"objective": obj, "output": res})

        elif self.path in ("/v1/agents/graph", "/v1/agents/graph/run"):
            obj = payload.get("objective", "Research and Calculate")
            graph = AgentGraph()
            graph.add_node(AgentNode(node_id="n1", assigned_agent="researcher", objective=f"Research {obj}"))
            graph.add_node(AgentNode(node_id="n2", assigned_agent="calculator", objective=f"Calculate {obj}"))
            graph.add_node(AgentNode(node_id="n3", assigned_agent="writer", objective=f"Synthesize {obj}"))
            graph.add_edge("n1", "n3")
            graph.add_edge("n2", "n3")

            executor = GraphExecutor()
            state = executor.execute_graph(graph, generator=self.generator)
            self._send_json({"status": state.status, "outputs": state.outputs})

        elif self.path == "/v1/context/compress":
            text = payload.get("context", "")
            comp = self.context_compressor or ContextCompressor()
            segs = [ContextSegment(text=text, role="user")]
            c_res = comp.compress(segs)
            self._send_json({
                "original_tokens": c_res.original_token_estimate,
                "compressed_tokens": c_res.compressed_token_estimate,
                "compression_ratio": c_res.compression_ratio,
            })

        elif self.path == "/v1/distributed/start":
            dist_coord = self.distributed_coordinator or DistributedCoordinator()
            dist_coord.start_cluster()
            self._send_json({"status": "cluster_started"})

        elif self.path == "/v1/distributed/stop":
            dist_coord = self.distributed_coordinator or DistributedCoordinator()
            dist_coord.stop_cluster()
            self._send_json({"status": "cluster_stopped"})

        elif self.path == "/v1/distributed/recover":
            rank = payload.get("rank", 0)
            dist_coord = self.distributed_coordinator or DistributedCoordinator()
            ok = dist_coord.recover_worker(rank)
            self._send_json({"recovered": ok, "rank": rank})

        elif self.path == "/v1/rag/search":
            query = payload.get("query", "")
            mode = payload.get("mode", "hybrid")
            top_k = payload.get("top_k", 3)
            rag = self.rag_pipeline or RAGPipeline()
            results = rag.retriever.retrieve(query, top_k=top_k, mode=mode)
            res_list = [
                {
                    "score": r.score,
                    "content": r.chunk.content,
                    "metadata": r.chunk.metadata,
                }
                for r in results
            ]
            self._send_json({"results": res_list})

        elif self.path == "/v1/memory/search":
            query = payload.get("query", "")
            top_k = payload.get("top_k", 3)
            mem_mgr = self.memory_mgr or MemoryManager()
            memories = mem_mgr.recall(query, top_k=top_k)
            res_list = [{"content": m.content, "importance": m.importance} for m in memories]
            self._send_json({"memories": res_list})

        elif self.path == "/v1/generate/speculative":
            prompt = payload.get("prompt", "")
            if not prompt:
                self._send_error_json("Prompt cannot be empty")
                return

            draft_gen = self.draft_generator or self.generator
            decoder = SpeculativeDecoder(
                target_model=self.generator.model,
                draft_model=draft_gen.model,
                tokenizer=self.generator.tokenizer,
            )

            cfg = GenerationConfig(
                max_new_tokens=payload.get("max_new_tokens", 16),
                temperature=payload.get("temperature", 0.7),
                seed=payload.get("seed", 42),
            )

            res, metrics = decoder.generate_speculative(prompt, config=cfg)
            self._send_json(
                {
                    "generated_text": res.generated_text,
                    "acceptance_rate": metrics.acceptance_rate,
                    "speedup_factor": metrics.speedup_factor,
                    "tokens_per_second": metrics.speculative_tokens_per_second,
                }
            )

        else:
            self._send_error_json(f"Endpoint not found: {self.path}", HTTPStatus.NOT_FOUND)
