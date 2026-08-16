"""
Codebase Query Engine unifying retrieval, context construction, and NYSI inference.
"""

from typing import Any
from nysi.codebase.context import ContextBuilder
from nysi.codebase.index import CodeIndex
from nysi.codebase.retriever import CodeRetriever, RankedCodeContext


class CodebaseQueryEngine:
    """
    Codebase Query Engine performing query normalization, lexical context retrieval,
    context window construction, and optional NYSI model inference.
    """

    def __init__(
        self,
        index: CodeIndex,
        inference_engine: Any | None = None,
        max_context_characters: int = 4000,
    ) -> None:
        self.index = index
        self.retriever = CodeRetriever(index)
        self.context_builder = ContextBuilder(max_context_characters=max_context_characters)
        self.inference_engine = inference_engine

    def retrieve(self, question: str, top_k: int = 5) -> list[RankedCodeContext]:
        """Retrieves top K ranked code context results for a question."""
        return self.retriever.retrieve(question, top_k=top_k)

    def build_context(self, question: str, top_k: int = 5) -> str:
        """Retrieves code context and formats structured prompt window."""
        results = self.retrieve(question, top_k=top_k)
        return self.context_builder.build(question, results)

    def answer(
        self,
        question: str,
        top_k: int = 5,
        max_new_tokens: int = 20,
        **generation_kwargs: Any,
    ) -> dict[str, Any]:
        """
        Executes query retrieval pipeline and generates response using NYSI Inference Engine if available.
        """
        results = self.retrieve(question, top_k=top_k)
        prompt_context = self.context_builder.build(question, results)
        answer_text: str | None = None

        if self.inference_engine is not None:
            res = self.inference_engine.generate(
                prompt_context,
                max_new_tokens=max_new_tokens,
                **generation_kwargs,
            )
            answer_text = res.generated_text

        return {
            "query": question,
            "results": results,
            "context_window": prompt_context,
            "answer": answer_text,
        }
