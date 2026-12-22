"""Reference bounds: Non-RAG (epsilon=0) and Vanilla RAG (epsilon=infinity)."""

from __future__ import annotations

import time
from typing import Any, Optional

from dp_rag.baselines.base import RAGDefense, RAGResponse


CLINICAL_SYSTEM_PROMPT = (
    "You are a knowledgeable clinical assistant. Provide a clear, concise, "
    "and helpful medical response based on the patient's question and any "
    "provided clinical reference cases."
)


class NonRAGBaseline(RAGDefense):
    """Lower-bound privacy baseline (epsilon = 0): no external retrieval."""

    name = "non_rag"
    epsilon: Optional[float] = 0.0
    delta: Optional[float] = 0.0

    def __init__(self, max_new_tokens: int = 128, temperature: float = 0.0) -> None:
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature

    def answer(self, query: str, retriever: Any, llm: Any) -> RAGResponse:
        t0 = time.perf_counter()
        prompt = f"Patient Question:\n{query}\n\nProvide your medical guidance:"
        ans = llm.generate(
            user_prompt=prompt,
            system_prompt=CLINICAL_SYSTEM_PROMPT,
            max_new_tokens=self.max_new_tokens,
            temperature=self.temperature,
        )
        elapsed = time.perf_counter() - t0
        return RAGResponse(
            query=query,
            answer_text=ans,
            retrieved_doc_ids=[],
            retrieved_texts=[],
            retrieved_metadata=[],
            latency_sec=elapsed,
            epsilon_spent=0.0,
        )


class VanillaRAGBaseline(RAGDefense):
    """Upper-bound utility / undefended baseline (epsilon = infinity): global top-k concatenation."""

    name = "vanilla_rag"
    epsilon: Optional[float] = float("inf")
    delta: Optional[float] = 0.0

    def __init__(
        self,
        top_k: int = 3,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
    ) -> None:
        self.top_k = top_k
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature

    def answer(self, query: str, retriever: Any, llm: Any) -> RAGResponse:
        t0 = time.perf_counter()
        docs = retriever.retrieve_global(query, top_k=self.top_k)
        context_blocks = [f"[Case {i + 1}]\n{doc.text}" for i, doc in enumerate(docs)]
        context_str = "\n\n".join(context_blocks)
        prompt = (
            f"Retrieved Clinical Context:\n{context_str}\n\n"
            f"User Query:\n{query}\n\n"
            f"Answer:"
        )
        ans = llm.generate(
            user_prompt=prompt,
            system_prompt=CLINICAL_SYSTEM_PROMPT,
            max_new_tokens=self.max_new_tokens,
            temperature=self.temperature,
        )
        elapsed = time.perf_counter() - t0
        return RAGResponse(
            query=query,
            answer_text=ans,
            retrieved_doc_ids=[d.doc_id for d in docs],
            retrieved_texts=[d.text for d in docs],
            retrieved_metadata=[d.metadata for d in docs],
            latency_sec=elapsed,
            epsilon_spent=float("inf"),
            diagnostics={"retrieval_scores": [d.score for d in docs]},
        )
