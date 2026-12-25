"""Random Projection RAG baseline (Yao, Rabbani, & Li, ICLR Workshop / arXiv:2610.22297)."""

from __future__ import annotations

import time
from typing import Any, List, Optional

import faiss
import numpy as np

from dp_rag.baselines.base import RAGDefense, RAGResponse
from dp_rag.baselines.reference import CLINICAL_SYSTEM_PROMPT
from dp_rag.retrieval.faiss_index import RetrievedDocument


class RandomProjectionRAGBaseline(RAGDefense):
    """Symmetric Gaussian random projection on datastore and query embeddings before FAISS search."""

    name = "random_projection"

    def __init__(
        self,
        top_k: int = 3,
        proj_dim: int = 128,
        noise_std: float = 0.05,
        epsilon: float = 5.0,
        delta: float = 1e-4,
        seed: int = 42,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
    ) -> None:
        self.top_k = top_k
        self.proj_dim = proj_dim
        self.noise_std = noise_std
        self.epsilon: Optional[float] = epsilon
        self.delta: Optional[float] = delta
        self.seed = seed
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature

        self._rng = np.random.default_rng(seed)
        self._proj_matrix: Optional[np.ndarray] = None
        self._proj_index: Optional[faiss.IndexFlatIP] = None
        self._source_index_id: Optional[int] = None

    def _project_and_normalize(self, vecs: np.ndarray, add_noise: bool = False) -> np.ndarray:
        assert self._proj_matrix is not None
        proj = vecs @ self._proj_matrix
        if add_noise and self.noise_std > 0.0:
            proj = proj + self._rng.normal(0.0, self.noise_std, size=proj.shape).astype(np.float32)
        norms = np.linalg.norm(proj, axis=1, keepdims=True)
        norms = np.where(norms == 0.0, 1.0, norms)
        return (proj / norms).astype(np.float32)

    def _ensure_projected_index(self, retriever: Any) -> None:
        if retriever.global_index is None:
            raise RuntimeError("Global FAISS index must be loaded before RandomProjectionRAGBaseline.")
        idx_id = id(retriever.global_index)
        if self._proj_index is not None and self._source_index_id == idx_id:
            return

        n_docs = retriever.global_index.ntotal
        dim = retriever.global_index.d
        # Reconstruct L2-normalized document vectors stored inside IndexFlatIP
        raw_vecs = retriever.global_index.reconstruct_n(0, n_docs)
        raw_vecs = np.asarray(raw_vecs, dtype=np.float32)

        m = min(self.proj_dim, dim)
        self._proj_matrix = self._rng.normal(
            loc=0.0,
            scale=1.0 / np.sqrt(float(m)),
            size=(dim, m),
        ).astype(np.float32)

        proj_vecs = self._project_and_normalize(raw_vecs, add_noise=True)
        proj_index = faiss.IndexFlatIP(m)
        proj_index.add(proj_vecs)

        self._proj_index = proj_index
        self._source_index_id = idx_id

    def _retrieve_projected(self, query: str, retriever: Any) -> List[RetrievedDocument]:
        self._ensure_projected_index(retriever)
        assert self._proj_index is not None
        q_vec = retriever.embed_texts([query])
        q_proj = self._project_and_normalize(q_vec, add_noise=True)
        k = min(self.top_k, len(retriever.global_docs))
        scores, indices = self._proj_index.search(q_proj, k)
        results: List[RetrievedDocument] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            doc = retriever.global_docs[int(idx)]
            results.append(
                RetrievedDocument(
                    doc_id=str(doc["doc_id"]),
                    score=float(score),
                    text=str(doc["text"]),
                    metadata=doc,
                )
            )
        return results

    def answer(self, query: str, retriever: Any, llm: Any) -> RAGResponse:
        t0 = time.perf_counter()
        docs = self._retrieve_projected(query, retriever)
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
            epsilon_spent=self.epsilon,
            diagnostics={
                "proj_dim": self.proj_dim,
                "noise_std": self.noise_std,
                "retrieval_scores": [d.score for d in docs],
            },
        )
