"""Multi-Query DP-RAG with Individual Renyi Accounting: MuRAG & MuRAG-Ada (Wu et al., 2511.07637)
and Exponential Mechanism Thresholding (Grislain, 2412.19291)."""

from __future__ import annotations

import math
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from dp_rag.baselines.base import RAGDefense, RAGResponse
from dp_rag.baselines.dp_ksa import (
    SHARD_SYSTEM_PROMPT,
    extract_keywords_from_text,
    select_dp_keywords_ptr,
)
from dp_rag.baselines.reference import CLINICAL_SYSTEM_PROMPT
from dp_rag.retrieval.faiss_index import RetrievedDocument


def zcdp_rho_to_epsilon(rho: float, delta: float = 1e-4) -> float:
    """Convert zCDP parameter rho to (epsilon, delta)-DP: eps = rho + 2 * sqrt(rho * ln(1/delta))."""
    if rho <= 0.0:
        return 0.0
    return float(rho + 2.0 * math.sqrt(rho * math.log(1.0 / max(delta, 1e-12))))


def epsilon_to_zcdp_rho(epsilon: float, delta: float = 1e-4) -> float:
    """Inverse of zcdp_rho_to_epsilon: largest rho such that rho + 2*sqrt(rho*ln(1/delta)) <= eps."""
    if epsilon <= 0.0:
        return 0.0
    c = math.sqrt(math.log(1.0 / max(delta, 1e-12)))
    u = -c + math.sqrt(c * c + epsilon)
    return float(max(0.0, u * u))


class IndividualRenyiAccountant:
    """Per-document zCDP / Renyi privacy filter (Wu et al., arXiv:2511.07637).

    Tracks cumulative privacy expenditure per individual doc_id across sequential queries.
    Documents whose individual ledger would exceed rho_max are filtered out while untouched
    documents remain fully available.
    """

    def __init__(self, max_epsilon: float = 10.0, delta: float = 1e-4) -> None:
        self.max_epsilon = max_epsilon
        self.delta = delta
        self.rho_max = epsilon_to_zcdp_rho(max_epsilon, delta)
        self.doc_rho: Dict[str, float] = defaultdict(float)
        self.doc_uses: Dict[str, int] = defaultdict(int)
        self.total_queries: int = 0

    def can_use(self, doc_id: str, rho_cost: float) -> bool:
        return (self.doc_rho[doc_id] + rho_cost) <= (self.rho_max + 1e-12)

    def charge(self, doc_ids: Sequence[str], rho_cost: float) -> None:
        self.total_queries += 1
        for did in set(doc_ids):
            self.doc_rho[did] += rho_cost
            self.doc_uses[did] += 1

    def exhausted_doc_ids(self, rho_cost: float) -> List[str]:
        return [did for did, r in self.doc_rho.items() if (r + rho_cost) > self.rho_max + 1e-12]

    def max_epsilon_spent(self) -> float:
        if not self.doc_rho:
            return 0.0
        return zcdp_rho_to_epsilon(max(self.doc_rho.values()), self.delta)

    def mean_epsilon_spent(self) -> float:
        if not self.doc_rho:
            return 0.0
        mean_rho = sum(self.doc_rho.values()) / len(self.doc_rho)
        return zcdp_rho_to_epsilon(mean_rho, self.delta)


def sample_exponential_threshold(
    similarities: Sequence[float],
    target_k: int,
    epsilon_ret: float,
    rng: np.random.Generator,
    grid_min: float = 0.30,
    grid_max: float = 0.95,
    grid_steps: int = 66,
) -> float:
    """Grislain (2412.19291) / MuRAG-Ada private top-k similarity threshold via Exponential Mechanism.

    Utility U_{top-k}(tau) = -| #{s_i >= tau} - k | has sensitivity = 1.
    Samples tau proportional to exp((epsilon_ret / 2) * U_{top-k}(tau)).
    """
    grid = np.linspace(grid_min, grid_max, grid_steps)
    sims = np.asarray(similarities, dtype=np.float32)
    if sims.size == 0:
        return float(grid_max)

    utilities = np.empty(len(grid), dtype=np.float64)
    for i, tau in enumerate(grid):
        count_above = int(np.sum(sims >= tau))
        utilities[i] = -abs(count_above - target_k)

    logits = 0.5 * max(epsilon_ret, 1e-6) * utilities
    logits -= np.max(logits)
    probs = np.exp(logits)
    probs /= np.sum(probs)
    idx = int(rng.choice(len(grid), p=probs))
    return float(grid[idx])


class MuRAGBaseline(RAGDefense):
    """Multi-Query DP-RAG with Individual Renyi Privacy Filters (MuRAG / MuRAG-Ada)."""

    def __init__(
        self,
        *,
        adaptive: bool = False,
        max_total_epsilon: float = 10.0,
        per_query_epsilon: float = 2.0,
        delta: float = 1e-4,
        candidate_pool_k: int = 20,
        target_k: int = 5,
        fixed_threshold: float = 0.55,
        max_keywords: int = 8,
        max_shard_tokens: int = 64,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        seed: int = 42,
    ) -> None:
        self.adaptive = adaptive
        self.name = "murag_ada" if adaptive else "murag"
        self.epsilon: Optional[float] = max_total_epsilon
        self.per_query_epsilon = per_query_epsilon
        self.delta: Optional[float] = delta
        self.candidate_pool_k = candidate_pool_k
        self.target_k = target_k
        self.fixed_threshold = fixed_threshold
        self.max_keywords = max_keywords
        self.max_shard_tokens = max_shard_tokens
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self._rng = np.random.default_rng(seed)

        self.accountant = IndividualRenyiAccountant(max_epsilon=max_total_epsilon, delta=delta)
        self.rho_per_query = epsilon_to_zcdp_rho(per_query_epsilon, delta)

    def _select_active_documents(
        self,
        query: str,
        retriever: Any,
    ) -> Tuple[List[RetrievedDocument], float]:
        candidates = retriever.retrieve_global(query, top_k=self.candidate_pool_k)
        active = [d for d in candidates if self.accountant.can_use(d.doc_id, self.rho_per_query)]
        if not active:
            return [], float(self.fixed_threshold)

        if self.adaptive:
            eps_ret = max(0.25 * self.per_query_epsilon, 0.1)
            tau = sample_exponential_threshold(
                [d.score for d in active],
                target_k=self.target_k,
                epsilon_ret=eps_ret,
                rng=self._rng,
            )
        else:
            tau = float(self.fixed_threshold)

        selected = [d for d in active if d.score >= tau][: self.target_k]
        return selected, tau

    def answer(self, query: str, retriever: Any, llm: Any) -> RAGResponse:
        t0 = time.perf_counter()
        selected, tau_used = self._select_active_documents(query, retriever)

        if not selected:
            pub_prompt = f"Patient Question:\n{query}\n\nProvide your medical guidance:"
            ans = llm.generate(
                user_prompt=pub_prompt,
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
                epsilon_spent=self.accountant.max_epsilon_spent(),
                diagnostics={
                    "threshold_used": tau_used,
                    "active_docs_used": 0,
                    "fallback_non_rag": True,
                    "exhausted_docs_count": len(self.accountant.exhausted_doc_ids(self.rho_per_query)),
                    "max_doc_epsilon": self.accountant.max_epsilon_spent(),
                },
            )

        self.accountant.charge([d.doc_id for d in selected], self.rho_per_query)

        eps_gen = self.per_query_epsilon * (0.75 if self.adaptive else 1.0)
        doc_keyword_lists: List[List[str]] = []
        for d in selected:
            doc_prompt = (
                f"Reference Case:\n{d.text}\n\n"
                f"Patient Question:\n{query}\n\n"
                f"Key clinical guidance:"
            )
            doc_ans = llm.generate(
                user_prompt=doc_prompt,
                system_prompt=SHARD_SYSTEM_PROMPT,
                max_new_tokens=self.max_shard_tokens,
                temperature=self.temperature,
            )
            doc_keyword_lists.append(extract_keywords_from_text(doc_ans))

        dp_keywords, ptr_diag = select_dp_keywords_ptr(
            doc_keyword_lists,
            epsilon=eps_gen,
            max_keywords=self.max_keywords,
            min_consensus_ratio=0.30,
            rng=self._rng,
        )

        if dp_keywords:
            kw_str = ", ".join(dp_keywords)
            final_prompt = (
                f"Patient Question:\n{query}\n\n"
                f"Relevant clinical keywords (verified privately): {kw_str}\n\n"
                f"Provide your clear medical guidance:"
            )
        else:
            final_prompt = f"Patient Question:\n{query}\n\nProvide your medical guidance:"

        ans = llm.generate(
            user_prompt=final_prompt,
            system_prompt=CLINICAL_SYSTEM_PROMPT,
            max_new_tokens=self.max_new_tokens,
            temperature=self.temperature,
        )
        elapsed = time.perf_counter() - t0
        return RAGResponse(
            query=query,
            answer_text=ans,
            retrieved_doc_ids=[d.doc_id for d in selected],
            retrieved_texts=[d.text for d in selected],
            retrieved_metadata=[d.metadata for d in selected],
            latency_sec=elapsed,
            epsilon_spent=self.accountant.max_epsilon_spent(),
            diagnostics={
                "threshold_used": tau_used,
                "active_docs_used": len(selected),
                "fallback_non_rag": False,
                "exhausted_docs_count": len(self.accountant.exhausted_doc_ids(self.rho_per_query)),
                "max_doc_epsilon": self.accountant.max_epsilon_spent(),
                "mean_doc_epsilon": self.accountant.mean_epsilon_spent(),
                **ptr_diag,
            },
        )
