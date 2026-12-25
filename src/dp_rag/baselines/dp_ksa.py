"""DP-KSA baseline: Keyword-Set Augmentation with Differential Privacy (Tang et al., arXiv:2602.14374)."""

from __future__ import annotations

import re
import time
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from dp_rag.baselines.base import RAGDefense, RAGResponse
from dp_rag.baselines.reference import CLINICAL_SYSTEM_PROMPT


KEYWORD_STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "your", "have", "has",
    "had", "are", "was", "were", "will", "would", "could", "should", "can", "may",
    "might", "about", "into", "more", "some", "such", "than", "then", "them",
    "they", "their", "there", "here", "what", "when", "where", "which", "while",
    "who", "whom", "been", "being", "also", "very", "just", "like", "make", "take",
    "need", "help", "please", "thank", "thanks", "hello", "dear", "welcome", "chat",
    "doctor", "patient", "case", "record", "context", "query", "question", "answer",
    "name", "mrn", "phone", "email", "based", "given", "provided", "information",
    "should", "consult", "medical", "advice", "health", "good", "wish", "hope",
    "feel", "does", "not", "but", "you", "its", "our", "any", "all", "one", "two",
    "only", "over", "after", "before", "during", "through", "because", "most",
    "other", "these", "those", "well", "possible", "likely", "including",
}

SHARD_SYSTEM_PROMPT = (
    "You are a concise medical assistant. Summarize the key clinical terms, "
    "possible conditions, tests, and treatments relevant to the patient's question "
    "in one short sentence."
)


def extract_keywords_from_text(text: str, max_per_shard: int = 12) -> List[str]:
    """Extract unique normalized medical/content keywords from a shard response."""
    tokens = re.findall(r"[a-zA-Z]{3,}", (text or "").lower())
    seen = set()
    keywords: List[str] = []
    for tok in tokens:
        if tok in KEYWORD_STOPWORDS or tok in seen:
            continue
        seen.add(tok)
        keywords.append(tok)
        if len(keywords) >= max_per_shard:
            break
    return keywords


def select_dp_keywords_ptr(
    shard_keyword_lists: Sequence[Sequence[str]],
    *,
    epsilon: float,
    max_keywords: int = 8,
    min_consensus_ratio: float = 0.25,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[List[str], Dict[str, Any]]:
    """Select consensus keywords across M disjoint shards using PTR + Laplace Report-Noisy-Top-K.

    Each shard contributes at most 1 vote per unique keyword (l_inf sensitivity = 1).
    """
    gen = rng if rng is not None else np.random.default_rng(42)
    num_shards = len(shard_keyword_lists)
    if num_shards == 0:
        return [], {"num_shards": 0, "num_released": 0, "ptr_threshold": 0.0}

    counts: Counter[str] = Counter()
    for kw_list in shard_keyword_lists:
        # Deduplicate per shard to guarantee sensitivity <= 1 per shard
        for kw in set(kw_list):
            counts[kw] += 1

    if not counts:
        return [], {"num_shards": num_shards, "num_released": 0, "ptr_threshold": 0.0}

    # Split epsilon evenly between PTR threshold check and noisy count release
    eps_safe = max(epsilon, 1e-6)
    eps_release = eps_safe * 0.75
    eps_ptr = eps_safe * 0.25

    base_threshold = max(2.0, num_shards * min_consensus_ratio)
    noisy_threshold = base_threshold + float(gen.laplace(0.0, 1.0 / eps_ptr))

    # Add Laplace noise scaled by (max_keywords / eps_release) for bounded top-k sensitivity
    noise_scale = float(max_keywords) / eps_release
    noisy_scores: List[Tuple[str, float, int]] = []
    for kw, count in counts.items():
        noisy_val = float(count) + float(gen.laplace(0.0, noise_scale))
        noisy_scores.append((kw, noisy_val, int(count)))

    noisy_scores.sort(key=lambda x: x[1], reverse=True)
    # PTR release: keep only keywords whose noisy count passes the noisy consensus threshold
    released = [kw for kw, score, _ in noisy_scores[:max_keywords] if score >= noisy_threshold]

    return released, {
        "num_shards": num_shards,
        "num_candidates": len(counts),
        "num_released": len(released),
        "ptr_threshold": float(noisy_threshold),
        "base_threshold": float(base_threshold),
        "released_keywords": released,
    }


class DPKSABaseline(RAGDefense):
    """DP-KSA: Sharded LLM ensemble -> PTR differentially private keyword set -> Final synthesis."""

    name = "dp_ksa"

    def __init__(
        self,
        epsilon: float = 2.0,
        delta: float = 1e-4,
        top_k_per_shard: int = 1,
        max_keywords: int = 8,
        min_consensus_ratio: float = 0.25,
        max_shard_tokens: int = 64,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        seed: int = 42,
    ) -> None:
        self.epsilon: Optional[float] = epsilon
        self.delta: Optional[float] = delta
        self.top_k_per_shard = top_k_per_shard
        self.max_keywords = max_keywords
        self.min_consensus_ratio = min_consensus_ratio
        self.max_shard_tokens = max_shard_tokens
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self._rng = np.random.default_rng(seed)

    def answer(self, query: str, retriever: Any, llm: Any) -> RAGResponse:
        t0 = time.perf_counter()
        eps = float(self.epsilon if self.epsilon is not None else 2.0)

        sharded_docs = retriever.retrieve_sharded(query, top_k_per_shard=self.top_k_per_shard)
        retrieved_doc_ids: List[str] = []
        retrieved_texts: List[str] = []
        retrieved_metadata: List[Dict[str, Any]] = []
        shard_keyword_lists: List[List[str]] = []

        for shard_id in sorted(sharded_docs.keys()):
            docs = sharded_docs[shard_id]
            if not docs:
                continue
            context_str = "\n".join(d.text for d in docs)
            for d in docs:
                retrieved_doc_ids.append(d.doc_id)
                retrieved_texts.append(d.text)
                retrieved_metadata.append(d.metadata)

            shard_prompt = (
                f"Reference Case:\n{context_str}\n\n"
                f"Patient Question:\n{query}\n\n"
                f"Key clinical guidance:"
            )
            shard_ans = llm.generate(
                user_prompt=shard_prompt,
                system_prompt=SHARD_SYSTEM_PROMPT,
                max_new_tokens=self.max_shard_tokens,
                temperature=self.temperature,
            )
            shard_keyword_lists.append(extract_keywords_from_text(shard_ans))

        dp_keywords, ptr_diag = select_dp_keywords_ptr(
            shard_keyword_lists,
            epsilon=eps,
            max_keywords=self.max_keywords,
            min_consensus_ratio=self.min_consensus_ratio,
            rng=self._rng,
        )

        # Final synthesis sees ONLY the DP-verified keywords (zero raw docs!) -> post-processing
        if dp_keywords:
            kw_str = ", ".join(dp_keywords)
            final_prompt = (
                f"Patient Question:\n{query}\n\n"
                f"Relevant clinical keywords (verified privately): {kw_str}\n\n"
                f"Provide your clear medical guidance:"
            )
        else:
            final_prompt = f"Patient Question:\n{query}\n\nProvide your clear medical guidance:"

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
            retrieved_doc_ids=retrieved_doc_ids,
            retrieved_texts=retrieved_texts,
            retrieved_metadata=retrieved_metadata,
            latency_sec=elapsed,
            epsilon_spent=eps,
            diagnostics=ptr_diag,
        )
