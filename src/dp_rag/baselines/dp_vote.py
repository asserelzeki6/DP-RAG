"""Token-level DP decoding baselines: DPVoteRAG & DPSparseVoteRAG (Koga et al., arXiv:2412.04697)."""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from dp_rag.baselines.base import RAGDefense, RAGResponse
from dp_rag.baselines.reference import CLINICAL_SYSTEM_PROMPT


def _per_step_epsilon(total_epsilon: float, num_steps: int, delta: float = 1e-4) -> float:
    """Compute per-step epsilon using conservative advanced composition (or pure DP fallback)."""
    t = max(1, num_steps)
    eps = max(total_epsilon, 1e-6)
    if delta <= 0.0 or t <= 2:
        return eps / t
    # Solve t * x^2 + sqrt(2 * t * ln(1/delta)) * x - eps = 0
    log_term = math.sqrt(2.0 * t * math.log(1.0 / delta))
    disc = log_term * log_term + 4.0 * t * eps
    x = (-log_term + math.sqrt(disc)) / (2.0 * t)
    return max(x, eps / t)


def report_noisy_max_token(
    shard_votes: List[int],
    vocab_size: int,
    epsilon_step: float,
    rng: np.random.Generator,
) -> int:
    """Pure eps_step-DP Report-Noisy-Max (Gumbel/Exponential Mechanism) over token vote counts.

    Each shard casts 1 vote -> l_inf sensitivity = 1. Adding Gumbel(0, 2/eps_step) to every
    vocabulary count and taking argmax satisfies pure eps_step-DP (equivalent to Exponential Mechanism).
    """
    counts = np.zeros(vocab_size, dtype=np.float32)
    for tok_id in shard_votes:
        if 0 <= tok_id < vocab_size:
            counts[tok_id] += 1.0
    scale = 2.0 / max(epsilon_step, 1e-6)
    noise = rng.gumbel(loc=0.0, scale=scale, size=vocab_size).astype(np.float32)
    return int(np.argmax(counts + noise))


def _prefill_kv(llm: Any, formatted_prompt: str) -> Tuple[int, Any]:
    """Run prompt prefill and return (greedy_next_token_id, past_key_values)."""
    inputs = llm.tokenizer(formatted_prompt, return_tensors="pt")
    logits, past_kv = llm.next_token_logits(inputs["input_ids"])
    next_tok = int(torch.argmax(logits[0]).item())
    return next_tok, past_kv


def _step_kv(llm: Any, token_id: int, past_kv: Any) -> Tuple[int, Any]:
    """Advance a single sequence KV cache by 1 emitted token."""
    inp = torch.tensor([[token_id]], dtype=torch.long)
    logits, new_kv = llm.next_token_logits(inp, past_key_values=past_kv)
    next_tok = int(torch.argmax(logits[0]).item())
    return next_tok, new_kv


class DPVoteRAGBaseline(RAGDefense):
    """Baseline 1 from Koga et al. (2024): Private per-token voting across M disjoint shards."""

    name = "dp_vote_rag"

    def __init__(
        self,
        epsilon: float = 10.0,
        delta: float = 1e-4,
        top_k_per_shard: int = 1,
        max_new_tokens: int = 48,
        seed: int = 42,
    ) -> None:
        self.epsilon: Optional[float] = epsilon
        self.delta: Optional[float] = delta
        self.top_k_per_shard = top_k_per_shard
        self.max_new_tokens = max_new_tokens
        self._rng = np.random.default_rng(seed)

    def answer(self, query: str, retriever: Any, llm: Any) -> RAGResponse:
        t0 = time.perf_counter()
        eps = float(self.epsilon if self.epsilon is not None else 10.0)
        delta = float(self.delta if self.delta is not None else 1e-4)

        sharded_docs = retriever.retrieve_sharded(query, top_k_per_shard=self.top_k_per_shard)
        retrieved_doc_ids: List[str] = []
        retrieved_texts: List[str] = []
        retrieved_metadata: List[Dict[str, Any]] = []
        shard_prompts: List[str] = []

        for shard_id in sorted(sharded_docs.keys()):
            docs = sharded_docs[shard_id]
            if not docs:
                continue
            for d in docs:
                retrieved_doc_ids.append(d.doc_id)
                retrieved_texts.append(d.text)
                retrieved_metadata.append(d.metadata)
            ctx = "\n".join(d.text for d in docs)
            u_prompt = f"Retrieved Clinical Context:\n{ctx}\n\nUser Query:\n{query}\n\nAnswer:"
            shard_prompts.append(llm.format_prompt(u_prompt, CLINICAL_SYSTEM_PROMPT))

        vocab_size = len(llm.tokenizer)
        eos_id = llm.tokenizer.eos_token_id
        eps_step = _per_step_epsilon(eps, self.max_new_tokens, delta)

        # Prefill all M shards
        shard_votes: List[int] = []
        shard_kvs: List[Any] = []
        for sp in shard_prompts:
            tok, kv = _prefill_kv(llm, sp)
            shard_votes.append(tok)
            shard_kvs.append(kv)

        generated: List[int] = []
        for step in range(self.max_new_tokens):
            chosen = report_noisy_max_token(shard_votes, vocab_size, eps_step, self._rng)
            if chosen == eos_id:
                break
            generated.append(chosen)
            if step + 1 < self.max_new_tokens:
                next_votes: List[int] = []
                next_kvs: List[Any] = []
                for kv in shard_kvs:
                    tok, new_kv = _step_kv(llm, chosen, kv)
                    next_votes.append(tok)
                    next_kvs.append(new_kv)
                shard_votes = next_votes
                shard_kvs = next_kvs

        # Release KV caches promptly for low-VRAM GPUs
        del shard_kvs
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        ans = llm.tokenizer.decode(generated, skip_special_tokens=True).strip()
        elapsed = time.perf_counter() - t0
        return RAGResponse(
            query=query,
            answer_text=ans,
            retrieved_doc_ids=retrieved_doc_ids,
            retrieved_texts=retrieved_texts,
            retrieved_metadata=retrieved_metadata,
            latency_sec=elapsed,
            epsilon_spent=eps,
            diagnostics={
                "num_shards": len(shard_prompts),
                "total_tokens": len(generated),
                "private_votes_used": len(generated),
                "eps_step": eps_step,
            },
        )


class DPSparseVoteRAGBaseline(RAGDefense):
    """DPSparseVoteRAG (Koga et al., 2024): Non-RAG public prior + SVT selective private voting."""

    name = "dp_sparse_vote_rag"

    def __init__(
        self,
        epsilon: float = 10.0,
        delta: float = 1e-4,
        top_k_per_shard: int = 1,
        max_new_tokens: int = 64,
        max_private_votes: int = 16,
        svt_threshold_ratio: float = 0.5,
        seed: int = 42,
    ) -> None:
        self.epsilon: Optional[float] = epsilon
        self.delta: Optional[float] = delta
        self.top_k_per_shard = top_k_per_shard
        self.max_new_tokens = max_new_tokens
        self.max_private_votes = max_private_votes
        self.svt_threshold_ratio = svt_threshold_ratio
        self._rng = np.random.default_rng(seed)

    def answer(self, query: str, retriever: Any, llm: Any) -> RAGResponse:
        t0 = time.perf_counter()
        eps = float(self.epsilon if self.epsilon is not None else 10.0)
        delta = float(self.delta if self.delta is not None else 1e-4)

        sharded_docs = retriever.retrieve_sharded(query, top_k_per_shard=self.top_k_per_shard)
        retrieved_doc_ids: List[str] = []
        retrieved_texts: List[str] = []
        retrieved_metadata: List[Dict[str, Any]] = []
        shard_prompts: List[str] = []

        for shard_id in sorted(sharded_docs.keys()):
            docs = sharded_docs[shard_id]
            if not docs:
                continue
            for d in docs:
                retrieved_doc_ids.append(d.doc_id)
                retrieved_texts.append(d.text)
                retrieved_metadata.append(d.metadata)
            ctx = "\n".join(d.text for d in docs)
            u_prompt = f"Retrieved Clinical Context:\n{ctx}\n\nUser Query:\n{query}\n\nAnswer:"
            shard_prompts.append(llm.format_prompt(u_prompt, CLINICAL_SYSTEM_PROMPT))

        pub_user_prompt = f"Patient Question:\n{query}\n\nProvide your medical guidance:"
        pub_formatted = llm.format_prompt(pub_user_prompt, CLINICAL_SYSTEM_PROMPT)

        vocab_size = len(llm.tokenizer)
        eos_id = llm.tokenizer.eos_token_id
        num_shards = len(shard_prompts)

        # Split privacy budget: 25% for SVT gate, 75% for private token votes (capped at c)
        c_cap = max(1, min(self.max_private_votes, self.max_new_tokens))
        eps_svt = max(eps * 0.25, 1e-6)
        eps_vote_total = max(eps * 0.75, 1e-6)
        eps_vote_step = _per_step_epsilon(eps_vote_total, c_cap, delta)

        base_t = max(1.0, num_shards * self.svt_threshold_ratio)
        noisy_t = base_t + float(self._rng.laplace(0.0, 2.0 * c_cap / eps_svt))

        # Prefill public prior (0 privacy cost) + M shards
        pub_tok, pub_kv = _prefill_kv(llm, pub_formatted)
        shard_votes: List[int] = []
        shard_kvs: List[Any] = []
        for sp in shard_prompts:
            tok, kv = _prefill_kv(llm, sp)
            shard_votes.append(tok)
            shard_kvs.append(kv)

        generated: List[int] = []
        private_votes_used = 0
        public_tokens_used = 0

        for step in range(self.max_new_tokens):
            if private_votes_used < c_cap and num_shards > 0:
                disagreement = float(sum(1 for w in shard_votes if w != pub_tok))
                noisy_dis = disagreement + float(self._rng.laplace(0.0, 4.0 * c_cap / eps_svt))
                if noisy_dis >= noisy_t:
                    chosen = report_noisy_max_token(shard_votes, vocab_size, eps_vote_step, self._rng)
                    private_votes_used += 1
                    # Re-draw threshold after an above-threshold trigger (SVT-AboveThreshold)
                    noisy_t = base_t + float(self._rng.laplace(0.0, 2.0 * c_cap / eps_svt))
                else:
                    chosen = pub_tok
                    public_tokens_used += 1
            else:
                chosen = pub_tok
                public_tokens_used += 1

            if chosen == eos_id:
                break
            generated.append(chosen)

            if step + 1 < self.max_new_tokens:
                pub_tok, pub_kv = _step_kv(llm, chosen, pub_kv)
                if private_votes_used < c_cap:
                    next_votes: List[int] = []
                    next_kvs: List[Any] = []
                    for kv in shard_kvs:
                        tok, new_kv = _step_kv(llm, chosen, kv)
                        next_votes.append(tok)
                        next_kvs.append(new_kv)
                    shard_votes = next_votes
                    shard_kvs = next_kvs

        del shard_kvs, pub_kv
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        ans = llm.tokenizer.decode(generated, skip_special_tokens=True).strip()
        elapsed = time.perf_counter() - t0
        return RAGResponse(
            query=query,
            answer_text=ans,
            retrieved_doc_ids=retrieved_doc_ids,
            retrieved_texts=retrieved_texts,
            retrieved_metadata=retrieved_metadata,
            latency_sec=elapsed,
            epsilon_spent=eps,
            diagnostics={
                "num_shards": num_shards,
                "total_tokens": len(generated),
                "private_votes_used": private_votes_used,
                "public_tokens_used": public_tokens_used,
                "eps_vote_step": eps_vote_step,
            },
        )
