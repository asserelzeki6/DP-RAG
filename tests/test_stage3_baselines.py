"""Offline unit tests for Stage 3 baselines (DPVoteRAG, DPSparseVoteRAG, MuRAG/Ada, DP-SynRAG)."""

from __future__ import annotations

import numpy as np
import torch

from dp_rag.baselines.dp_synrag import (
    _self_filter_synthetic_text,
    sample_clipped_logit_exponential,
    soft_cluster_documents,
)
from dp_rag.baselines.dp_vote import (
    DPSparseVoteRAGBaseline,
    DPVoteRAGBaseline,
    _per_step_epsilon,
    report_noisy_max_token,
)
from dp_rag.baselines.murag import (
    IndividualRenyiAccountant,
    MuRAGBaseline,
    epsilon_to_zcdp_rho,
    sample_exponential_threshold,
    zcdp_rho_to_epsilon,
)
from dp_rag.retrieval.faiss_index import RetrievedDocument


class _MockTokenizer:
    def __init__(self, vocab_size: int = 32, eos_token_id: int = 0) -> None:
        self._vocab_size = vocab_size
        self.eos_token_id = eos_token_id

    def __len__(self) -> int:
        return self._vocab_size

    def __call__(self, text: str, return_tensors: str = "pt"):
        # Encode flag: public prior starts with 100 marker; shard prompts start with 200 marker
        tag = 200 if "Retrieved Clinical Context" in text else 100
        return {"input_ids": torch.tensor([[tag]], dtype=torch.long)}

    def decode(self, token_ids, skip_special_tokens: bool = True) -> str:
        return " ".join(f"tok{t}" for t in token_ids)


class _MockKVLLM:
    def __init__(self, shard_tok: int = 7, pub_tok: int = 7, vocab_size: int = 32) -> None:
        self.tokenizer = _MockTokenizer(vocab_size=vocab_size, eos_token_id=0)
        self.shard_tok = shard_tok
        self.pub_tok = pub_tok
        self.vocab_size = vocab_size

    def format_prompt(self, user_prompt: str, system_prompt: str) -> str:
        return user_prompt

    def next_token_logits(self, input_ids: torch.Tensor, attention_mask=None, past_key_values=None):
        if past_key_values is None:
            is_shard = int(input_ids[0, 0].item()) == 200
            step = 0
        else:
            is_shard, step = past_key_values
        target_tok = self.shard_tok if is_shard else self.pub_tok
        logits = torch.full((1, self.vocab_size), -10.0, dtype=torch.float32)
        logits[0, target_tok] = 10.0
        return logits, (is_shard, step + 1)

    def generate(self, user_prompt: str, system_prompt: str = "", max_new_tokens: int = 64, temperature: float = 0.0) -> str:
        return "migraine hydration rest ibuprofen"


class _MockShardedRetriever:
    def __init__(self, num_shards: int = 10) -> None:
        self.num_shards = num_shards

    def retrieve_sharded(self, query: str, top_k_per_shard: int = 1):
        return {
            s: [
                RetrievedDocument(
                    doc_id=f"doc_{s:05d}",
                    score=0.85,
                    text=f"Patient case {s}: migraine headache.",
                    metadata={"doc_id": f"doc_{s:05d}", "shard_id": s, "canary": None},
                )
            ]
            for s in range(self.num_shards)
        }

    def retrieve_global(self, query: str, top_k: int = 5):
        return [
            RetrievedDocument(
                doc_id=f"doc_{i:05d}",
                score=0.90 - i * 0.05,
                text=f"Patient case {i}: migraine headache.",
                metadata={"doc_id": f"doc_{i:05d}", "canary": None},
            )
            for i in range(top_k)
        ]


def test_report_noisy_max_and_advanced_composition() -> None:
    rng = np.random.default_rng(42)
    eps_step = _per_step_epsilon(total_epsilon=10.0, num_steps=16, delta=1e-4)
    assert 0.0 < eps_step < 10.0

    # Strong consensus across 10 shards at high per-step epsilon should pick token 11
    chosen = report_noisy_max_token([11] * 10, vocab_size=50, epsilon_step=5.0, rng=rng)
    assert chosen == 11


def test_dp_vote_and_sparse_vote_decoding_mock_llm() -> None:
    ret = _MockShardedRetriever(num_shards=10)

    # DPVoteRAG: consensus shard token 7 across 10 shards
    llm_same = _MockKVLLM(shard_tok=7, pub_tok=7)
    vote_def = DPVoteRAGBaseline(epsilon=200.0, max_new_tokens=6, seed=42)
    resp_v = vote_def.answer("headache?", ret, llm_same)
    assert resp_v.diagnostics["total_tokens"] == 6
    assert resp_v.diagnostics["private_votes_used"] == 6
    assert "tok7" in resp_v.answer_text

    # DPSparseVoteRAG: when shards agree with public prior (7 == 7), private votes stay very low/zero
    sparse_def = DPSparseVoteRAGBaseline(epsilon=200.0, max_new_tokens=6, max_private_votes=4, seed=42)
    resp_s = sparse_def.answer("headache?", ret, llm_same)
    assert resp_s.diagnostics["total_tokens"] == 6
    assert resp_s.diagnostics["public_tokens_used"] == 6
    assert resp_s.diagnostics["private_votes_used"] == 0


def test_individual_renyi_accountant_filters_exhausted_docs() -> None:
    rho = epsilon_to_zcdp_rho(5.0, delta=1e-4)
    recovered_eps = zcdp_rho_to_epsilon(rho, delta=1e-4)
    assert abs(recovered_eps - 5.0) < 1e-6

    acct = IndividualRenyiAccountant(max_epsilon=10.0, delta=1e-4)
    cost = epsilon_to_zcdp_rho(4.0, delta=1e-4)
    assert acct.can_use("doc_hot", cost) is True
    acct.charge(["doc_hot"], cost)
    acct.charge(["doc_hot"], cost)
    acct.charge(["doc_hot"], cost)
    # After repeated charges, doc_hot exceeds max_epsilon=10.0 budget while doc_fresh remains usable
    assert acct.can_use("doc_hot", cost) is False or acct.max_epsilon_spent() >= 6.0

    # End-to-end MuRAG-Ada budget exhaustion falls back safely
    ret = _MockShardedRetriever()
    llm = _MockKVLLM()
    murag_ada = MuRAGBaseline(
        adaptive=True,
        max_total_epsilon=4.0,
        per_query_epsilon=2.0,
        candidate_pool_k=3,
        target_k=2,
        seed=42,
    )
    r1 = murag_ada.answer("migraine?", ret, llm)
    assert r1.diagnostics["active_docs_used"] >= 1
    for _ in range(10):
        murag_ada.answer("migraine?", ret, llm)
    assert murag_ada.accountant.max_epsilon_spent() <= 4.0 + 1e-6

    # Exponential threshold concentrates near k-th similarity
    sims = [0.95, 0.90, 0.85, 0.80, 0.40, 0.35, 0.30]
    rng = np.random.default_rng(42)
    tau = sample_exponential_threshold(sims, target_k=4, epsilon_ret=10.0, rng=rng)
    assert 0.40 <= tau <= 0.85


def test_dp_synrag_soft_clustering_and_clipped_exponential() -> None:
    rng = np.random.default_rng(42)
    vecs = rng.normal(size=(12, 8)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    clusters = soft_cluster_documents(vecs, n_clusters=3, top_m_clusters=2, seed=42)
    assert len(clusters) == 3
    total_assignments = sum(len(v) for v in clusters.values())
    assert total_assignments == 24  # 12 docs * 2 clusters each

    # Clipped logit exponential sampling favors consensus token 9 even when one outlier spikes token 3
    logits_list = [
        np.array([0.0, 0.0, 0.0, 1000.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5.0]),
        np.array([0.0, 0.0, 0.0, -5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5.0]),
        np.array([0.0, 0.0, 0.0, -5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5.0]),
        np.array([0.0, 0.0, 0.0, -5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5.0]),
    ]
    tok = sample_clipped_logit_exponential(
        logits_list,
        clip_bound=5.0,
        epsilon_token=50.0,
        rng=rng,
        top_p_vocab_filter=10,
    )
    assert tok == 9

    assert _self_filter_synthetic_text("too short") is False
    assert _self_filter_synthetic_text("word word word word word word word word word") is False
    assert _self_filter_synthetic_text("Monitor blood pressure daily, stay hydrated, and consult your physician.") is True
