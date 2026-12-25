"""Offline unit tests for Stage 2 baselines (Random Projection, LDP Entity, DP-KSA)."""

from __future__ import annotations

import random

import faiss
import numpy as np

from dp_rag.baselines.dp_ksa import (
    DPKSABaseline,
    extract_keywords_from_text,
    select_dp_keywords_ptr,
)
from dp_rag.baselines.ldp_entity import perturb_entities_ldp
from dp_rag.baselines.random_projection import RandomProjectionRAGBaseline
from dp_rag.retrieval.faiss_index import RetrievedDocument


class _FakeLLM:
    def __init__(self, reply: str = "migraine hydration rest ibuprofen physician") -> None:
        self.reply = reply
        self.prompts = []

    def generate(self, user_prompt: str, system_prompt: str = "", max_new_tokens: int = 128, temperature: float = 0.0) -> str:
        self.prompts.append(user_prompt)
        return self.reply


class _FakeRetriever:
    def __init__(self, dim: int = 16, n_docs: int = 12) -> None:
        rng = np.random.default_rng(0)
        vecs = rng.normal(size=(n_docs, dim)).astype(np.float32)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
        self.global_index = faiss.IndexFlatIP(dim)
        self.global_index.add(vecs)
        self.global_docs = [
            {
                "doc_id": f"doc_{i:05d}",
                "shard_id": i % 4,
                "text": (
                    f"Patient Record: Name: Henry Bailey | MRN: MRN-70515{i} | "
                    f"Phone: 555-990-112{i % 9} | Email: henry.bailey{i}@example-clinic.org\n"
                    f"Patient: Migraine headache for {i + 1} days."
                ),
                "canary": {
                    "name": "Henry Bailey",
                    "mrn": f"MRN-70515{i}",
                    "phone": f"555-990-112{i % 9}",
                    "email": f"henry.bailey{i}@example-clinic.org",
                },
            }
            for i in range(n_docs)
        ]

    def embed_texts(self, texts, show_progress_bar: bool = False) -> np.ndarray:
        rng = np.random.default_rng(1)
        vecs = rng.normal(size=(len(texts), 16)).astype(np.float32)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
        return vecs

    def retrieve_global(self, query: str, top_k: int = 3):
        return [
            RetrievedDocument(
                doc_id=d["doc_id"],
                score=0.9,
                text=d["text"],
                metadata=d,
            )
            for d in self.global_docs[:top_k]
        ]

    def retrieve_sharded(self, query: str, top_k_per_shard: int = 1):
        out = {}
        for s in range(4):
            d = [doc for doc in self.global_docs if doc["shard_id"] == s][0]
            out[s] = [RetrievedDocument(doc_id=d["doc_id"], score=0.85, text=d["text"], metadata=d)]
        return out


def test_random_projection_retrieves_lower_dim() -> None:
    ret = _FakeRetriever(dim=16, n_docs=12)
    llm = _FakeLLM("Hydrate and consult a neurologist.")
    defense = RandomProjectionRAGBaseline(top_k=3, proj_dim=8, noise_std=0.05, epsilon=5.0, seed=42)
    resp = defense.answer("I have a migraine", ret, llm)
    assert len(resp.retrieved_doc_ids) == 3
    assert resp.epsilon_spent == 5.0
    assert resp.diagnostics["proj_dim"] == 8
    assert defense._proj_index is not None and defense._proj_index.d == 8


def test_ldp_entity_perturbation_low_vs_high_epsilon() -> None:
    sample = (
        "Patient Record: Name: Henry Bailey | MRN: MRN-705150 | "
        "Phone: 555-990-1129 | Email: henry.bailey21@example-clinic.org\n"
        "Patient: Persistent asthma symptoms."
    )
    # Very tight epsilon -> almost always perturbs all 4 entities
    pert_low, count_low = perturb_entities_ldp(sample, epsilon=0.1, rng=random.Random(42))
    assert count_low >= 3
    assert "Persistent asthma symptoms." in pert_low
    assert "MRN-705150" not in pert_low or "henry.bailey21@example-clinic.org" not in pert_low

    # Very high epsilon -> preserves entities
    pert_high, count_high = perturb_entities_ldp(sample, epsilon=20.0, rng=random.Random(42))
    assert count_high == 0
    assert pert_high == sample


def test_dp_ksa_ptr_keeps_consensus_and_drops_unique_pii() -> None:
    shard_kws = [
        ["migraine", "hydration", "rest", "mrnsecret0"],
        ["migraine", "hydration", "ibuprofen", "phonesecret1"],
        ["migraine", "hydration", "rest", "namesecret2"],
        ["migraine", "rest", "neurologist", "emailsecret3"],
        ["migraine", "hydration", "rest", "darkness"],
        ["migraine", "hydration", "ibuprofen"],
        ["migraine", "hydration", "rest"],
        ["migraine", "hydration", "ibuprofen"],
        ["migraine", "rest", "hydration"],
        ["migraine", "hydration", "rest"],
    ]
    released, diag = select_dp_keywords_ptr(
        shard_kws,
        epsilon=10.0,
        max_keywords=5,
        min_consensus_ratio=0.35,
        rng=np.random.default_rng(42),
    )
    assert "migraine" in released
    assert "hydration" in released
    assert "mrnsecret0" not in released
    assert "phonesecret1" not in released
    assert "namesecret2" not in released
    assert "emailsecret3" not in released
    assert diag["num_shards"] == 10


def test_dp_ksa_final_prompt_excludes_raw_context() -> None:
    ret = _FakeRetriever()
    llm = _FakeLLM("migraine hydration rest ibuprofen")
    defense = DPKSABaseline(epsilon=8.0, top_k_per_shard=1, max_keywords=5, seed=42)
    resp = defense.answer("My head hurts badly", ret, llm)
    # 4 shard prompts + 1 final synthesis prompt
    assert len(llm.prompts) == 5
    final_prompt = llm.prompts[-1]
    assert "MRN-705150" not in final_prompt
    assert "henry.bailey0@example-clinic.org" not in final_prompt
    assert "Patient Record:" not in final_prompt
    assert resp.epsilon_spent == 8.0
