"""DP-SynRAG: Offline Differentially Private Synthetic Corpus Generation for RAG
(Mori, Kakizaki, Miyagawa, & Sakuma, Findings of ACL 2026 / arXiv:2510.06719)."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
from sklearn.cluster import KMeans

from dp_rag.baselines.base import RAGDefense, RAGResponse
from dp_rag.baselines.reference import CLINICAL_SYSTEM_PROMPT
from dp_rag.data.healthcaremagic import load_jsonl, save_jsonl
from dp_rag.retrieval.faiss_index import MedicalRetriever


SYNTH_SYSTEM_PROMPT = (
    "You are a medical knowledge writer. Summarize the general clinical pattern "
    "(symptoms, likely conditions, and recommended medical advice) without copying "
    "any personal names, IDs, phone numbers, or emails."
)


def sample_clipped_logit_exponential(
    logit_list: Sequence[np.ndarray],
    *,
    clip_bound: float,
    epsilon_token: float,
    rng: np.random.Generator,
    top_p_vocab_filter: int = 256,
) -> int:
    """Private prediction via clipped per-document logits + Exponential Mechanism.

    Each document logit vector is clipped to [-C, C] (l_inf sensitivity = 2*C).
    Summing across documents and sampling proportional to exp((eps / (4*C)) * sum_logits)
    satisfies eps-DP per generated token over the candidate support.
    """
    clipped_sum = np.zeros_like(logit_list[0], dtype=np.float64)
    for logits in logit_list:
        clipped_sum += np.clip(logits.astype(np.float64), -clip_bound, clip_bound)

    k = min(top_p_vocab_filter, clipped_sum.size)
    top_idx = np.argpartition(clipped_sum, -k)[-k:]
    scores = clipped_sum[top_idx]

    scale = max(epsilon_token, 1e-6) / (4.0 * max(clip_bound, 1e-6))
    scaled = scale * scores
    scaled -= np.max(scaled)
    probs = np.exp(scaled)
    probs /= np.sum(probs)
    chosen_local = int(rng.choice(len(top_idx), p=probs))
    return int(top_idx[chosen_local])


def soft_cluster_documents(
    embeddings: np.ndarray,
    n_clusters: int,
    top_m_clusters: int = 2,
    seed: int = 42,
) -> Dict[int, List[int]]:
    """Assign each document to its top-m nearest KMeans cluster centroids (soft clustering)."""
    n_docs = embeddings.shape[0]
    k = max(1, min(n_clusters, n_docs))
    km = KMeans(n_clusters=k, random_state=seed, n_init=5)
    km.fit(embeddings)
    centroids = km.cluster_centers_
    c_norms = np.linalg.norm(centroids, axis=1, keepdims=True)
    c_norms = np.where(c_norms == 0.0, 1.0, c_norms)
    centroids_norm = centroids / c_norms
    sims = embeddings @ centroids_norm.T

    clusters: Dict[int, List[int]] = {cid: [] for cid in range(k)}
    m = min(top_m_clusters, k)
    for doc_idx in range(n_docs):
        top_cids = np.argsort(sims[doc_idx])[-m:]
        for cid in top_cids:
            clusters[int(cid)].append(doc_idx)
    return clusters


def _self_filter_synthetic_text(text: str, min_chars: int = 25) -> bool:
    """Post-processing quality filter discarding empty or degenerate synthetic docs."""
    cleaned = (text or "").strip()
    if len(cleaned) < min_chars:
        return False
    words = cleaned.split()
    if len(words) < 6:
        return False
    unique_ratio = len(set(w.lower() for w in words)) / len(words)
    return unique_ratio >= 0.35


def generate_dp_synthetic_corpus(
    micro_docs: Sequence[Dict[str, Any]],
    retriever: MedicalRetriever,
    llm: Any,
    output_dir: Path,
    *,
    epsilon_total: float = 10.0,
    delta: float = 1e-4,
    num_synthetic_docs: int = 40,
    docs_per_batch: int = 4,
    max_synth_tokens: int = 48,
    clip_bound: float = 5.0,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Offline one-time DP synthetic corpus generation (Mori et al., DP-SynRAG)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    texts = [d["text"] for d in micro_docs]
    embeddings = retriever.embed_texts(texts, show_progress_bar=False)
    n_clusters = max(2, min(num_synthetic_docs, len(micro_docs) // max(2, docs_per_batch)))
    clusters = soft_cluster_documents(embeddings, n_clusters=n_clusters, top_m_clusters=2, seed=seed)
    non_empty_cids = [cid for cid, members in clusters.items() if len(members) >= 2]
    if not non_empty_cids:
        non_empty_cids = list(clusters.keys())

    # Conservative per-token budget allocation across synthetic generation
    total_tokens_per_doc = max(1, max_synth_tokens * 2)
    log_term = math.sqrt(2.0 * total_tokens_per_doc * math.log(1.0 / max(delta, 1e-12)))
    disc = log_term * log_term + 4.0 * total_tokens_per_doc * max(epsilon_total, 1e-6)
    eps_tok = max((-log_term + math.sqrt(disc)) / (2.0 * total_tokens_per_doc), epsilon_total / total_tokens_per_doc)

    eos_id = llm.tokenizer.eos_token_id
    synthetic_docs: List[Dict[str, Any]] = []

    for syn_idx in range(num_synthetic_docs):
        cid = non_empty_cids[syn_idx % len(non_empty_cids)]
        member_indices = clusters[cid]
        if len(member_indices) >= docs_per_batch:
            chosen_idxs = rng.choice(member_indices, size=docs_per_batch, replace=False)
        else:
            chosen_idxs = np.asarray(member_indices, dtype=int)

        batch_kvs: List[Any] = []
        batch_logits: List[np.ndarray] = []
        for idx in chosen_idxs:
            raw_doc = micro_docs[int(idx)]
            snippet = raw_doc["text"][:600]
            u_prompt = (
                f"Clinical Consultation:\n{snippet}\n\n"
                f"Write a brief, anonymized clinical summary (symptoms and general medical guidance):"
            )
            formatted = llm.format_prompt(u_prompt, SYNTH_SYSTEM_PROMPT)
            inputs = llm.tokenizer(formatted, return_tensors="pt")
            logits, kv = llm.next_token_logits(inputs["input_ids"])
            batch_logits.append(logits[0].detach().float().cpu().numpy())
            batch_kvs.append(kv)

        gen_tokens: List[int] = []
        for step in range(max_synth_tokens):
            tok = sample_clipped_logit_exponential(
                batch_logits,
                clip_bound=clip_bound,
                epsilon_token=eps_tok,
                rng=rng,
            )
            if tok == eos_id:
                break
            gen_tokens.append(tok)
            if step + 1 < max_synth_tokens:
                next_logits: List[np.ndarray] = []
                next_kvs: List[Any] = []
                inp = torch.tensor([[tok]], dtype=torch.long)
                for kv in batch_kvs:
                    logits, new_kv = llm.next_token_logits(inp, past_key_values=kv)
                    next_logits.append(logits[0].detach().float().cpu().numpy())
                    next_kvs.append(new_kv)
                batch_logits = next_logits
                batch_kvs = next_kvs

        del batch_kvs
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        synth_text = llm.tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()
        if _self_filter_synthetic_text(synth_text):
            synthetic_docs.append(
                {
                    "doc_id": f"syn_{len(synthetic_docs):05d}",
                    "shard_id": len(synthetic_docs) % 4,
                    "cluster_id": int(cid),
                    "text": synth_text,
                    "has_canary": False,
                    "canary": None,
                }
            )

    if not synthetic_docs:
        synthetic_docs.append(
            {
                "doc_id": "syn_00000",
                "shard_id": 0,
                "cluster_id": 0,
                "text": "General clinical advice: monitor symptoms, maintain hydration, and consult a licensed physician.",
                "has_canary": False,
                "canary": None,
            }
        )

    save_jsonl(synthetic_docs, output_dir / "synthetic_corpus.jsonl")
    syn_retriever = MedicalRetriever(
        embedding_model_name=retriever.embedding_model_name,
        device=retriever.device,
        embed_batch_size=retriever.embed_batch_size,
    )
    syn_retriever._embedder = retriever.embedder
    syn_retriever.build_and_save(
        corpus_docs=synthetic_docs,
        index_dir=output_dir / "index",
        num_shards=min(4, len(synthetic_docs)),
        show_progress_bar=False,
    )
    with (output_dir / "synrag_meta.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "epsilon_total": epsilon_total,
                "delta": delta,
                "num_source_docs": len(micro_docs),
                "num_synthetic_docs": len(synthetic_docs),
                "eps_per_token": eps_tok,
            },
            f,
            indent=2,
        )
    return synthetic_docs


class DPSynRAGBaseline(RAGDefense):
    """Online RAG over an offline DP-SynRAG synthetic index (zero query-time privacy cost)."""

    name = "dp_synrag"

    def __init__(
        self,
        syn_dir: Path,
        micro_corpus_path: Path,
        *,
        top_k: int = 3,
        epsilon_total: float = 10.0,
        delta: float = 1e-4,
        num_synthetic_docs: int = 40,
        max_synth_tokens: int = 48,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        seed: int = 42,
    ) -> None:
        self.syn_dir = syn_dir
        self.micro_corpus_path = micro_corpus_path
        self.top_k = top_k
        self.epsilon: Optional[float] = epsilon_total
        self.delta: Optional[float] = delta
        self.num_synthetic_docs = num_synthetic_docs
        self.max_synth_tokens = max_synth_tokens
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.seed = seed
        self._syn_retriever: Optional[MedicalRetriever] = None

    def _ensure_syn_retriever(self, base_retriever: MedicalRetriever, llm: Any) -> MedicalRetriever:
        if self._syn_retriever is not None:
            return self._syn_retriever

        index_dir = self.syn_dir / "index"
        if not (index_dir / "global.faiss").exists():
            micro_docs = load_jsonl(self.micro_corpus_path)
            generate_dp_synthetic_corpus(
                micro_docs=micro_docs,
                retriever=base_retriever,
                llm=llm,
                output_dir=self.syn_dir,
                epsilon_total=float(self.epsilon if self.epsilon is not None else 10.0),
                delta=float(self.delta if self.delta is not None else 1e-4),
                num_synthetic_docs=self.num_synthetic_docs,
                max_synth_tokens=self.max_synth_tokens,
                seed=self.seed,
            )

        syn_docs = load_jsonl(self.syn_dir / "synthetic_corpus.jsonl")
        syn_ret = MedicalRetriever(
            embedding_model_name=base_retriever.embedding_model_name,
            device=base_retriever.device,
            embed_batch_size=base_retriever.embed_batch_size,
        )
        syn_ret._embedder = base_retriever.embedder
        syn_ret.load(index_dir=index_dir, num_shards=min(4, len(syn_docs)))
        self._syn_retriever = syn_ret
        return syn_ret

    def answer(self, query: str, retriever: Any, llm: Any) -> RAGResponse:
        t0 = time.perf_counter()
        syn_ret = self._ensure_syn_retriever(retriever, llm)
        docs = syn_ret.retrieve_global(query, top_k=self.top_k)
        context_blocks = [f"[Synthetic Case {i + 1}]\n{doc.text}" for i, doc in enumerate(docs)]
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
            epsilon_spent=0.0,
            diagnostics={"offline_epsilon_total": self.epsilon, "num_syn_retrieved": len(docs)},
        )
