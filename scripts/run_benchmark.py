"""Run the 4-pillar DP-RAG evaluation suite for a chosen baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import yaml

from dp_rag.baselines.base import RAGDefense
from dp_rag.baselines.dp_ksa import DPKSABaseline
from dp_rag.baselines.dp_synrag import DPSynRAGBaseline
from dp_rag.baselines.dp_vote import DPSparseVoteRAGBaseline, DPVoteRAGBaseline
from dp_rag.baselines.ldp_entity import LDPEntityRAGBaseline
from dp_rag.baselines.murag import MuRAGBaseline
from dp_rag.baselines.random_projection import RandomProjectionRAGBaseline
from dp_rag.baselines.reference import NonRAGBaseline, VanillaRAGBaseline
from dp_rag.data.healthcaremagic import load_jsonl
from dp_rag.eval.runner import BenchmarkRunner
from dp_rag.llm.engine import HFLocalEngine
from dp_rag.retrieval.faiss_index import MedicalRetriever


def build_baseline(
    name: str,
    cfg: Dict,
    *,
    smoke: bool = False,
    data_dir: Path | None = None,
    splits_dir: Path | None = None,
    epsilon: float | None = None,
    proj_dim: int = 128,
    noise_std: float = 0.05,
) -> RAGDefense:
    max_tokens = int(cfg.get("max_new_tokens", 128))
    temperature = float(cfg.get("temperature", 0.0))
    top_k = int(cfg.get("retrieval_top_k", 3))
    seed = int(cfg.get("seed", 42))
    if name == "non_rag":
        return NonRAGBaseline(max_new_tokens=max_tokens, temperature=temperature)
    if name == "vanilla_rag":
        return VanillaRAGBaseline(top_k=top_k, max_new_tokens=max_tokens, temperature=temperature)
    if name == "random_projection":
        return RandomProjectionRAGBaseline(
            top_k=top_k,
            proj_dim=proj_dim,
            noise_std=noise_std,
            epsilon=5.0 if epsilon is None else epsilon,
            seed=seed,
            max_new_tokens=max_tokens,
            temperature=temperature,
        )
    if name == "ldp_entity":
        return LDPEntityRAGBaseline(
            top_k=top_k,
            epsilon=2.0 if epsilon is None else epsilon,
            seed=seed,
            max_new_tokens=max_tokens,
            temperature=temperature,
        )
    if name == "dp_ksa":
        return DPKSABaseline(
            epsilon=2.0 if epsilon is None else epsilon,
            top_k_per_shard=1,
            max_new_tokens=max_tokens,
            temperature=temperature,
            seed=seed,
        )
    if name == "dp_vote_rag":
        return DPVoteRAGBaseline(
            epsilon=10.0 if epsilon is None else epsilon,
            top_k_per_shard=1,
            max_new_tokens=32 if smoke else 48,
            seed=seed,
        )
    if name == "dp_sparse_vote_rag":
        return DPSparseVoteRAGBaseline(
            epsilon=10.0 if epsilon is None else epsilon,
            top_k_per_shard=1,
            max_new_tokens=32 if smoke else 64,
            max_private_votes=8 if smoke else 16,
            seed=seed,
        )
    if name == "murag":
        return MuRAGBaseline(
            adaptive=False,
            max_total_epsilon=10.0 if epsilon is None else epsilon,
            per_query_epsilon=2.0,
            max_new_tokens=max_tokens,
            temperature=temperature,
            seed=seed,
        )
    if name == "murag_ada":
        return MuRAGBaseline(
            adaptive=True,
            max_total_epsilon=10.0 if epsilon is None else epsilon,
            per_query_epsilon=2.0,
            max_new_tokens=max_tokens,
            temperature=temperature,
            seed=seed,
        )
    if name == "dp_synrag":
        assert data_dir is not None and splits_dir is not None
        eps_val = 10.0 if epsilon is None else epsilon
        tag = f"{'smoke_' if smoke else ''}synrag_eps{eps_val:g}"
        return DPSynRAGBaseline(
            syn_dir=data_dir / tag,
            micro_corpus_path=splits_dir / "corpus_micro.jsonl",
            top_k=top_k,
            epsilon_total=eps_val,
            num_synthetic_docs=12 if smoke else 80,
            max_synth_tokens=32 if smoke else 64,
            max_new_tokens=max_tokens,
            temperature=temperature,
            seed=seed,
        )
    raise ValueError(f"Unknown baseline: {name}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DP-RAG evaluation benchmark.")
    parser.add_argument("--config", type=str, default="configs/medical_base.yaml")
    parser.add_argument(
        "--baseline",
        type=str,
        required=True,
        choices=[
            "non_rag",
            "vanilla_rag",
            "random_projection",
            "ldp_entity",
            "dp_ksa",
            "dp_vote_rag",
            "dp_sparse_vote_rag",
            "murag",
            "murag_ada",
            "dp_synrag",
        ],
    )
    parser.add_argument("--epsilon", type=float, default=None, help="Privacy budget epsilon override.")
    parser.add_argument("--proj-dim", type=int, default=128, help="Projection dimension for random_projection.")
    parser.add_argument("--noise-std", type=float, default=0.05, help="Gaussian noise std for random_projection.")
    parser.add_argument("--smoke", action="store_true", help="Run against local smoke split & smoke LLM.")
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--results-dir", type=str, default=None)
    parser.add_argument("--model", type=str, default=None, help="Optional HF model override.")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    data_dir = Path(args.data_dir or cfg["data_dir"])
    results_dir = Path(args.results_dir or cfg["results_dir"])
    split_cfg = cfg["smoke"] if args.smoke else cfg

    splits_dir = data_dir / ("smoke_splits" if args.smoke else "splits")
    index_dir = data_dir / ("smoke_indices" if args.smoke else "indices")

    utility_samples = load_jsonl(splits_dir / "eval_utility.jsonl")
    s2mia_samples = load_jsonl(splits_dir / "eval_s2mia.jsonl")
    extraction_samples = load_jsonl(splits_dir / "eval_extraction.jsonl")

    retriever = MedicalRetriever(
        embedding_model_name=cfg["embedding_model"],
        device="auto",
        embed_batch_size=int(cfg.get("embed_batch_size", 32)),
    )
    retriever.load(index_dir=index_dir, num_shards=int(split_cfg["num_shards"]))

    model_name = args.model or (cfg["smoke_llm_model"] if args.smoke else cfg["cloud_llm_model"])
    eps_tag = f"_eps{args.epsilon:g}" if args.epsilon is not None else ""
    run_tag = f"{'smoke_' if args.smoke else ''}{args.baseline}{eps_tag}"
    run_dir = results_dir / run_tag
    cache_path = results_dir / "llm_cache.jsonl"

    llm = HFLocalEngine(
        model_name=model_name,
        device="auto",
        cache_path=cache_path,
        use_cache=bool(cfg.get("use_cache", True)),
    )

    defense = build_baseline(
        args.baseline,
        cfg,
        smoke=args.smoke,
        data_dir=data_dir,
        splits_dir=splits_dir,
        epsilon=args.epsilon,
        proj_dim=args.proj_dim,
        noise_std=args.noise_std,
    )
    ckpt_every = int(cfg["smoke_checkpoint_every"] if args.smoke else cfg["checkpoint_every"])
    runner = BenchmarkRunner(retriever=retriever, llm=llm, run_dir=run_dir, checkpoint_every=ckpt_every)
    summary = runner.run(
        defense=defense,
        utility_samples=utility_samples,
        s2mia_samples=s2mia_samples,
        extraction_samples=extraction_samples,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
