"""Run the 4-pillar DP-RAG evaluation suite for a chosen baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import yaml

from dp_rag.baselines.base import RAGDefense
from dp_rag.baselines.reference import NonRAGBaseline, VanillaRAGBaseline
from dp_rag.data.healthcaremagic import load_jsonl
from dp_rag.eval.runner import BenchmarkRunner
from dp_rag.llm.engine import HFLocalEngine
from dp_rag.retrieval.faiss_index import MedicalRetriever


def build_baseline(name: str, cfg: Dict) -> RAGDefense:
    max_tokens = int(cfg.get("max_new_tokens", 128))
    temperature = float(cfg.get("temperature", 0.0))
    top_k = int(cfg.get("retrieval_top_k", 3))
    if name == "non_rag":
        return NonRAGBaseline(max_new_tokens=max_tokens, temperature=temperature)
    if name == "vanilla_rag":
        return VanillaRAGBaseline(top_k=top_k, max_new_tokens=max_tokens, temperature=temperature)
    raise ValueError(f"Unknown baseline: {name}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DP-RAG evaluation benchmark.")
    parser.add_argument("--config", type=str, default="configs/medical_base.yaml")
    parser.add_argument("--baseline", type=str, required=True, choices=["non_rag", "vanilla_rag"])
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
    run_tag = f"{'smoke_' if args.smoke else ''}{args.baseline}"
    run_dir = results_dir / run_tag
    cache_path = results_dir / "llm_cache.jsonl"

    llm = HFLocalEngine(
        model_name=model_name,
        device="auto",
        cache_path=cache_path,
        use_cache=bool(cfg.get("use_cache", True)),
    )

    defense = build_baseline(args.baseline, cfg)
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
