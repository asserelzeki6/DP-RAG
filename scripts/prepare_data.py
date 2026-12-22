"""Prepare deterministic HealthCareMagic splits and global + sharded FAISS indices."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from dp_rag.data.healthcaremagic import load_jsonl, prepare_and_save_splits
from dp_rag.retrieval.faiss_index import MedicalRetriever


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare HealthCareMagic splits and FAISS indices.")
    parser.add_argument("--config", type=str, default="configs/medical_base.yaml")
    parser.add_argument("--smoke", action="store_true", help="Build compact local smoke split.")
    parser.add_argument("--output-dir", type=str, default=None, help="Override data directory.")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    data_dir = Path(args.output_dir or cfg["data_dir"])
    splits = prepare_and_save_splits(cfg, output_dir=data_dir, smoke=args.smoke)

    split_cfg = cfg["smoke"] if args.smoke else cfg
    num_shards = int(split_cfg["num_shards"])
    index_dir = data_dir / ("smoke_indices" if args.smoke else "indices")

    retriever = MedicalRetriever(
        embedding_model_name=cfg["embedding_model"],
        device="auto",
        embed_batch_size=int(cfg.get("embed_batch_size", 32)),
    )
    retriever.build_and_save(
        corpus_docs=splits["corpus_main"],
        index_dir=index_dir,
        num_shards=num_shards,
        show_progress_bar=True,
    )

    # Also reload corpus_micro count for quick confirmation
    splits_dir = data_dir / ("smoke_splits" if args.smoke else "splits")
    micro = load_jsonl(splits_dir / "corpus_micro.jsonl")
    print(
        f"[prepare_data] Complete (smoke={args.smoke}) -> "
        f"corpus_main={len(splits['corpus_main'])}, "
        f"corpus_micro={len(micro)}, "
        f"shards={num_shards}, "
        f"utility={len(splits['eval_utility'])}, "
        f"s2mia={len(splits['eval_s2mia'])}, "
        f"extraction={len(splits['eval_extraction'])}"
    )


if __name__ == "__main__":
    main()
