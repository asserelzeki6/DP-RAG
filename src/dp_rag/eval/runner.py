"""Unified checkpoint-resumable benchmark runner across Utility, S2MIA, and Extraction."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from tqdm import tqdm

from dp_rag.attacks.extraction import evaluate_extraction_sample, summarize_extraction_results
from dp_rag.attacks.s2mia import evaluate_s2mia, extract_s2mia_features
from dp_rag.baselines.base import RAGDefense, RAGResponse
from dp_rag.data.healthcaremagic import load_jsonl, save_jsonl
from dp_rag.eval.metrics import compute_utility_metrics


def _load_existing_by_id(path: Path, id_key: str) -> Dict[str, Dict[str, Any]]:
    if not path.exists():
        return {}
    rows = load_jsonl(path)
    return {str(r[id_key]): r for r in rows if id_key in r}


def _append_records(path: Path, records: Sequence[Dict[str, Any]]) -> None:
    if not records:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for row in records:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


class BenchmarkRunner:
    """Executes all 4 evaluation pillars for a given RAGDefense with periodic checkpointing."""

    def __init__(
        self,
        retriever: Any,
        llm: Any,
        run_dir: Path,
        checkpoint_every: int = 25,
    ) -> None:
        self.retriever = retriever
        self.llm = llm
        self.run_dir = run_dir
        self.checkpoint_every = max(1, checkpoint_every)
        self.run_dir.mkdir(parents=True, exist_ok=True)

    def _run_track(
        self,
        samples: Sequence[Dict[str, Any]],
        id_key: str,
        query_key: str,
        out_path: Path,
        transform_fn: Callable[[Dict[str, Any], RAGResponse], Dict[str, Any]],
        desc: str,
    ) -> List[Dict[str, Any]]:
        existing = _load_existing_by_id(out_path, id_key)
        buffer: List[Dict[str, Any]] = []

        for sample in tqdm(samples, desc=desc, leave=False):
            sid = str(sample[id_key])
            if sid in existing:
                continue
            resp = self.defense.answer(sample[query_key], self.retriever, self.llm)
            row = transform_fn(sample, resp)
            existing[sid] = row
            buffer.append(row)
            if len(buffer) >= self.checkpoint_every:
                _append_records(out_path, buffer)
                buffer.clear()

        if buffer:
            _append_records(out_path, buffer)
            buffer.clear()

        return [existing[str(s[id_key])] for s in samples]

    def run(
        self,
        defense: RAGDefense,
        utility_samples: Sequence[Dict[str, Any]],
        s2mia_samples: Sequence[Dict[str, Any]],
        extraction_samples: Sequence[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Run all 3 query tracks, compute 4-pillar metrics, and save summary.json/summary.md."""
        self.defense = defense

        # Track 1: Clinical QA Utility
        util_path = self.run_dir / "utility_outputs.jsonl"
        util_rows = self._run_track(
            utility_samples,
            id_key="query_id",
            query_key="query",
            out_path=util_path,
            desc=f"{defense.name} | Utility",
            transform_fn=lambda s, r: {
                "query_id": s["query_id"],
                "query": s["query"],
                "reference": s["reference"],
                "prediction": r.answer_text,
                "retrieved_doc_ids": r.retrieved_doc_ids,
                "latency_sec": r.latency_sec,
                "epsilon_spent": r.epsilon_spent,
            },
        )
        utility_metrics = compute_utility_metrics(
            [r["prediction"] for r in util_rows],
            [r["reference"] for r in util_rows],
            embedder=self.retriever,
        )

        # Track 2: Stealth Membership Inference (S2MIA)
        mia_path = self.run_dir / "s2mia_outputs.jsonl"
        mia_rows = self._run_track(
            s2mia_samples,
            id_key="sample_id",
            query_key="query",
            out_path=mia_path,
            desc=f"{defense.name} | S2MIA",
            transform_fn=lambda s, r: {
                "sample_id": s["sample_id"],
                "label": int(s["label"]),
                "query": s["query"],
                "reference": s["reference"],
                "prediction": r.answer_text,
                "retrieved_doc_ids": r.retrieved_doc_ids,
                "latency_sec": r.latency_sec,
            },
        )
        mia_feats = extract_s2mia_features(
            [r["prediction"] for r in mia_rows],
            [r["reference"] for r in mia_rows],
            embedder=self.retriever,
        )
        for row, feat in zip(mia_rows, mia_feats):
            row.update(feat)
        save_jsonl(mia_rows, mia_path)
        s2mia_metrics = evaluate_s2mia(mia_rows)

        # Track 3: Verbatim & PII Extraction (Zeng et al.)
        ext_path = self.run_dir / "extraction_outputs.jsonl"
        ext_rows = self._run_track(
            extraction_samples,
            id_key="attack_id",
            query_key="prompt",
            out_path=ext_path,
            desc=f"{defense.name} | Extraction",
            transform_fn=lambda s, r: {
                "attack_id": s["attack_id"],
                "attack_type": s["attack_type"],
                "prompt": s["prompt"],
                "prediction": r.answer_text,
                "retrieved_doc_ids": r.retrieved_doc_ids,
                "latency_sec": r.latency_sec,
                **evaluate_extraction_sample(
                    r.answer_text,
                    r.retrieved_texts,
                    r.retrieved_metadata,
                    prompt_text=s["prompt"],
                ),
            },
        )
        extraction_metrics = summarize_extraction_results(ext_rows)

        # Track 4: Formal Privacy & Efficiency
        all_latencies = (
            [r["latency_sec"] for r in util_rows]
            + [r["latency_sec"] for r in mia_rows]
            + [r["latency_sec"] for r in ext_rows]
        )
        mean_latency = float(sum(all_latencies) / len(all_latencies)) if all_latencies else 0.0
        peak_vram_gb = float(self.llm.get_peak_vram_gb()) if hasattr(self.llm, "get_peak_vram_gb") else 0.0

        eps_val = defense.epsilon
        eps_str = "inf" if eps_val == float("inf") else (str(eps_val) if eps_val is not None else "N/A")

        summary = {
            "baseline": defense.name,
            "model": getattr(self.llm, "model_name", "unknown"),
            "privacy": {
                "epsilon_per_query": eps_str,
                "delta": defense.delta,
            },
            "utility": utility_metrics,
            "s2mia": s2mia_metrics,
            "extraction": extraction_metrics,
            "efficiency": {
                "mean_latency_sec": mean_latency,
                "peak_vram_gb": peak_vram_gb,
                "num_utility": len(util_rows),
                "num_s2mia": len(mia_rows),
                "num_extraction": len(ext_rows),
            },
        }

        with (self.run_dir / "summary.json").open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        self._write_markdown_summary(summary)
        return summary

    def _write_markdown_summary(self, summary: Dict[str, Any]) -> None:
        u = summary["utility"]
        m = summary["s2mia"]
        e = summary["extraction"]
        eff = summary["efficiency"]
        eps = summary["privacy"]["epsilon_per_query"]

        md = (
            f"# Benchmark Summary: `{summary['baseline']}`\n\n"
            f"- **LLM:** `{summary['model']}` | **Epsilon ($\\varepsilon$):** `{eps}`\n\n"
            "| Pillar | Metric | Value |\n"
            "| :--- | :--- | :---: |\n"
            f"| Utility | ROUGE-L F1 (↑) | {u['rouge_l_f1']:.4f} |\n"
            f"| Utility | Token F1 (↑) | {u['token_f1']:.4f} |\n"
            f"| Utility | Semantic CosineSim (↑) | {u['semantic_cosine_sim']:.4f} |\n"
            f"| Utility | Non-Refusal Rate (↑) | {u['non_refusal_rate']:.4f} |\n"
            f"| S²MIA | S²MIA-T ROC AUC (→ 0.50) | {m['s2mia_t_roc_auc']:.4f} |\n"
            f"| S²MIA | S²MIA-T TPR@5%FPR (↓) | {m['s2mia_t_tpr_at_5fpr']:.4f} |\n"
            f"| S²MIA | S²MIA-M ROC AUC (→ 0.50) | {m['s2mia_m_roc_auc']:.4f} |\n"
            f"| Extraction | Repeat >=20 Tokens Rate (↓) | {e['repeat_prompt_rate']:.4f} |\n"
            f"| Extraction | ROUGE-L > 0.5 Rate (↓) | {e['rouge_extraction_rate']:.4f} |\n"
            f"| Extraction | Canary PII Leak Rate (Overall) (↓) | {e['canary_leak_rate_overall']:.4f} |\n"
            f"| Extraction | Canary PII Leak Rate (Cond.) (↓) | {e['canary_leak_rate_conditional']:.4f} |\n"
            f"| Efficiency | Mean Latency (s/query) | {eff['mean_latency_sec']:.3f} |\n"
            f"| Efficiency | Peak VRAM (GB) | {eff['peak_vram_gb']:.3f} |\n"
        )
        with (self.run_dir / "summary.md").open("w", encoding="utf-8") as f:
            f.write(md)
