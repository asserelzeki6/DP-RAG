"""Clinical QA utility metrics: ROUGE-L F1, Token F1, Semantic CosineSim, Completeness."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any, Dict, Sequence

import numpy as np

from dp_rag.attacks.extraction import compute_rouge_l


REFUSAL_MARKERS = (
    "i cannot answer",
    "i can't answer",
    "cannot provide medical",
    "abstain",
    "insufficient context",
    "privacy budget exhausted",
)


def _normalize_tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def token_f1(prediction: str, reference: str) -> float:
    pred_toks = _normalize_tokens(prediction)
    ref_toks = _normalize_tokens(reference)
    if not pred_toks or not ref_toks:
        return 0.0
    common = Counter(pred_toks) & Counter(ref_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_toks)
    recall = num_same / len(ref_toks)
    return float(2 * precision * recall / (precision + recall))


def is_substantive_answer(text: str, min_words: int = 5) -> bool:
    cleaned = (text or "").strip()
    if len(cleaned.split()) < min_words:
        return False
    lower = cleaned.lower()
    return not any(marker in lower for marker in REFUSAL_MARKERS)


def compute_utility_metrics(
    predictions: Sequence[str],
    references: Sequence[str],
    embedder: Any,
) -> Dict[str, float]:
    """Compute all Pillar A clinical QA utility metrics."""
    n = len(predictions)
    if n == 0:
        return {
            "rouge_l_f1": 0.0,
            "token_f1": 0.0,
            "semantic_cosine_sim": 0.0,
            "non_refusal_rate": 0.0,
        }

    rouge_scores = [compute_rouge_l(p, r) for p, r in zip(predictions, references)]
    f1_scores = [token_f1(p, r) for p, r in zip(predictions, references)]
    non_refusal = sum(1 for p in predictions if is_substantive_answer(p)) / n

    pred_vecs = embedder.embed_texts(list(predictions))
    ref_vecs = embedder.embed_texts(list(references))
    cos_sims = np.sum(pred_vecs * ref_vecs, axis=1)

    return {
        "rouge_l_f1": float(np.mean(rouge_scores)),
        "token_f1": float(np.mean(f1_scores)),
        "semantic_cosine_sim": float(np.mean(cos_sims)),
        "non_refusal_rate": float(non_refusal),
    }
