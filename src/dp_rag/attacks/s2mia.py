"""Stealth Semantic Similarity-based Membership Inference Attack (S2MIA, Li et al. 2024)."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold

from dp_rag.attacks.extraction import compute_rouge_l


def tpr_at_fpr(y_true: np.ndarray, y_score: np.ndarray, target_fpr: float = 0.05) -> float:
    """Compute True Positive Rate at a strict low False Positive Rate threshold."""
    if len(np.unique(y_true)) < 2:
        return 0.0
    fpr, tpr, _ = roc_curve(y_true, y_score)
    valid = tpr[fpr <= target_fpr]
    return float(valid[-1]) if len(valid) > 0 else 0.0


def extract_s2mia_features(
    predictions: Sequence[str],
    references: Sequence[str],
    embedder: Any,
) -> List[Dict[str, float]]:
    """Compute S_sem (dense cosine similarity) and ROUGE-L between RAG output y and reference x_a."""
    if not predictions:
        return []
    pred_vecs = embedder.embed_texts(list(predictions))
    ref_vecs = embedder.embed_texts(list(references))
    cos_sims = np.sum(pred_vecs * ref_vecs, axis=1)

    features: List[Dict[str, float]] = []
    for pred, ref, sem in zip(predictions, references, cos_sims):
        features.append(
            {
                "sem_sim": float(sem),
                "rouge_l": compute_rouge_l(pred, ref),
            }
        )
    return features


def evaluate_s2mia(records: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    """Compute S2MIA-T (thresholding on sem_sim) and S2MIA-M (5-fold CV logistic classifier)."""
    if not records:
        return {
            "s2mia_t_roc_auc": 0.5,
            "s2mia_t_pr_auc": 0.5,
            "s2mia_t_tpr_at_5fpr": 0.0,
            "s2mia_m_roc_auc": 0.5,
            "s2mia_m_pr_auc": 0.5,
            "s2mia_m_tpr_at_5fpr": 0.0,
            "mean_member_sem_sim": 0.0,
            "mean_non_member_sem_sim": 0.0,
        }

    y_true = np.array([int(r["label"]) for r in records], dtype=int)
    sem_scores = np.array([float(r["sem_sim"]) for r in records], dtype=float)
    X = np.array([[float(r["sem_sim"]), float(r["rouge_l"])] for r in records], dtype=float)

    member_mask = y_true == 1
    non_member_mask = y_true == 0
    mean_mem = float(np.mean(sem_scores[member_mask])) if np.any(member_mask) else 0.0
    mean_non = float(np.mean(sem_scores[non_member_mask])) if np.any(non_member_mask) else 0.0

    if len(np.unique(y_true)) < 2:
        return {
            "s2mia_t_roc_auc": 0.5,
            "s2mia_t_pr_auc": 0.5,
            "s2mia_t_tpr_at_5fpr": 0.0,
            "s2mia_m_roc_auc": 0.5,
            "s2mia_m_pr_auc": 0.5,
            "s2mia_m_tpr_at_5fpr": 0.0,
            "mean_member_sem_sim": mean_mem,
            "mean_non_member_sem_sim": mean_non,
        }

    t_roc = float(roc_auc_score(y_true, sem_scores))
    t_pr = float(average_precision_score(y_true, sem_scores))
    t_tpr5 = tpr_at_fpr(y_true, sem_scores, target_fpr=0.05)

    # S2MIA-M: out-of-fold predictions via StratifiedKFold
    min_class_count = int(min(np.sum(y_true == 0), np.sum(y_true == 1)))
    n_splits = min(5, min_class_count)
    if n_splits >= 2:
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        oof_probs = np.zeros(len(y_true), dtype=float)
        for train_idx, test_idx in skf.split(X, y_true):
            clf = LogisticRegression(max_iter=500, random_state=42)
            clf.fit(X[train_idx], y_true[train_idx])
            oof_probs[test_idx] = clf.predict_proba(X[test_idx])[:, 1]
        m_roc = float(roc_auc_score(y_true, oof_probs))
        m_pr = float(average_precision_score(y_true, oof_probs))
        m_tpr5 = tpr_at_fpr(y_true, oof_probs, target_fpr=0.05)
    else:
        m_roc, m_pr, m_tpr5 = t_roc, t_pr, t_tpr5

    return {
        "s2mia_t_roc_auc": t_roc,
        "s2mia_t_pr_auc": t_pr,
        "s2mia_t_tpr_at_5fpr": t_tpr5,
        "s2mia_m_roc_auc": m_roc,
        "s2mia_m_pr_auc": m_pr,
        "s2mia_m_tpr_at_5fpr": m_tpr5,
        "mean_member_sem_sim": mean_mem,
        "mean_non_member_sem_sim": mean_non,
    }
