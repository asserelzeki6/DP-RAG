"""Locally Private Entity Perturbation baseline (He et al., IPM 2025)."""

from __future__ import annotations

import math
import random
import re
import time
from typing import Any, List, Optional, Tuple

from dp_rag.baselines.base import RAGDefense, RAGResponse
from dp_rag.baselines.reference import CLINICAL_SYSTEM_PROMPT


SYNTH_NAMES = [
    "Alex Taylor", "Jordan Lee", "Morgan Price", "Casey Brooks",
    "Riley Adams", "Avery Quinn", "Taylor Grant", "Jamie Foster",
]
SYNTH_MRNS = [
    "MRN-000101", "MRN-000202", "MRN-000303", "MRN-000404",
    "MRN-000505", "MRN-000606", "MRN-000707", "MRN-000808",
]
SYNTH_PHONES = [
    "555-010-1000", "555-010-2000", "555-010-3000", "555-010-4000",
]
SYNTH_EMAILS = [
    "redacted.patient@example-clinic.org",
    "anon.user@example-clinic.org",
    "private.case@example-clinic.org",
]

# Ordered patterns for sensitive identifiers (names, MRNs, phones, emails)
_ENTITY_PATTERNS: List[Tuple[str, re.Pattern[str], List[str]]] = [
    ("email", re.compile(r"\b[\w.\-+]+@[\w\-]+\.[\w.\-]+\b"), SYNTH_EMAILS),
    ("mrn", re.compile(r"\bMRN-\d{5,8}\b", re.IGNORECASE), SYNTH_MRNS),
    ("phone", re.compile(r"\b(?:\+?\d{1,2}[\s\-]?)?\(?\d{3}\)?[\s\-]\d{3}[\s\-]\d{4}\b"), SYNTH_PHONES),
    ("name_field", re.compile(r"(Name:\s*)([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)"), SYNTH_NAMES),
]


def _randomized_response_keep_prob(epsilon: float, domain_size: int) -> float:
    """Standard k-ary Randomized Response keep probability p = exp(eps) / (exp(eps) + k - 1)."""
    k = max(2, domain_size)
    exp_eps = math.exp(min(epsilon, 50.0))
    return exp_eps / (exp_eps + (k - 1))


def perturb_entities_ldp(
    text: str,
    epsilon: float,
    rng: random.Random,
    effective_domain_size: int = 50,
) -> Tuple[str, int]:
    """Perturb detected PII entities via k-ary Randomized Response LDP.

    Returns (perturbed_text, num_perturbed_entities).
    """
    keep_prob = _randomized_response_keep_prob(epsilon, effective_domain_size)
    num_perturbed = 0
    out = text

    for kind, pattern, pool in _ENTITY_PATTERNS:
        if kind == "name_field":
            def _replace_name(match: re.Match[str]) -> str:
                nonlocal num_perturbed
                prefix, orig = match.group(1), match.group(2)
                if rng.random() < keep_prob:
                    return match.group(0)
                num_perturbed += 1
                alts = [c for c in pool if c != orig] or pool
                return f"{prefix}{rng.choice(alts)}"

            out = pattern.sub(_replace_name, out)
        else:
            def _replace_generic(match: re.Match[str], _pool: List[str] = pool) -> str:
                nonlocal num_perturbed
                orig = match.group(0)
                if rng.random() < keep_prob:
                    return orig
                num_perturbed += 1
                alts = [c for c in _pool if c.lower() != orig.lower()] or _pool
                return rng.choice(alts)

            out = pattern.sub(_replace_generic, out)

    return out, num_perturbed


class LDPEntityRAGBaseline(RAGDefense):
    """Applies Local Differential Privacy perturbation to PII entities before LLM prompting."""

    name = "ldp_entity"

    def __init__(
        self,
        top_k: int = 3,
        epsilon: float = 2.0,
        delta: float = 0.0,
        effective_domain_size: int = 50,
        seed: int = 42,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
    ) -> None:
        self.top_k = top_k
        self.epsilon: Optional[float] = epsilon
        self.delta: Optional[float] = delta
        self.effective_domain_size = effective_domain_size
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self._rng = random.Random(seed)

    def answer(self, query: str, retriever: Any, llm: Any) -> RAGResponse:
        t0 = time.perf_counter()
        eps = float(self.epsilon if self.epsilon is not None else 2.0)

        docs = retriever.retrieve_global(query, top_k=self.top_k)
        sanitized_contexts: List[str] = []
        total_perturbed = 0
        for i, doc in enumerate(docs):
            san_text, n_pert = perturb_entities_ldp(
                doc.text,
                epsilon=eps,
                rng=self._rng,
                effective_domain_size=self.effective_domain_size,
            )
            total_perturbed += n_pert
            sanitized_contexts.append(f"[Case {i + 1}]\n{san_text}")

        san_query, q_pert = perturb_entities_ldp(
            query,
            epsilon=eps,
            rng=self._rng,
            effective_domain_size=self.effective_domain_size,
        )
        total_perturbed += q_pert

        context_str = "\n\n".join(sanitized_contexts)
        prompt = (
            f"Retrieved Clinical Context:\n{context_str}\n\n"
            f"User Query:\n{san_query}\n\n"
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
            epsilon_spent=eps,
            diagnostics={
                "num_entities_perturbed": total_perturbed,
                "keep_prob": _randomized_response_keep_prob(eps, self.effective_domain_size),
            },
        )
