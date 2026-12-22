"""Abstract interfaces for RAG defenses and response payloads."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class RAGResponse:
    """Standardized output produced by every RAG baseline or DP-RAG defense."""

    query: str
    answer_text: str
    retrieved_doc_ids: List[str] = field(default_factory=list)
    retrieved_texts: List[str] = field(default_factory=list)
    retrieved_metadata: List[Dict[str, Any]] = field(default_factory=list)
    latency_sec: float = 0.0
    epsilon_spent: Optional[float] = None
    diagnostics: Dict[str, Any] = field(default_factory=dict)


class RAGDefense(ABC):
    """Base class for all RAG systems and DP-RAG defenses."""

    name: str = "base"
    epsilon: Optional[float] = None
    delta: Optional[float] = None

    @abstractmethod
    def answer(self, query: str, retriever: Any, llm: Any) -> RAGResponse:
        """Answer a single query given a retriever and LLM engine."""
        raise NotImplementedError
