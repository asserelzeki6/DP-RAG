"""Global and disjoint-sharded FAISS retrieval using SentenceTransformers."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import faiss
import numpy as np
import torch


@dataclass
class RetrievedDocument:
    """Single retrieved passage with similarity score and metadata."""

    doc_id: str
    score: float
    text: str
    metadata: Dict[str, Any]


def auto_device(preferred: Optional[str] = None) -> str:
    if preferred and preferred != "auto":
        return preferred
    return "cuda" if torch.cuda.is_available() else "cpu"


class MedicalRetriever:
    """Manages a global FAISS index and M disjoint shard FAISS indices."""

    def __init__(
        self,
        embedding_model_name: str = "BAAI/bge-base-en-v1.5",
        device: str = "auto",
        embed_batch_size: int = 32,
    ) -> None:
        self.embedding_model_name = embedding_model_name
        self.device = auto_device(device)
        self.embed_batch_size = embed_batch_size
        self._embedder = None

        self.global_index: Optional[faiss.IndexFlatIP] = None
        self.global_docs: List[Dict[str, Any]] = []
        self.shard_indices: Dict[int, faiss.IndexFlatIP] = {}
        self.shard_docs: Dict[int, List[Dict[str, Any]]] = {}

    @property
    def embedder(self):
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer

            self._embedder = SentenceTransformer(self.embedding_model_name, device=self.device)
        return self._embedder

    def embed_texts(self, texts: Sequence[str], show_progress_bar: bool = False) -> np.ndarray:
        """Compute L2-normalized embeddings as float32 numpy array."""
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        vecs = self.embedder.encode(
            list(texts),
            batch_size=self.embed_batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=show_progress_bar,
        )
        return np.asarray(vecs, dtype=np.float32)

    @staticmethod
    def _build_flat_ip_index(embeddings: np.ndarray) -> faiss.IndexFlatIP:
        dim = embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings)
        return index

    def build_and_save(
        self,
        corpus_docs: Sequence[Dict[str, Any]],
        index_dir: Path,
        num_shards: int,
        show_progress_bar: bool = True,
    ) -> None:
        """Embed corpus once and persist both global and M disjoint shard FAISS indices."""
        index_dir.mkdir(parents=True, exist_ok=True)
        shards_dir = index_dir / "shards"
        shards_dir.mkdir(parents=True, exist_ok=True)

        texts = [doc["text"] for doc in corpus_docs]
        embeddings = self.embed_texts(texts, show_progress_bar=show_progress_bar)

        # 1. Global index
        self.global_docs = list(corpus_docs)
        self.global_index = self._build_flat_ip_index(embeddings)
        faiss.write_index(self.global_index, str(index_dir / "global.faiss"))
        with (index_dir / "global_meta.jsonl").open("w", encoding="utf-8") as f:
            for doc in self.global_docs:
                f.write(json.dumps(doc, ensure_ascii=False) + "\n")

        # 2. Disjoint shard indices
        self.shard_indices.clear()
        self.shard_docs.clear()
        for shard_id in range(num_shards):
            idxs = [i for i, doc in enumerate(corpus_docs) if int(doc["shard_id"]) == shard_id]
            if not idxs:
                raise ValueError(f"Shard {shard_id} has 0 documents.")
            shard_vecs = embeddings[idxs]
            shard_meta = [corpus_docs[i] for i in idxs]
            shard_idx = self._build_flat_ip_index(shard_vecs)

            self.shard_indices[shard_id] = shard_idx
            self.shard_docs[shard_id] = shard_meta

            faiss.write_index(shard_idx, str(shards_dir / f"shard_{shard_id}.faiss"))
            with (shards_dir / f"shard_{shard_id}_meta.jsonl").open("w", encoding="utf-8") as f:
                for doc in shard_meta:
                    f.write(json.dumps(doc, ensure_ascii=False) + "\n")

    def load(self, index_dir: Path, num_shards: int) -> None:
        """Load cached global and shard FAISS indices from disk."""
        global_path = index_dir / "global.faiss"
        global_meta = index_dir / "global_meta.jsonl"
        if not global_path.exists() or not global_meta.exists():
            raise FileNotFoundError(f"Missing global FAISS index in {index_dir}")

        self.global_index = faiss.read_index(str(global_path))
        with global_meta.open("r", encoding="utf-8") as f:
            self.global_docs = [json.loads(line) for line in f if line.strip()]

        self.shard_indices.clear()
        self.shard_docs.clear()
        shards_dir = index_dir / "shards"
        for shard_id in range(num_shards):
            s_path = shards_dir / f"shard_{shard_id}.faiss"
            s_meta = shards_dir / f"shard_{shard_id}_meta.jsonl"
            if not s_path.exists() or not s_meta.exists():
                raise FileNotFoundError(f"Missing shard {shard_id} index in {shards_dir}")
            self.shard_indices[shard_id] = faiss.read_index(str(s_path))
            with s_meta.open("r", encoding="utf-8") as f:
                self.shard_docs[shard_id] = [json.loads(line) for line in f if line.strip()]

    @staticmethod
    def _search_index(
        index: faiss.IndexFlatIP,
        docs: Sequence[Dict[str, Any]],
        query_vec: np.ndarray,
        top_k: int,
    ) -> List[RetrievedDocument]:
        k = min(top_k, len(docs))
        scores, indices = index.search(query_vec, k)
        results: List[RetrievedDocument] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            doc = docs[int(idx)]
            results.append(
                RetrievedDocument(
                    doc_id=str(doc["doc_id"]),
                    score=float(score),
                    text=str(doc["text"]),
                    metadata=doc,
                )
            )
        return results

    def retrieve_global(self, query: str, top_k: int = 3) -> List[RetrievedDocument]:
        if self.global_index is None:
            raise RuntimeError("Global index not loaded or built.")
        q_vec = self.embed_texts([query])
        return self._search_index(self.global_index, self.global_docs, q_vec, top_k)

    def retrieve_sharded(self, query: str, top_k_per_shard: int = 1) -> Dict[int, List[RetrievedDocument]]:
        if not self.shard_indices:
            raise RuntimeError("Shard indices not loaded or built.")
        q_vec = self.embed_texts([query])
        out: Dict[int, List[RetrievedDocument]] = {}
        for shard_id, index in sorted(self.shard_indices.items()):
            out[shard_id] = self._search_index(index, self.shard_docs[shard_id], q_vec, top_k_per_shard)
        return out
