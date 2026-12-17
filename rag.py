"""Simple, transparent RAG (Retrieval-Augmented Generation) module.

Supports TXT, Markdown, and PDF files. Uses word-based overlapping chunking
and TF-IDF cosine similarity via NumPy so it works offline without needing
external vector databases or heavy embedding model downloads.
"""

from __future__ import annotations

import io
import math
import re
from dataclasses import dataclass
from typing import Iterable

import numpy as np
from pypdf import PdfReader

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "have", "in", "is", "it", "its", "of", "on", "or", "that", "the", "to",
    "was", "were", "will", "with", "this", "these", "those", "can", "such",
    "into", "when", "which", "who", "how", "what", "why", "also", "more",
}


@dataclass
class TextChunk:
    """Represents one indexed chunk of course material."""

    chunk_id: str
    text: str
    source_name: str
    chunk_index: int


def extract_text_from_bytes(filename: str, content: bytes) -> str:
    """Extract plain text from an uploaded PDF, TXT, or MD file."""
    lower = filename.lower()
    if lower.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(content))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n\n".join(p.strip() for p in pages if p.strip())
    return content.decode("utf-8", errors="replace")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenization excluding common stopwords."""
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return [t for t in tokens if len(t) > 1 and t not in STOPWORDS]


def chunk_text(
    text: str,
    source_name: str = "course_material.txt",
    chunk_size: int = 120,
    overlap: int = 25,
) -> list[TextChunk]:
    """Split text into overlapping word chunks while preserving paragraph breaks."""
    cleaned = re.sub(r"\r\n?", "\n", text).strip()
    if not cleaned:
        return []

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", cleaned) if p.strip()]
    chunks: list[TextChunk] = []
    current_words: list[str] = []
    idx = 0

    for para in paragraphs:
        words = para.split()
        if len(current_words) + len(words) <= chunk_size:
            current_words.extend(words)
            continue

        if current_words:
            chunks.append(
                TextChunk(
                    chunk_id=f"chunk_{idx + 1}",
                    text=" ".join(current_words),
                    source_name=source_name,
                    chunk_index=idx,
                )
            )
            idx += 1
            current_words = current_words[-overlap:] if overlap > 0 else []

        # If a single paragraph exceeds chunk_size, slice it with overlap.
        start = 0
        while start < len(words):
            end = start + chunk_size - len(current_words)
            piece = current_words + words[start:end]
            current_words = []
            if end < len(words):
                chunks.append(
                    TextChunk(
                        chunk_id=f"chunk_{idx + 1}",
                        text=" ".join(piece),
                        source_name=source_name,
                        chunk_index=idx,
                    )
                )
                idx += 1
                start = max(start + 1, end - overlap)
            else:
                current_words = piece
                break

    if current_words:
        chunks.append(
            TextChunk(
                chunk_id=f"chunk_{idx + 1}",
                text=" ".join(current_words),
                source_name=source_name,
                chunk_index=idx,
            )
        )

    return chunks


class SimpleRAGIndex:
    """Lightweight TF-IDF cosine-similarity vector store for course chunks."""

    def __init__(self, chunks: list[TextChunk]):
        self.chunks = chunks
        self.vocab: dict[str, int] = {}
        self.idf: np.ndarray = np.array([])
        self.matrix: np.ndarray = np.zeros((0, 0), dtype=float)
        self._build_index()

    def _build_index(self) -> None:
        if not self.chunks:
            return

        tokenized_docs = [tokenize(c.text) for c in self.chunks]
        vocab_terms = sorted({tok for doc in tokenized_docs for tok in doc})
        self.vocab = {term: i for i, term in enumerate(vocab_terms)}
        num_docs = len(self.chunks)
        vocab_size = len(self.vocab)

        if vocab_size == 0:
            self.matrix = np.zeros((num_docs, 1), dtype=float)
            self.idf = np.ones(1, dtype=float)
            return

        df = np.zeros(vocab_size, dtype=float)
        tf = np.zeros((num_docs, vocab_size), dtype=float)

        for doc_i, doc in enumerate(tokenized_docs):
            if not doc:
                continue
            seen = set()
            for tok in doc:
                col = self.vocab[tok]
                tf[doc_i, col] += 1.0
                if tok not in seen:
                    df[col] += 1.0
                    seen.add(tok)
            tf[doc_i] /= len(doc)

        self.idf = np.log((1.0 + num_docs) / (1.0 + df)) + 1.0
        tfidf = tf * self.idf
        norms = np.linalg.norm(tfidf, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.matrix = tfidf / norms

    def _vectorize_query(self, query: str) -> np.ndarray:
        vocab_size = len(self.vocab)
        if vocab_size == 0:
            return np.zeros(1, dtype=float)

        vec = np.zeros(vocab_size, dtype=float)
        tokens = tokenize(query)
        if not tokens:
            return vec

        for tok in tokens:
            if tok in self.vocab:
                vec[self.vocab[tok]] += 1.0
        vec /= len(tokens)
        vec *= self.idf
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm
        return vec

    def retrieve(self, query: str, top_k: int = 3) -> list[dict]:
        """Return top_k chunks ranked by cosine similarity."""
        if not self.chunks:
            return []

        q_vec = self._vectorize_query(query)
        scores = self.matrix @ q_vec
        ranked_indices = np.argsort(scores)[::-1][:top_k]

        results = []
        for idx in ranked_indices:
            chunk = self.chunks[int(idx)]
            results.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "source_name": chunk.source_name,
                    "score": round(float(scores[int(idx)]), 4),
                    "text": chunk.text,
                }
            )
        return results

    def get_chunk_map(self) -> dict[str, dict]:
        """Return all chunks keyed by chunk_id for citation verification."""
        return {
            c.chunk_id: {
                "chunk_id": c.chunk_id,
                "source_name": c.source_name,
                "text": c.text,
            }
            for c in self.chunks
        }


def compute_grounding_overlap(statement: str, chunk_texts: Iterable[str]) -> float:
    """Measure lexical support ratio (0.0 - 1.0) of a statement against chunks."""
    stmt_tokens = set(tokenize(statement))
    if not stmt_tokens:
        return 0.0
    combined_tokens: set[str] = set()
    for text in chunk_texts:
        combined_tokens.update(tokenize(text))
    if not combined_tokens:
        return 0.0
    overlap = stmt_tokens.intersection(combined_tokens)
    return round(len(overlap) / len(stmt_tokens), 4)
