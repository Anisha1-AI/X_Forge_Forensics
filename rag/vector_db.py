"""
Vector Database & Document Ingestion for Forensic Knowledge Base.
Provides vector indexing, cosine similarity retrieval, metadata tracking,
and graceful fallback without requiring external heavy services.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from rag.config import KB_DIR, RAG_SIMILARITY_THRESHOLD, RAG_TOP_K


class ForensicVectorDB:
    """
    In-memory vector database for forensic knowledge chunks.
    Preserves document sources, section titles, and forensic categories.
    Uses TF-IDF Cosine Vector Space with sublinear term frequency and n-grams.
    """

    def __init__(self, kb_dir: Path = KB_DIR) -> None:
        self.kb_dir = Path(kb_dir)
        self.chunks: list[dict[str, Any]] = []
        self.vectorizer: TfidfVectorizer | None = None
        self.matrix: Any = None
        self._is_indexed = False
        self.index()

    def index(self) -> int:
        """Parse all markdown files in KB_DIR and build vector representations."""
        self.chunks.clear()
        if not self.kb_dir.exists():
            print(f"[vector_db] Warning: KB directory {self.kb_dir} does not exist.")
            self._is_indexed = False
            return 0

        for md_file in sorted(self.kb_dir.glob("*.md")):
            try:
                text = md_file.read_text(encoding="utf-8")
                doc_title = md_file.stem.replace("_", " ").title()
                # Parse markdown sections separated by ## or #
                sections = re.split(r"\n(?=##?\s+)", text)
                for sec_idx, sec in enumerate(sections, start=1):
                    sec_clean = sec.strip()
                    if not sec_clean:
                        continue
                    lines = sec_clean.splitlines()
                    title_line = lines[0].replace("#", "").strip()
                    content = "\n".join(lines[1:]).strip()
                    if not content:
                        content = title_line

                    # Deterministic document_id
                    raw_id = f"{md_file.name}:{sec_idx}:{title_line}"
                    doc_id = hashlib.sha256(raw_id.encode("utf-8")).hexdigest()[:12]

                    self.chunks.append({
                        "document_id": f"kb_{doc_id}",
                        "source": md_file.name,
                        "title": title_line,
                        "category": doc_title,
                        "section": sec_idx,
                        "content": content,
                        "text_for_index": f"{title_line}. {content}",
                    })
            except Exception as exc:
                print(f"[vector_db] Error reading {md_file}: {exc}")

        if not self.chunks:
            self._is_indexed = False
            return 0

        # Build TF-IDF vector space
        corpus = [c["text_for_index"] for c in self.chunks]
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            stop_words="english",
            max_features=5000,
        )
        self.matrix = self.vectorizer.fit_transform(corpus)
        self._is_indexed = True
        print(f"[vector_db] Successfully indexed {len(self.chunks)} forensic chunks from {self.kb_dir}")
        return len(self.chunks)

    def search(self, query: str, top_k: int = RAG_TOP_K) -> list[dict[str, Any]]:
        """
        Search for most relevant chunks matching query.
        Returns metadata-preserved chunk dictionaries.
        """
        if not self._is_indexed or not self.chunks or self.vectorizer is None or self.matrix is None:
            return []

        clean_query = query.strip()
        if not clean_query:
            return []

        try:
            q_vec = self.vectorizer.transform([clean_query])
            sims = cosine_similarity(q_vec, self.matrix)[0]

            # Rank by cosine similarity
            ranked_indices = np.argsort(sims)[::-1]
            results: list[dict[str, Any]] = []

            for idx in ranked_indices[:top_k]:
                score = float(sims[idx])
                if score < RAG_SIMILARITY_THRESHOLD:
                    continue
                chunk = self.chunks[idx].copy()
                chunk["score"] = round(score, 4)
                # Remove internal index string before returning
                chunk.pop("text_for_index", None)
                results.append(chunk)

            return results
        except Exception as exc:
            print(f"[vector_db] Search error: {exc}")
            return []
