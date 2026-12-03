
from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Any
import csv

from rank_bm25 import BM25Okapi


log = logging.getLogger(__name__)


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", str(text).lower())


class Retriever:
    """
    Hybrid document retriever.

    Retrieval pipeline:
        1. Load source documents.
        2. Split documents into chunks.
        3. Index chunks using ChromaDB embeddings.
        4. Retrieve using BM25 and dense search.
        5. Fuse rankings using RRF.
        6. Apply relevance thresholds.
    """

    def __init__(
        self,
        data_dir: Path | None = None,
        chroma_path: Path | None = None,
        chunk_size: int = 1000,
        chunk_overlap: int = 150,
        semantic_similarity_threshold: float | None = None,
        lexical_overlap_threshold: float | None = None
    ):
        self.data_dir = (
            Path(data_dir)
            if data_dir
            else Path(__file__).resolve().parents[1] / "data"
        )

        self.chroma_path = (
            Path(chroma_path)
            if chroma_path
            else self.data_dir.parent / "artifacts" / "chroma"
        )

        self.chunk_size = max(300, int(chunk_size))
        self.chunk_overlap = max(
            0,
            min(int(chunk_overlap), self.chunk_size // 2)
        )

        self.semantic_threshold = (
            semantic_similarity_threshold
            if semantic_similarity_threshold is not None
            else float(os.getenv(
                "HELP_MATE_SEMANTIC_THRESHOLD",
                "0.70"
            ))
        )

        self.lexical_threshold = (
            lexical_overlap_threshold
            if lexical_overlap_threshold is not None
            else float(os.getenv(
                "HELP_MATE_LEXICAL_THRESHOLD",
                "0.35"
            ))
        )

        self.docs: list[dict[str, Any]] = []
        self.collection = None
        self.model = None
        self.client = None

        self._load_documents()
        self._initialize_vector_store()

    # ---------------------------------------------------------
    # 1. Document loading and chunking
    # ---------------------------------------------------------

    def _split_text(self, text: str) -> list[str]:
        """
        Split a document into overlapping chunks.

        Paragraph boundaries are preferred. Very long paragraphs
        are split into smaller overlapping sections.
        """

        text = text.strip()

        if not text:
            return []

        paragraphs = [
            paragraph.strip()
            for paragraph in re.split(r"\n\s*\n", text)
            if paragraph.strip()
        ]

        chunks: list[str] = []
        current = ""

        def add_long_paragraph(paragraph: str) -> None:
            start = 0

            while start < len(paragraph):
                end = start + self.chunk_size
                piece = paragraph[start:end].strip()

                if piece:
                    chunks.append(piece)

                if end >= len(paragraph):
                    break

                start = end - self.chunk_overlap

        for paragraph in paragraphs:

            if len(paragraph) > self.chunk_size:

                if current:
                    chunks.append(current)
                    current = ""

                add_long_paragraph(paragraph)
                continue

            candidate = (
                f"{current}\n\n{paragraph}"
                if current
                else paragraph
            )

            if len(candidate) <= self.chunk_size:
                current = candidate
            else:
                if current:
                    chunks.append(current)

                # Carry a small overlap from the previous chunk.
                overlap_text = current[-self.chunk_overlap:] if (
                    current and self.chunk_overlap
                ) else ""

                current = (
                    f"{overlap_text}\n\n{paragraph}"
                    if overlap_text
                    else paragraph
                )

        if current.strip():
            chunks.append(current.strip())

        return chunks

    def _load_documents(self) -> None:
        """Load KB articles and historical resolution notes."""

        folders = [
            ("kb", "kb"),
            ("resolved_notes", "resolution_note")
        ]
        heldout_ticket_ids = self._load_heldout_ticket_ids()
        for folder, doc_type in folders:
            directory = self.data_dir / folder

            if not directory.exists():
                continue

            for path in sorted(directory.rglob("*")):

                if not path.is_file():
                    continue

                if path.suffix.lower() not in {".md", ".txt"}:
                    continue

                try:
                    content = path.read_text(encoding="utf-8")
                except Exception:
                    log.exception(
                        "Could not read document: %s",
                        path
                    )
                    continue

                if not content.strip():
                    continue

                # Resolution notes should identify their linked ticket.
                ticket_match = re.search(
                    r"Ticket\s*ID\s*:\s*(TCK-[A-Za-z0-9-]+)",
                    content,
                    flags=re.IGNORECASE
                )

                linked_ticket_id = (
                    ticket_match.group(1).upper()
                    if ticket_match
                    else ""
                )
                # Never index resolution notes belonging to held-out tickets.
                if (
                    doc_type == "resolution_note"
                    and linked_ticket_id in heldout_ticket_ids
                ):
                    log.warning(
                        "Skipping held-out resolution note: %s",
                        path.name
                    )
                    continue

                chunks = self._split_text(content)

                for index, chunk in enumerate(chunks):

                    chunk_id = (
                        f"{doc_type}_{path.stem}_{index:04d}"
                    )

                    self.docs.append({
                        "id": chunk_id,
                        "source_id": path.stem,
                        "type": doc_type,
                        "file_name": path.name,
                        "chunk_index": index,
                        "ticket_id": linked_ticket_id,
                        "text": chunk
                    })

        log.info(
            "Loaded %d searchable chunks from source documents",
            len(self.docs)
        )

    # ---------------------------------------------------------
    # 2. ChromaDB initialization and synchronization
    # ---------------------------------------------------------

    def _initialize_vector_store(self) -> None:
        """Initialize ChromaDB and synchronize current chunks."""

        if not self.docs:
            log.warning("No documents available for indexing.")
            return

        try:
            import chromadb
            from sentence_transformers import SentenceTransformer

            self.chroma_path.mkdir(
                parents=True,
                exist_ok=True
            )

            self.client = chromadb.PersistentClient(
                path=str(self.chroma_path)
            )

            self.collection = self.client.get_or_create_collection(
                name="helpmate_stage12",
                metadata={"hnsw:space": "cosine"}
            )

            self.model = SentenceTransformer(
                "sentence-transformers/all-MiniLM-L6-v2"
            )

            current_ids = {
                doc["id"]
                for doc in self.docs
            }

            # Remove stale records that no longer exist in the
            # current source documents.
            existing = self.collection.get(
                include=["metadatas"]
            )

            existing_ids = set(existing.get("ids", []))
            stale_ids = existing_ids - current_ids

            if stale_ids:
                self.collection.delete(
                    ids=list(stale_ids)
                )

                log.info(
                    "Removed %d stale ChromaDB chunks",
                    len(stale_ids)
                )

            texts = [
                doc["text"]
                for doc in self.docs
            ]

            embeddings = self.model.encode(
                texts,
                normalize_embeddings=True,
                show_progress_bar=False
            ).tolist()

            self.collection.upsert(
                ids=[
                    doc["id"]
                    for doc in self.docs
                ],
                documents=texts,
                embeddings=embeddings,
                metadatas=[
                    {
                        "source_id": doc["source_id"],
                        "doc_type": doc["type"],
                        "file_name": doc["file_name"],
                        "chunk_index": doc["chunk_index"],
                        "ticket_id": doc["ticket_id"]
                    }
                    for doc in self.docs
                ]
            )

            log.info(
                "ChromaDB synchronized %d chunks",
                len(self.docs)
            )

        except Exception as exc:
            self.collection = None
            self.model = None

            log.exception(
                "Dense retrieval unavailable. "
                "Using BM25 fallback: %s",
                exc
            )

    # ---------------------------------------------------------
    # 3. BM25 retrieval
    # ---------------------------------------------------------

    def _lexical_search(
        self,
        docs: list[dict[str, Any]],
        query_tokens: list[str]
    ) -> tuple[dict[str, int], dict[str, float]]:

        tokenized_docs = [
            tokenize(doc["text"])
            for doc in docs
        ]

        lexical_ranks: dict[str, int] = {}
        lexical_overlaps: dict[str, float] = {}

        if not tokenized_docs or not any(tokenized_docs):
            return lexical_ranks, lexical_overlaps

        bm25 = BM25Okapi(tokenized_docs)

        scores = bm25.get_scores(query_tokens)

        ranked_indices = sorted(
            range(len(docs)),
            key=lambda index: scores[index],
            reverse=True
        )

        query_token_set = set(query_tokens)

        for rank, index in enumerate(ranked_indices, start=1):

            if scores[index] <= 0:
                continue

            doc = docs[index]

            document_tokens = set(tokenized_docs[index])

            overlap = (
                len(query_token_set.intersection(document_tokens))
                / len(query_token_set)
            )

            lexical_ranks[doc["id"]] = rank
            lexical_overlaps[doc["id"]] = overlap

        return lexical_ranks, lexical_overlaps

    # ---------------------------------------------------------
    # 4. Dense retrieval
    # ---------------------------------------------------------

    def _dense_search(
        self,
        query: str,
        kind: str | None,
        exclude_ticket_id: str
    ) -> tuple[dict[str, int], dict[str, float]]:

        dense_ranks: dict[str, int] = {}
        dense_distances: dict[str, float] = {}

        if self.collection is None or self.model is None:
            return dense_ranks, dense_distances

        try:
            query_embedding = self.model.encode(
                query,
                normalize_embeddings=True
            ).tolist()

            where = (
                {"doc_type": kind}
                if kind
                else None
            )

            total = self.collection.count()

            if total == 0:
                return dense_ranks, dense_distances

            response = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=total,
                where=where,
                include=["distances", "metadatas"]
            )

            ids = response["ids"][0]
            distances = response["distances"][0]
            metadatas = response["metadatas"][0]

            rank = 0

            for doc_id, distance, metadata in zip(
                ids,
                distances,
                metadatas
            ):

                metadata = metadata or {}

                linked_ticket_id = str(
                    metadata.get("ticket_id", "")
                ).upper()

                if (
                    exclude_ticket_id
                    and linked_ticket_id == exclude_ticket_id.upper()
                ):
                    continue

                rank += 1

                dense_ranks[doc_id] = rank
                dense_distances[doc_id] = float(distance)

        except Exception:
            log.exception("Dense retrieval query failed")

        return dense_ranks, dense_distances

    # ---------------------------------------------------------
    # 5. Hybrid retrieval and relevance filtering
    # ---------------------------------------------------------

    def search(
        self,
        query: str,
        kind: str | None = None,
        k: int = 5,
        exclude_ticket_id: str = ""
    ) -> dict:

        if not query or not query.strip():
            return {
                "relevant": False,
                "query": query,
                "result_count": 0,
                "results": [],
                "search_method": "none"
            }

        k = max(1, min(int(k), 10))

        query_tokens = tokenize(query)

        if not query_tokens:
            return {
                "relevant": False,
                "query": query,
                "result_count": 0,
                "results": [],
                "search_method": "none"
            }

        docs = [
            doc
            for doc in self.docs
            if (
                kind is None
                or doc["type"] == kind
            )
            and not (
                exclude_ticket_id
                and doc["ticket_id"].upper()
                == exclude_ticket_id.upper()
            )
        ]

        if not docs:
            return {
                "relevant": False,
                "query": query,
                "result_count": 0,
                "results": [],
                "search_method": "none"
            }

        # A. BM25 retrieval.
        lexical_ranks, lexical_overlaps = self._lexical_search(
            docs,
            query_tokens
        )

        # B. ChromaDB semantic retrieval.
        dense_ranks, dense_distances = self._dense_search(
            query=query,
            kind=kind,
            exclude_ticket_id=exclude_ticket_id
        )

        # C. Reciprocal Rank Fusion.
        doc_map = {
            doc["id"]: doc
            for doc in docs
        }

        # Ignore any stale Chroma IDs not in the current document map.
        all_ids = (
            set(lexical_ranks) | set(dense_ranks)
        ) & set(doc_map)

        fused_scores: dict[str, float] = {}

        for doc_id in all_ids:

            score = 0.0

            if doc_id in lexical_ranks:
                score += 1.0 / (
                    60 + lexical_ranks[doc_id]
                )

            if doc_id in dense_ranks:
                score += 1.0 / (
                    60 + dense_ranks[doc_id]
                )

            fused_scores[doc_id] = score

        ranked_ids = sorted(
            fused_scores,
            key=fused_scores.get,
            reverse=True
        )

        # D. Apply relevance thresholds BEFORE top-k selection.
        filtered_results = []

        for doc_id in ranked_ids:

            doc = doc_map[doc_id]

            distance = dense_distances.get(doc_id)

            semantic_similarity = (
                max(0.0, 1.0 - distance)
                if distance is not None
                else None
            )

            lexical_overlap = lexical_overlaps.get(
                doc_id,
                0.0
            )

            semantic_match = (
                semantic_similarity is not None
                and semantic_similarity >= self.semantic_threshold
            )

            lexical_match = (
                lexical_overlap >= self.lexical_threshold
            )

            if not (semantic_match or lexical_match):
                continue

            filtered_results.append({
                "id": doc_id,
                "source_id": doc["source_id"],
                "doc_type": doc["type"],
                "file_name": doc["file_name"],
                "ticket_id": doc["ticket_id"],
                "chunk_index": doc["chunk_index"],
                "score": round(fused_scores[doc_id], 6),
                "semantic_distance": (
                    round(distance, 4)
                    if distance is not None
                    else None
                ),
                "semantic_similarity": (
                    round(semantic_similarity, 4)
                    if semantic_similarity is not None
                    else None
                ),
                "lexical_overlap": round(
                    lexical_overlap,
                    4
                ),
                "semantic_match": semantic_match,
                "lexical_match": lexical_match,
                "snippet": doc["text"][:1500]
            })

        # E. Normalize the fused score for display and comparison
        # within this retrieval result set.
        max_score = max(
            (
                item["score"]
                for item in filtered_results
            ),
            default=0.0
        )

        for item in filtered_results:
            item["rank_score"] = round(
                item["score"] / max_score,
                4
            ) if max_score > 0 else 0.0

        results = filtered_results[:k]

        if self.collection is not None and self.model is not None:
            search_method = "hybrid_bm25_chroma"
        else:
            search_method = "bm25_fallback"

        relevant = bool(results)

        log.info(
            "Retrieval query=%s kind=%s relevant=%s sources=%s",
            query,
            kind,
            relevant,
            [item["source_id"] for item in results]
        )

        return {
            "relevant": relevant,
            "query": query,
            "result_count": len(results),
            "search_method": search_method,
            "thresholds": {
                "semantic_similarity": self.semantic_threshold,
                "lexical_overlap": self.lexical_threshold
            },
            "results": results
        }
    def _load_heldout_ticket_ids(self) -> set[str]:
        """
        Load held-out ticket IDs so their resolution notes
        cannot enter the historical retrieval index.
        """

        heldout_file = self.data_dir / "heldout_tickets.csv"

        if not heldout_file.exists():
            return set()

        try:
            with heldout_file.open(
                "r",
                encoding="utf-8-sig",
                newline=""
            ) as file:

                reader = csv.DictReader(file)

                return {
                    str(row.get("ticket_id", "")).strip().upper()
                    for row in reader
                    if row.get("ticket_id")
                }

        except Exception:
            log.exception("Could not load held-out ticket IDs")
            raise   


# import logging
# import re
# from pathlib import Path

# from rank_bm25 import BM25Okapi

# log = logging.getLogger(__name__)


# def tokenize(text: str) -> list[str]:
#     return re.findall(r"[a-z0-9]+", str(text).lower())


# class Retriever:

#     def __init__(
#         self,
#         data_dir: Path | None = None,
#         chroma_path: Path | None = None
#     ):
#         self.data_dir = Path(data_dir) if data_dir else (
#             Path(__file__).resolve().parents[1] / "data"
#         )

#         self.chroma_path = Path(chroma_path) if chroma_path else (
#             self.data_dir.parent / "artifacts" / "chroma"
#         )

#         self.docs = []
#         self.collection = None
#         self.model = None
#         self.client = None

#         self._load_documents()
#         self._initialize_vector_store()

#     def _load_documents(self):
#         """Load KB articles and historical resolution notes."""

#         folders = [
#             ("kb", "kb"),
#             ("resolved_notes", "resolution_note")
#         ]

#         for folder, doc_type in folders:
#             directory = self.data_dir / folder

#             if not directory.exists():
#                 continue

#             for path in directory.rglob("*"):
#                 if not path.is_file():
#                     continue

#                 if path.suffix.lower() not in {".md", ".txt"}:
#                     continue

#                 try:
#                     content = path.read_text(encoding="utf-8")
#                 except Exception:
#                     log.exception("Could not read document: %s", path)
#                     continue

#                 if not content.strip():
#                     continue

#                 self.docs.append({
#                     "id": f"{doc_type}_{path.stem}",
#                     "source_id": path.stem,
#                     "type": doc_type,
#                     "text": content
#                 })

#         log.info("Loaded %d retrieval documents", len(self.docs))

#     def _initialize_vector_store(self):
#         """Initialize ChromaDB and index the loaded documents."""

#         if not self.docs:
#             log.warning("No documents available for indexing.")
#             return

#         try:
#             import chromadb
#             from sentence_transformers import SentenceTransformer

#             self.chroma_path.mkdir(parents=True, exist_ok=True)

#             self.client = chromadb.PersistentClient(
#                 path=str(self.chroma_path)
#             )

#             # A separate collection avoids conflicting with the
#             # earlier Stage 1 collection configuration.
#             self.collection = self.client.get_or_create_collection(
#                 name="helpmate_stage11",
#                 metadata={"hnsw:space": "cosine"}
#             )

#             self.model = SentenceTransformer(
#                 "sentence-transformers/all-MiniLM-L6-v2"
#             )

#             embeddings = self.model.encode(
#                 [doc["text"] for doc in self.docs],
#                 normalize_embeddings=True
#             ).tolist()

#             self.collection.upsert(
#                 ids=[doc["id"] for doc in self.docs],
#                 documents=[doc["text"] for doc in self.docs],
#                 embeddings=embeddings,
#                 metadatas=[
#                     {
#                         "source_id": doc["source_id"],
#                         "doc_type": doc["type"]
#                     }
#                     for doc in self.docs
#                 ]
#             )

#             log.info(
#                 "ChromaDB indexed %d documents",
#                 len(self.docs)
#             )

#         except Exception as exc:
#             self.collection = None
#             self.model = None

#             log.warning(
#                 "Dense retrieval unavailable. "
#                 "Using BM25 fallback: %s",
#                 exc
#             )

#     def search(
#         self,
#         query: str,
#         kind: str | None = None,
#         k: int = 5
#     ) -> dict:

#         if not query or not query.strip():
#             return {
#                 "relevant": False,
#                 "results": [],
#                 "search_method": "none"
#             }

#         k = max(1, min(int(k), 10))

#         docs = [
#             doc for doc in self.docs
#             if kind is None or doc["type"] == kind
#         ]

#         if not docs:
#             return {
#                 "relevant": False,
#                 "results": [],
#                 "search_method": "none"
#             }

#         query_tokens = tokenize(query)

#         if not query_tokens:
#             return {
#                 "relevant": False,
#                 "results": [],
#                 "search_method": "none"
#             }

#         # --------------------------------------------------
#         # 1. BM25 lexical retrieval
#         # --------------------------------------------------

#         lexical_ranks = {}
#         lexical_overlaps = {}

#         tokenized_docs = [
#             tokenize(doc["text"])
#             for doc in docs
#         ]

#         if tokenized_docs and any(tokenized_docs):
#             bm25 = BM25Okapi(tokenized_docs)
#             bm25_scores = bm25.get_scores(query_tokens)

#             lexical_order = sorted(
#                 range(len(docs)),
#                 key=lambda index: bm25_scores[index],
#                 reverse=True
#             )

#             for rank, index in enumerate(lexical_order, start=1):
#                 if bm25_scores[index] <= 0:
#                     continue

#                 doc = docs[index]

#                 lexical_ranks[doc["id"]] = rank

#                 doc_tokens = set(tokenized_docs[index])
#                 overlap = (
#                     len(set(query_tokens).intersection(doc_tokens))
#                     / len(set(query_tokens))
#                 )

#                 lexical_overlaps[doc["id"]] = overlap

#         # --------------------------------------------------
#         # 2. ChromaDB semantic retrieval
#         # --------------------------------------------------

#         dense_ranks = {}
#         dense_distances = {}

#         if self.collection is not None and self.model is not None:
#             try:
#                 query_embedding = self.model.encode(
#                     query,
#                     normalize_embeddings=True
#                 ).tolist()

#                 total_docs = self.collection.count()

#                 if total_docs > 0:
#                     dense_result = self.collection.query(
#                         query_embeddings=[query_embedding],
#                         n_results=total_docs,
#                         include=["distances", "metadatas"]
#                     )

#                     ids = dense_result["ids"][0]
#                     distances = dense_result["distances"][0]

#                     for rank, (doc_id, distance) in enumerate(
#                         zip(ids, distances),
#                         start=1
#                     ):
#                         metadata = (
#                             dense_result["metadatas"][0][rank - 1]
#                         )

#                         if kind and metadata.get("doc_type") != kind:
#                             continue

#                         dense_ranks[doc_id] = rank
#                         dense_distances[doc_id] = float(distance)

#             except Exception:
#                 log.exception("ChromaDB query failed")

#         # --------------------------------------------------
#         # 3. Reciprocal Rank Fusion
#         # --------------------------------------------------

#         all_ids = set(lexical_ranks) | set(dense_ranks)

#         fused_scores = {}

#         for doc_id in all_ids:
#             score = 0.0

#             if doc_id in lexical_ranks:
#                 score += 1.0 / (
#                     60 + lexical_ranks[doc_id]
#                 )

#             if doc_id in dense_ranks:
#                 score += 1.0 / (
#                     60 + dense_ranks[doc_id]
#                 )

#             fused_scores[doc_id] = score

#         doc_map = {
#             doc["id"]: doc
#             for doc in docs
#         }

#         ranked_ids = sorted(
#             fused_scores,
#             key=fused_scores.get,
#             reverse=True
#         )[:k]

#         results = []

#         for doc_id in ranked_ids:
#             doc = doc_map[doc_id]

#             distance = dense_distances.get(doc_id)

#             semantic_similarity = (
#                 max(0.0, 1.0 - distance)
#                 if distance is not None
#                 else None
#             )

#             lexical_overlap = lexical_overlaps.get(
#                 doc_id,
#                 0.0
#             )

#             results.append({
#                 "id": doc_id,
#                 "source_id": doc["source_id"],
#                 "doc_type": doc["type"],
#                 "score": round(fused_scores[doc_id], 5),
#                 "lexical_overlap": round(lexical_overlap, 4),
#                 "semantic_distance": (
#                     round(distance, 4)
#                     if distance is not None
#                     else None
#                 ),
#                 "semantic_similarity": (
#                     round(semantic_similarity, 4)
#                     if semantic_similarity is not None
#                     else None
#                 ),
#                 "snippet": doc["text"][:1000]
#             })

#         # A low cosine distance indicates a close semantic match.
#         # Lexical overlap is also allowed to establish relevance.
#         relevant = any(
#             (
#                 result["semantic_distance"] is not None
#                 and result["semantic_distance"] <= 0.75
#             )
#             or result["lexical_overlap"] >= 0.25
#             for result in results
#         )

#         if self.collection is not None and self.model is not None:
#             search_method = "hybrid_bm25_chroma"
#         else:
#             search_method = "bm25_fallback"

#         log.info(
#             "Retrieval query=%s kind=%s relevant=%s results=%s",
#             query,
#             kind,
#             relevant,
#             [result["source_id"] for result in results]
#         )

#         return {
#             "relevant": relevant,
#             "query": query,
#             "search_method": search_method,
#             "result_count": len(results),
#             "results": results
#         }


# import re,logging
# from pathlib import Path
# from rank_bm25 import BM25Okapi
# log=logging.getLogger(__name__)
# def tok(s):return re.findall(r"[a-z0-9]+",s.lower())
# class Retriever:
#  def __init__(self):
#   from .config import DATA,CHROMA
#   self.docs=[]
#   for folder,kind in [("kb","kb"),("resolved_notes","resolution_note")]:
#    for p in (DATA/folder).glob("*.md"):
#     self.docs.append({"id":p.stem,"source_id":p.stem,"type":kind,"text":p.read_text(encoding="utf8")})
#   self.bm=BM25Okapi([tok(x["text"]) for x in self.docs]) if self.docs else None
#   self.collection=None;self.model=None
#   try:
#    import chromadb
#    from sentence_transformers import SentenceTransformer
#    self.client=chromadb.PersistentClient(path=str(CHROMA))
#    self.collection=self.client.get_or_create_collection("helpmate")
#    self.model=SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
#    old=self.collection.get()
#    if old["ids"]:self.collection.delete(ids=old["ids"])
#    vec=self.model.encode([d["text"] for d in self.docs],normalize_embeddings=True).tolist()
#    if self.docs:self.collection.add(ids=[d["id"] for d in self.docs],documents=[d["text"] for d in self.docs],embeddings=vec)
#    log.info("Chroma indexed %d docs",len(self.docs))
#   except Exception as e:log.warning("Dense retrieval unavailable, BM25 fallback: %s",e)
#  def search(self,q,kind=None,k=5):
#   docs=[d for d in self.docs if not kind or d["type"]==kind]
#   if not docs:return {"relevant":False,"results":[]}
#   scores=BM25Okapi([tok(d["text"]) for d in docs]).get_scores(tok(q))
#   order=sorted(range(len(docs)),key=lambda i:scores[i],reverse=True)[:k]
#   ranks={docs[i]["id"]:1/(60+r) for r,i in enumerate(order,1)}
#   if self.collection and self.model:
#    try:
#     ids=self.collection.query(query_embeddings=[self.model.encode(q,normalize_embeddings=True).tolist()],n_results=min(k,self.collection.count()))["ids"][0]
#     allowed={d["id"] for d in docs}
#     for r,i in enumerate(ids,1):
#      if i in allowed:ranks[i]=ranks.get(i,0)+1/(60+r)
#    except Exception:log.exception("Dense query failed")
#   by={d["id"]:d for d in docs}
#   ranked=sorted(ranks,key=ranks.get,reverse=True)[:k]
#   out=[{"id":i,"source_id":i,"doc_type":by[i]["type"],"score":round(ranks[i],5),"snippet":by[i]["text"][:650]} for i in ranked]
#   relevant=bool(out) and max(scores,default=0)>0
#   log.debug("query=%s relevant=%s ids=%s",q,relevant,ranked)
#   return {"relevant":relevant,"results":out}
