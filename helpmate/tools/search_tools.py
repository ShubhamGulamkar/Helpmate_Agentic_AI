
from langchain_core.tools import StructuredTool

from helpmate.tools.common import (
    ToolContext,
    lexical_score,
    normalize_text,
    to_json
)


def create_search_tools(ctx: ToolContext) -> list[StructuredTool]:

    def search_similar_tickets(
        query: str,
        affected_system: str = "",
        current_ticket_id: str = "",
        top_k: int = 5
    ) -> str:
        """
        Search resolved historical tickets and linked resolution notes.

        Escalated tickets are returned separately and are never
        represented as successfully resolved incidents.
        """

        if not query or not query.strip():
            return to_json({
                "relevant": False,
                "error": "Search query cannot be empty",
                "results": [],
                "resolution_notes": [],
                "related_escalations": []
            })

        top_k = max(1, min(int(top_k), 10))

        tickets = ctx.read_csv("tickets.csv")

        resolved_results = []
        escalation_results = []

        # --------------------------------------------------
        # 1. Search historical tickets
        # --------------------------------------------------

        if (
            not tickets.empty
            and "status" in tickets.columns
            and "ticket_id" in tickets.columns
        ):

            for _, row in tickets.iterrows():

                record = row.to_dict()

                ticket_id = str(
                    record.get("ticket_id", "")
                ).strip()

                if not ticket_id:
                    continue

                # Exclude the ticket currently being investigated.
                if (
                    current_ticket_id
                    and ticket_id.upper()
                    == current_ticket_id.strip().upper()
                ):
                    continue

                status = normalize_text(
                    record.get("status", "")
                )

                resolution = str(
                    record.get("resolution", "")
                ).strip()

                resolution_code = normalize_text(
                    record.get("resolution_code", "")
                )

                searchable_text = " ".join([
                    str(record.get("subject", "")),
                    str(record.get("description", "")),
                    str(record.get("affected_system", "")),
                    str(record.get("category", ""))
                ])

                score = lexical_score(
                    query,
                    searchable_text
                )

                if affected_system:
                    system = normalize_text(
                        record.get("affected_system", "")
                    )

                    if system == normalize_text(affected_system):
                        score = min(1.0, score + 0.15)

                if score < 0.15:
                    continue

                # Keep escalated tickets separate.
                if (
                    status in {"escalated"}
                    or resolution_code == "escalated"
                ):
                    escalation_results.append({
                        "source_id": ticket_id,
                        "source_type": "escalated_ticket",
                        "score": round(score, 4),
                        "subject": record.get("subject", ""),
                        "description": record.get("description", ""),
                        "affected_system": record.get(
                            "affected_system", ""
                        ),
                        "priority": record.get("priority", ""),
                        "status": record.get("status", ""),
                        "case_id": record.get("case_id", ""),
                        "evidence_note": (
                            "This is an escalation record, not a "
                            "verified successful resolution."
                        )
                    })

                    continue

                # Only resolved/closed tickets with actual resolution
                # details qualify as historical resolution evidence.
                if status not in {"resolved", "closed"}:
                    continue

                if not resolution:
                    continue

                if resolution_code in {"", "escalated"}:
                    continue

                resolved_results.append({
                    "source_id": ticket_id,
                    "source_type": "resolved_ticket",
                    "score": round(score, 4),
                    "subject": record.get("subject", ""),
                    "description": record.get("description", ""),
                    "resolution_code": record.get(
                        "resolution_code", ""
                    ),
                    "resolution": resolution,
                    "affected_system": record.get(
                        "affected_system", ""
                    ),
                    "category": record.get("category", ""),
                    "case_id": record.get("case_id", "")
                })

        resolved_results.sort(
            key=lambda item: item["score"],
            reverse=True
        )

        escalation_results.sort(
            key=lambda item: item["score"],
            reverse=True
        )

        resolved_results = resolved_results[:top_k]
        escalation_results = escalation_results[:3]

        # --------------------------------------------------
        # 2. Search resolution notes
        # --------------------------------------------------

        resolution_notes = []
        retrieval_warning = None

        try:
            retriever = ctx.get_retriever()

            note_search = retriever.search(
                query=query,
                kind="resolution_note",
                k=top_k,
                exclude_ticket_id=current_ticket_id
            )

            if note_search.get("relevant", False):

                for item in note_search.get("results", []):

                    resolution_notes.append({
                        "source_id": item["source_id"],
                        "source_type": "resolution_note",
                        "ticket_id": item["ticket_id"],
                        "file_name": item["file_name"],
                        "chunk_id": item["id"],
                        "chunk_index": item["chunk_index"],
                        "rank_score": item["rank_score"],
                        "semantic_similarity": item[
                            "semantic_similarity"
                        ],
                        "semantic_distance": item[
                            "semantic_distance"
                        ],
                        "lexical_overlap": item["lexical_overlap"],
                        "content": item["snippet"]
                    })

        except Exception as exc:
            retrieval_warning = (
                f"Resolution-note retrieval failed: {exc}"
            )

        # --------------------------------------------------
        # 3. Build final response
        # --------------------------------------------------

        relevant = bool(
            resolved_results or resolution_notes or escalation_results
        )

        response = {
            "relevant": relevant,
            "query": query,
            "current_ticket_excluded": current_ticket_id,
            "result_count": len(resolved_results),
            "results": resolved_results,
            "resolution_note_count": len(resolution_notes),
            "resolution_notes": resolution_notes,
            "related_escalation_count": len(escalation_results),
            "related_escalations": escalation_results,
            "search_method": (
                "ticket_lexical_plus_hybrid_bm25_chroma"
            ),
            "message": (
                "Resolved tickets and resolution notes are historical "
                "reference evidence. Escalated records are returned "
                "separately. Similar symptoms do not prove an identical "
                "root cause. Synthetic records must not be presented "
                "as independently verified production incidents."
            )
        }

        if retrieval_warning:
            response["warning"] = retrieval_warning

        return to_json(response)

    return [
        StructuredTool.from_function(
            func=search_similar_tickets,
            name="search_similar_tickets",
            description=(
                "Search resolved historical IT tickets and linked "
                "resolution notes. Only tickets with actual resolution "
                "details are returned as resolved evidence. Escalated "
                "records are returned separately. Provide the current "
                "ticket ID so it is excluded from historical results. "
                "A similar symptom does not prove the same root cause."
            )
        )
    ]





# from langchain_core.tools import StructuredTool

# from helpmate.tools.common import (
#     ToolContext,
#     lexical_score,
#     normalize_text,
#     to_json
# )


# def create_search_tools(ctx: ToolContext) -> list[StructuredTool]:

#     def search_similar_tickets(
#         query: str,
#         affected_system: str = "",
#         current_ticket_id: str = "",
#         top_k: int = 5
#     ) -> str:
#         """
#         Search resolved historical tickets and linked resolution notes.
#         """

#         if not query or not query.strip():
#             return to_json({
#                 "relevant": False,
#                 "error": "Search query cannot be empty",
#                 "results": []
#             })

#         top_k = max(1, min(int(top_k), 10))

#         tickets = ctx.read_csv("tickets.csv")

#         results = []

#         # --------------------------------------------------
#         # 1. Search resolved historical tickets
#         # --------------------------------------------------

#         if not tickets.empty and "status" in tickets.columns:

#             resolved = tickets[
#                 tickets["status"].apply(normalize_text).isin(
#                     {"resolved", "closed"}
#                 )
#             ].copy()

#             for _, row in resolved.iterrows():

#                 record = row.to_dict()

#                 ticket_id = str(
#                     record.get("ticket_id", "")
#                 )

#                 # Do not retrieve the ticket currently under
#                 # investigation as historical evidence.
#                 if (
#                     current_ticket_id
#                     and ticket_id == current_ticket_id
#                 ):
#                     continue

#                 searchable_text = " ".join([
#                     str(record.get("subject", "")),
#                     str(record.get("description", "")),
#                     str(record.get("affected_system", "")),
#                     str(record.get("category", "")),
#                     str(record.get("resolution", "")),
#                     str(record.get("resolution_code", ""))
#                 ])

#                 score = lexical_score(
#                     query,
#                     searchable_text
#                 )

#                 if affected_system:
#                     system = normalize_text(
#                         record.get("affected_system", "")
#                     )

#                     if system == normalize_text(affected_system):
#                         score = min(1.0, score + 0.15)

#                 if score < 0.15:
#                     continue

#                 results.append({
#                     "source_id": ticket_id,
#                     "source_type": "resolved_ticket",
#                     "score": round(score, 4),
#                     "subject": record.get("subject", ""),
#                     "description": record.get("description", ""),
#                     "resolution_code": record.get("resolution_code", ""),
#                     "resolution": record.get("resolution", ""),
#                     "affected_system": record.get("affected_system", ""),
#                     "category": record.get("category", ""),
#                     "case_id": record.get("case_id", "")
#                 })

#         # --------------------------------------------------
#         # 2. Search resolution notes using hybrid retrieval
#         # --------------------------------------------------

#         try:
#             retriever = ctx.get_retriever()

#             note_search = retriever.search(
#                 query=query,
#                 kind="resolution_note",
#                 k=top_k
#             )

#             if note_search["relevant"]:
#                 for item in note_search["results"]:
#                     results.append({
#                         "source_id": item["source_id"],
#                         "source_type": "resolution_note",
#                         "score": item["score"],
#                         "semantic_distance": item["semantic_distance"],
#                         "lexical_overlap": item["lexical_overlap"],
#                         "content": item["snippet"]
#                     })

#         except Exception as exc:
#             return to_json({
#                 "relevant": bool(results),
#                 "query": query,
#                 "results": results[:top_k],
#                 "warning": f"Resolution-note retrieval failed: {exc}"
#             })

#         # --------------------------------------------------
#         # 3. Rank and return results
#         # --------------------------------------------------

#         results.sort(
#             key=lambda item: item["score"],
#             reverse=True
#         )

#         selected = results[:top_k]

#         return to_json({
#             "relevant": bool(selected),
#             "query": query,
#             "result_count": len(selected),
#             "results": selected,
#             "search_method": (
#                 "hybrid_bm25_chroma_plus_ticket_lexical"
#             ),
#             "message": (
#                 "Historical matches are reference evidence only. "
#                 "A similar symptom does not prove an identical "
#                 "root cause."
#             )
#         })

#     return [
#         StructuredTool.from_function(
#             func=search_similar_tickets,
#             name="search_similar_tickets",
#             description=(
#                 "Search resolved historical IT tickets and resolution "
#                 "notes. Use this when prior incidents may help diagnose "
#                 "the current issue. Provide the current ticket ID when "
#                 "available so it is excluded from historical results. "
#                 "A similar symptom does not prove the same root cause."
#             )
#         )
#     ]



# from pathlib import Path

# from langchain_core.tools import StructuredTool

# from helpmate.tools.common import (
#     ToolContext,
#     lexical_score,
#     normalize_text,
#     to_json
# )


# def create_search_tools(ctx: ToolContext) -> list[StructuredTool]:

#     def search_similar_tickets(
#         query: str,
#         affected_system: str = "",
#         top_k: int = 5
#     ) -> str:
#         """
#         Search historical resolved tickets and resolution notes.
#         """

#         if not query.strip():
#             return to_json({
#                 "error": "Search query cannot be empty",
#                 "results": []
#             })

#         top_k = max(1, min(top_k, 10))

#         tickets = ctx.read_csv("tickets.csv")

#         if tickets.empty:
#             return to_json({
#                 "error": "Historical ticket dataset unavailable",
#                 "results": []
#             })

#         # Never retrieve held-out tickets as historical evidence.
#         if "status" in tickets.columns:
#             resolved = tickets[
#                 tickets["status"].apply(normalize_text).isin(
#                     {"resolved", "closed"}
#                 )
#             ].copy()
#         else:
#             resolved = tickets.copy()

#         results = []

#         for _, row in resolved.iterrows():

#             record = row.to_dict()

#             searchable_text = " ".join(
#                 str(value) for value in record.values()
#             )

#             score = lexical_score(query, searchable_text)

#             if affected_system:
#                 system = normalize_text(
#                     record.get("affected_system", "")
#                 )

#                 if system == normalize_text(affected_system):
#                     score += 0.25

#             if score <= 0:
#                 continue

#             results.append({
#                 "source_id": record.get("ticket_id", "unknown"),
#                 "source_type": "resolved_ticket",
#                 "score": round(min(score, 1.0), 4),
#                 "subject": record.get("subject", ""),
#                 "description": record.get("description", ""),
#                 "resolution_code": record.get("resolution_code", ""),
#                 "resolution": record.get("resolution", ""),
#                 "affected_system": record.get("affected_system", ""),
#                 "category": record.get("category", "")
#             })

#         # Search additional resolution notes.
#         notes_dir = ctx.data_dir / "resolved_notes"

#         if notes_dir.exists():

#             for path in notes_dir.rglob("*"):

#                 if not path.is_file():
#                     continue

#                 if path.suffix.lower() not in {
#                     ".md", ".txt", ".json", ".csv"
#                 }:
#                     continue

#                 try:
#                     content = path.read_text(encoding="utf-8")
#                 except UnicodeDecodeError:
#                     content = path.read_text(
#                         encoding="utf-8",
#                         errors="ignore"
#                     )
#                 except Exception:
#                     continue

#                 score = lexical_score(query, content)

#                 if score > 0:
#                     results.append({
#                         "source_id": path.stem,
#                         "source_type": "resolution_note",
#                         "score": round(score, 4),
#                         "content": content[:2500]
#                     })

#         results.sort(
#             key=lambda item: item["score"],
#             reverse=True
#         )

#         return to_json({
#             "query": query,
#             "result_count": min(len(results), top_k),
#             "results": results[:top_k],
#             "search_method": "lexical_fallback"
#         })

#     return [
#         StructuredTool.from_function(
#             func=search_similar_tickets,
#             name="search_similar_tickets",
#             description=(
#                 "Search previously resolved historical IT tickets and "
#                 "resolution notes. Use this when investigating an issue "
#                 "and historical resolutions may provide useful evidence. "
#                 "Do not treat a low-scoring match as proof that two incidents "
#                 "have the same root cause."
#             )
#         )
#     ]
