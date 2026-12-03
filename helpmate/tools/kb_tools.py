
from langchain_core.tools import StructuredTool

from helpmate.tools.common import ToolContext, to_json


def create_kb_tools(ctx: ToolContext) -> list[StructuredTool]:

    def search_knowledge_base(
        query: str,
        top_k: int = 5
    ) -> str:
        """
        Search internal troubleshooting articles using hybrid retrieval.
        Only sufficiently relevant documents are returned.
        """

        if not query or not query.strip():
            return to_json({
                "relevant": False,
                "error": "Search query cannot be empty",
                "results": []
            })

        top_k = max(1, min(int(top_k), 10))

        try:
            retriever = ctx.get_retriever()

            search_result = retriever.search(
                query=query,
                kind="kb",
                k=top_k
            )

        except Exception as exc:
            return to_json({
                "relevant": False,
                "error": f"Knowledge retrieval failed: {exc}",
                "results": []
            })

        if not search_result.get("relevant", False):
            return to_json({
                "relevant": False,
                "query": query,
                "result_count": 0,
                "results": [],
                "message": (
                    "No sufficiently relevant knowledge-base "
                    "article was found. Do not infer a fix "
                    "from unrelated articles."
                ),
                "search_method": search_result.get(
                    "search_method",
                    "none"
                ),
                "thresholds": search_result.get("thresholds", {})
            })

        results = []

        for item in search_result.get("results", []):

            results.append({
                "source_id": item["source_id"],
                "source_type": "knowledge_base",
                "file_name": item["file_name"],
                "chunk_id": item["id"],
                "chunk_index": item["chunk_index"],
                "rank_score": item["rank_score"],
                "semantic_similarity": item["semantic_similarity"],
                "semantic_distance": item["semantic_distance"],
                "lexical_overlap": item["lexical_overlap"],
                "content": item["snippet"]
            })

        return to_json({
            "relevant": bool(results),
            "query": query,
            "result_count": len(results),
            "results": results,
            "search_method": search_result["search_method"],
            "thresholds": search_result.get("thresholds", {})
        })

    return [
        StructuredTool.from_function(
            func=search_knowledge_base,
            name="search_knowledge_base",
            description=(
                "Search internal IT troubleshooting knowledge-base "
                "articles using hybrid semantic and lexical retrieval. "
                "Returns only documents meeting the configured relevance "
                "thresholds. Use this to find documented troubleshooting "
                "steps, known issues, configuration guidance and "
                "recommended resolutions. Treat results as evidence "
                "only when relevant is true."
            )
        )
    ]




# from langchain_core.tools import StructuredTool

# from helpmate.tools.common import (
#     ToolContext,
#     to_json
# )


# def create_kb_tools(ctx: ToolContext) -> list[StructuredTool]:

#     def search_knowledge_base(
#         query: str,
#         top_k: int = 5
#     ) -> str:
#         """Search internal troubleshooting articles using hybrid retrieval."""

#         if not query or not query.strip():
#             return to_json({
#                 "relevant": False,
#                 "error": "Search query cannot be empty",
#                 "results": []
#             })

#         top_k = max(1, min(int(top_k), 10))

#         try:
#             retriever = ctx.get_retriever()

#             search_result = retriever.search(
#                 query=query,
#                 kind="kb",
#                 k=top_k
#             )

#         except Exception as exc:
#             return to_json({
#                 "relevant": False,
#                 "error": f"Knowledge retrieval failed: {exc}",
#                 "results": []
#             })

#         if not search_result["relevant"]:
#             return to_json({
#                 "relevant": False,
#                 "query": query,
#                 "result_count": 0,
#                 "results": [],
#                 "message": (
#                     "No sufficiently relevant knowledge-base "
#                     "article was found. Do not infer a fix "
#                     "from unrelated articles."
#                 ),
#                 "search_method": search_result["search_method"]
#             })

#         results = []

#         for item in search_result["results"]:
#             results.append({
#                 "source_id": item["source_id"],
#                 "source_type": "knowledge_base",
#                 "score": item["score"],
#                 "semantic_distance": item["semantic_distance"],
#                 "lexical_overlap": item["lexical_overlap"],
#                 "file_name": f"{item['source_id']}.md",
#                 "content": item["snippet"]
#             })

#         return to_json({
#             "relevant": True,
#             "query": query,
#             "result_count": len(results),
#             "results": results,
#             "search_method": search_result["search_method"]
#         })

#     return [
#         StructuredTool.from_function(
#             func=search_knowledge_base,
#             name="search_knowledge_base",
#             description=(
#                 "Search internal IT troubleshooting knowledge-base "
#                 "articles using hybrid semantic and lexical retrieval. "
#                 "Use this to find documented troubleshooting steps, "
#                 "known issues, configuration guidance and recommended "
#                 "resolutions. Treat results as evidence only when "
#                 "the relevance indicator is true."
#             )
#         )
#     ]




# from langchain_core.tools import StructuredTool

# from helpmate.tools.common import (
#     ToolContext,
#     lexical_score,
#     to_json
# )


# def create_kb_tools(ctx: ToolContext) -> list[StructuredTool]:

#     def search_knowledge_base(
#         query: str,
#         top_k: int = 5
#     ) -> str:
#         """
#         Search internal troubleshooting articles.
#         """

#         if not query.strip():
#             return to_json({
#                 "error": "Search query cannot be empty",
#                 "results": []
#             })

#         top_k = max(1, min(top_k, 10))

#         kb_dir = ctx.data_dir / "kb"

#         if not kb_dir.exists():
#             return to_json({
#                 "error": "Knowledge base directory not found",
#                 "results": []
#             })

#         results = []

#         for path in kb_dir.rglob("*"):

#             if not path.is_file():
#                 continue

#             if path.suffix.lower() not in {
#                 ".md", ".txt"
#             }:
#                 continue

#             try:
#                 content = path.read_text(encoding="utf-8")
#             except Exception:
#                 continue

#             score = lexical_score(query, content)

#             if score <= 0:
#                 continue

#             results.append({
#                 "source_id": path.stem,
#                 "source_type": "knowledge_base",
#                 "file_name": path.name,
#                 "score": round(score, 4),
#                 "content": content[:4000]
#             })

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
#             func=search_knowledge_base,
#             name="search_knowledge_base",
#             description=(
#                 "Search internal IT troubleshooting knowledge-base "
#                 "articles. Use this to find documented troubleshooting "
#                 "steps, known issues, configuration guidance, and "
#                 "recommended resolutions."
#             )
#         )
#     ]
