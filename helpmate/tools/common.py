
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class ToolContext:
    """Shared dependencies available to all HelpMate tools."""

    project_root: Path | str = PROJECT_ROOT
    _retriever: Any = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self.project_root = Path(self.project_root).resolve()

    @property
    def data_dir(self) -> Path:
        return self.project_root / "data"

    @property
    def artifacts_dir(self) -> Path:
        return self.project_root / "artifacts"

    @property
    def actions_file(self) -> Path:
        return self.artifacts_dir / "tool_actions.jsonl"

    def read_csv(self, filename: str) -> pd.DataFrame:
        path = self.data_dir / filename

        if not path.exists():
            return pd.DataFrame()

        return pd.read_csv(path, dtype=str).fillna("")

    def get_retriever(self):
        """Return one shared Retriever instance for this tool context."""

        if self._retriever is None:
            from helpmate.retrieval import Retriever

            self._retriever = Retriever(
                data_dir=self.data_dir,
                chroma_path=self.artifacts_dir / "chroma"
            )

        return self._retriever

    def log_action(self, action: dict[str, Any]) -> dict[str, Any]:
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)

        event = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            **action
        }

        with self.actions_file.open("a", encoding="utf-8") as file:
            file.write(
                json.dumps(event, ensure_ascii=False, default=str) + "\n"
            )

        return event


def normalize_text(value: Any) -> str:
    if value is None:
        return ""

    return str(value).lower().strip()


def tokenize(value: Any) -> set[str]:
    text = normalize_text(value)

    return {
        token
        for token in re.findall(r"[a-z0-9]+", text)
        if len(token) > 1
    }


def lexical_score(query: str, document: str) -> float:
    query_tokens = tokenize(query)
    document_tokens = tokenize(document)

    if not query_tokens or not document_tokens:
        return 0.0

    return (
        len(query_tokens.intersection(document_tokens))
        / len(query_tokens)
    )


def to_json(data: Any) -> str:
    return json.dumps(
        data,
        indent=2,
        ensure_ascii=False,
        default=str
    )



# from __future__ import annotations

# import json
# import re
# from dataclasses import dataclass, field
# from datetime import datetime, timezone
# from pathlib import Path
# from typing import Any

# import pandas as pd


# PROJECT_ROOT = Path(__file__).resolve().parents[2]


# @dataclass
# class ToolContext:
#     """Shared dependencies available to all HelpMate tools."""

#     project_root: Path = PROJECT_ROOT
#     _retriever: Any = field(default=None, init=False, repr=False)

#     @property
#     def data_dir(self) -> Path:
#         return self.project_root / "data"

#     @property
#     def artifacts_dir(self) -> Path:
#         return self.project_root / "artifacts"

#     @property
#     def actions_file(self) -> Path:
#         return self.artifacts_dir / "tool_actions.jsonl"

#     def read_csv(self, filename: str) -> pd.DataFrame:
#         path = self.data_dir / filename

#         if not path.exists():
#             return pd.DataFrame()

#         return pd.read_csv(path, dtype=str).fillna("")

#     def get_retriever(self):
#         """Return one shared Retriever instance for this tool context."""

#         if self._retriever is None:
#             from helpmate.retrieval import Retriever

#             self._retriever = Retriever(
#                 data_dir=self.data_dir,
#                 chroma_path=self.artifacts_dir / "chroma"
#             )

#         return self._retriever

#     def log_action(self, action: dict[str, Any]) -> dict[str, Any]:
#         self.artifacts_dir.mkdir(parents=True, exist_ok=True)

#         event = {
#             "timestamp": datetime.now(timezone.utc).isoformat(),
#             **action
#         }

#         with self.actions_file.open("a", encoding="utf-8") as file:
#             file.write(json.dumps(event, ensure_ascii=False) + "\n")

#         return event


# def normalize_text(value: Any) -> str:
#     if value is None:
#         return ""

#     return str(value).lower().strip()


# def tokenize(value: Any) -> set[str]:
#     text = normalize_text(value)

#     return {
#         token
#         for token in re.findall(r"[a-z0-9]+", text)
#         if len(token) > 1
#     }


# def lexical_score(query: str, document: str) -> float:
#     query_tokens = tokenize(query)
#     document_tokens = tokenize(document)

#     if not query_tokens or not document_tokens:
#         return 0.0

#     return (
#         len(query_tokens.intersection(document_tokens))
#         / len(query_tokens)
#     )


# def to_json(data: Any) -> str:
#     return json.dumps(
#         data,
#         indent=2,
#         ensure_ascii=False,
#         default=str
#     )




# from __future__ import annotations

# import json
# import re
# from dataclasses import dataclass
# from datetime import datetime, timezone
# from pathlib import Path
# from typing import Any

# import pandas as pd


# PROJECT_ROOT = Path(__file__).resolve().parents[2]


# @dataclass
# class ToolContext:
#     """
#     Shared dependencies available to all HelpMate tools.
#     """

#     project_root: Path = PROJECT_ROOT

#     @property
#     def data_dir(self) -> Path:
#         return self.project_root / "data"

#     @property
#     def artifacts_dir(self) -> Path:
#         return self.project_root / "artifacts"

#     @property
#     def actions_file(self) -> Path:
#         return self.artifacts_dir / "tool_actions.jsonl"

#     def read_csv(self, filename: str) -> pd.DataFrame:
#         """
#         Safely read a CSV file from the data directory.
#         """

#         path = self.data_dir / filename

#         if not path.exists():
#             return pd.DataFrame()

#         return pd.read_csv(path, dtype=str).fillna("")

#     def log_action(self, action: dict[str, Any]) -> dict[str, Any]:
#         """
#         Persist mock downstream actions as JSONL audit events.
#         """

#         self.artifacts_dir.mkdir(parents=True, exist_ok=True)

#         event = {
#             "timestamp": datetime.now(timezone.utc).isoformat(),
#             **action
#         }

#         with self.actions_file.open("a", encoding="utf-8") as file:
#             file.write(json.dumps(event, ensure_ascii=False) + "\n")

#         return event


# def normalize_text(value: Any) -> str:
#     if value is None:
#         return ""

#     return str(value).lower().strip()


# def tokenize(value: Any) -> set[str]:
#     """
#     Basic lexical tokenizer for the fallback search implementation.
#     """

#     text = normalize_text(value)

#     return {
#         token
#         for token in re.findall(r"[a-z0-9]+", text)
#         if len(token) > 1
#     }


# def lexical_score(query: str, document: str) -> float:
#     """
#     Calculate a simple token-overlap score.

#     This is a fallback, not a replacement for semantic vector search.
#     """

#     query_tokens = tokenize(query)
#     document_tokens = tokenize(document)

#     if not query_tokens or not document_tokens:
#         return 0.0

#     intersection = query_tokens.intersection(document_tokens)

#     return len(intersection) / len(query_tokens)


# def to_json(data: Any) -> str:
#     return json.dumps(data, indent=2, ensure_ascii=False, default=str)

