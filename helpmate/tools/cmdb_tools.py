
import json

from langchain_core.tools import StructuredTool

from helpmate.tools.common import ToolContext, normalize_text, to_json


def create_cmdb_tools(ctx: ToolContext) -> list[StructuredTool]:

    def get_asset_details(
        affected_system: str
    ) -> str:
        """
        Retrieve asset and application information.
        """

        if not affected_system.strip():
            return to_json({
                "error": "affected_system is required"
            })

        cmdb_file = ctx.data_dir / "cmdb_assets.json"

        if not cmdb_file.exists():
            return to_json({
                "found": False,
                "data_source": "mock_cmdb",
                "message": (
                    "CMDB data file not available. "
                    "No verified asset information can be provided."
                )
            })

        try:
            with cmdb_file.open("r", encoding="utf-8") as file:
                assets = json.load(file)

        except Exception as exc:
            return to_json({
                "error": f"Unable to read CMDB: {exc}"
            })

        matched = []

        for asset in assets:

            searchable = [
                asset.get("asset_id", ""),
                asset.get("asset_name", ""),
                asset.get("asset_type", "")
            ]

            if any(
                normalize_text(affected_system)
                == normalize_text(value)
                for value in searchable
            ):
                matched.append(asset)

        return to_json({
            "found": bool(matched),
            "affected_system": affected_system,
            "data_source": "mock_cmdb",
            "assets": matched
        })

    return [
        StructuredTool.from_function(
            func=get_asset_details,
            name="get_asset_details",
            description=(
                "Look up an application or IT asset in the CMDB. "
                "Use this when the ticket concerns an application, "
                "infrastructure component, or business-critical system."
            )
        )
    ]
