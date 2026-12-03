import argparse
import json

from helpmate.service import run_ticket


def main():

    parser = argparse.ArgumentParser(
        description="Run HelpMate using LangGraph"
    )

    parser.add_argument(
        "--ticket-id",
        required=True,
    )

    args = parser.parse_args()

    result = run_ticket(
        tid=args.ticket_id
    )

    print("\n" + "=" * 80)

    print("HELPMATE - LANGGRAPH INVESTIGATION")

    print("=" * 80)

    print(
        json.dumps(
            result,
            indent=2,
            ensure_ascii=False,
            default=str,
        )
    )


if __name__ == "__main__":
    main()