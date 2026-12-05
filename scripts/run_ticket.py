import argparse
import json

from helpmate.service import run_ticket


def main():

    parser = argparse.ArgumentParser(
        description="Run HelpMate Stage 1 + Stage 2 pipeline"
    )

    parser.add_argument(
        "--ticket-id",
        type=str,
        required=True,
        help="Ticket ID to investigate"
    )

    args = parser.parse_args()

    # This invokes the complete Stage 1 + Stage 2 workflow.
    result = run_ticket(args.ticket_id)

    print("\n" + "=" * 80)
    print("HELP MATE - COMPLETE AGENTIC INVESTIGATION")
    print("=" * 80)

    print(json.dumps(
        result,
        indent=2,
        ensure_ascii=False,
        default=str
    ))


if __name__ == "__main__":
    main()
