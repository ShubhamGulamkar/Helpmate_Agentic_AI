import argparse
import json

from helpmate.service import resume_ticket


def main():

    parser = argparse.ArgumentParser(
        description="Resume HelpMate human approval"
    )

    parser.add_argument(
        "--thread-id",
        required=True,
    )

    parser.add_argument(
        "--decision",
        choices=["approve", "reject"],
        required=True,
    )

    parser.add_argument(
        "--comment",
        default="",
    )

    args = parser.parse_args()

    result = resume_ticket(
        thread_id=args.thread_id,
        approved=args.decision == "approve",
        comment=args.comment,
    )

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