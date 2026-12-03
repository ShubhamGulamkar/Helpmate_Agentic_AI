# import sys,json
# from helpmate.service import run_ticket
# if __name__=="__main__":print(json.dumps(run_ticket(sys.argv[1]),indent=2,default=str))


# import argparse
# import json

# from helpmate.agents import HelpMateCoordinator


# def main():

#     parser = argparse.ArgumentParser(
#         description="Run HelpMate Stage 1 dynamic coordinator"
#     )

#     parser.add_argument(
#         "--ticket-id",
#         type=str,
#         default=None,
#         help="Ticket ID to investigate"
#     )

#     parser.add_argument(
#         "--description",
#         type=str,
#         default=None,
#         help="Problem description to investigate"
#     )

#     args = parser.parse_args()

#     coordinator = HelpMateCoordinator()

#     result = coordinator.run(
#         ticket_id=args.ticket_id,
#         problem_description=args.description
#     )

#     print("\n" + "=" * 70)
#     print("HELP MATE INVESTIGATION RESULT")
#     print("=" * 70)

#     print(json.dumps(
#         result,
#         indent=2,
#         ensure_ascii=False,
#         default=str
#     ))


# if __name__ == "__main__":
#     main()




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
