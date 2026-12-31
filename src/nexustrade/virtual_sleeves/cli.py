"""Safe CLI helper for inspecting and managing the isolated V2.3 virtual sleeve ledger.

Never starts trading automatically. All actions are strictly paper-only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from nexustrade.virtual_sleeves.engine import VirtualSevenSleeveEngine
from nexustrade.virtual_sleeves.models import DEFAULT_DB_PATH, VirtualSleeveConfig
from nexustrade.virtual_sleeves.poller import ControlledSignalPoller


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="nexustrade-virtual-sleeves",
        description="Manage the isolated NexusTrade V2.3 virtual seven-sleeve paper ledger.",
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=DEFAULT_DB_PATH,
        help="Path to the isolated SQLite ledger file.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("init", help="Initialize a fresh paused isolated ledger (paper-only).")
    sub.add_parser("status", help="Print portfolio and seven-sleeve summary JSON.")
    sub.add_parser("reconcile", help="Run reconciliation and risk invariant checks.")
    p_poll = sub.add_parser(
        "poll-once",
        help="Run ONE controlled closed-candle signal scan (dry-run by default).",
    )
    p_poll.add_argument(
        "--submit-proposals",
        action="store_true",
        help="Submit signals as PENDING_APPROVAL orders (never auto-approves or fills).",
    )
    p_poll.add_argument(
        "--skip-mtm",
        action="store_true",
        help="Skip daily mark-to-market update during this dry-run scan.",
    )
    p_pause = sub.add_parser("pause", help="Engage portfolio emergency pause.")
    p_pause.add_argument("--reason", default="Manual CLI emergency pause")
    p_pause.add_argument("--actor", default="cli_operator")
    p_resume = sub.add_parser("resume", help="Manually resume portfolio (requires --confirm).")
    p_resume.add_argument("--actor", default="cli_operator")
    p_resume.add_argument("--confirm", action="store_true")

    args = parser.parse_args(argv)
    if args.command == "init":
        engine = VirtualSevenSleeveEngine(
            args.db, VirtualSleeveConfig(), auto_initialize=True
        )
        print(
            json.dumps(
                {
                    "db_path": str(args.db),
                    "portfolio": engine.portfolio_summary(),
                    "note": "Initialized paused. No trading or signal processing started.",
                },
                indent=2,
            )
        )
        return 0

    engine = VirtualSevenSleeveEngine(args.db, auto_initialize=False)
    if args.command == "status":
        print(
            json.dumps(
                {
                    "db_path": str(args.db),
                    "portfolio": engine.portfolio_summary(),
                    "sleeves": engine.sleeve_summaries(),
                },
                indent=2,
            )
        )
        return 0
    if args.command == "reconcile":
        rep = engine.reconcile()
        print(rep.model_dump_json(indent=2))
        return 0 if rep.all_ok else 2
    if args.command == "poll-once":
        poller = ControlledSignalPoller(engine)
        report = poller.poll_once(
            submit_proposals=args.submit_proposals,
            run_mtm=not args.skip_mtm,
        )
        print(report.model_dump_json(indent=2, exclude={"candidate_signals"}))
        return 0
    if args.command == "pause":
        st = engine.pause_portfolio(args.reason, actor=args.actor)
        print(st.model_dump_json(indent=2))
        return 0
    if args.command == "resume":
        st = engine.resume_portfolio(actor=args.actor, confirm=args.confirm)
        print(st.model_dump_json(indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
