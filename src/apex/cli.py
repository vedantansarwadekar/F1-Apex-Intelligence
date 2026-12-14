"""Command-line interface.

``python -m apex``               start the dashboard (default)
``python -m apex serve``          start the dashboard
``python -m apex demo``           generate the synthetic demo dataset
``python -m apex ingest jolpica``  download historical results (also: fastf1, radio, all)
``python -m apex train all``      train / evaluate models (also: race, laptime, risk, radio, strategy)
``python -m apex rag build``      build the RAG index
``python -m apex status``         print data / model status
``python -m apex validate``       validate warehouse tables against the unified schemas
"""

from __future__ import annotations

import argparse
import json
import sys

from apex.utils.logging import setup_logging


def _cmd_serve(args: argparse.Namespace) -> int:
    from apex.dashboard.app import run

    run(host=args.host, port=args.port, debug=args.debug)
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    from apex.data.synthetic.generator import generate_synthetic_dataset

    summary = generate_synthetic_dataset(seed=args.seed)
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_ingest(args: argparse.Namespace) -> int:
    seasons = args.seasons or None
    if args.source in ("jolpica", "all"):
        from apex.data.ingestion.jolpica import ingest_jolpica

        print(json.dumps(ingest_jolpica(seasons=seasons), indent=2))
    if args.source in ("openf1", "all"):
        from apex.data.ingestion.openf1_loader import ingest_openf1

        print(json.dumps(ingest_openf1(seasons=seasons, telemetry=not args.no_telemetry), indent=2, default=str))
    if args.source == "fastf1":  # optional: needs F1 account sign-in (see DATA_SOURCES.md)
        from apex.data.ingestion.fastf1_loader import ingest_fastf1

        print(json.dumps(ingest_fastf1(seasons=seasons, include_telemetry_sessions=not args.no_telemetry),
                         indent=2, default=str))
    if args.source in ("radio", "all"):
        from apex.data.ingestion.radio import ingest_radio

        print(json.dumps(ingest_radio(seasons=seasons, transcribe=not args.no_transcribe), indent=2, default=str))
    if args.source in ("wiki", "all"):
        from apex.rag.wikipedia import ingest_circuit_summaries

        print(json.dumps(ingest_circuit_summaries(), indent=2))
    if args.source in ("history", "all"):
        from apex.data.ingestion.jolpica import ingest_jolpica_history

        print(json.dumps(ingest_jolpica_history(), indent=2, default=str))
    if args.source in ("media", "all"):
        from apex.data.ingestion.media import ingest_driver_portraits

        # drivers from 2005 on + every historical podium finisher; Commons-hosted (free) lead images only
        print(json.dumps(ingest_driver_portraits(min_season=2005, min_podiums=1), indent=2, default=str))
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    from apex.models.training import train

    results = train(args.target, dataset=args.dataset, tune=args.tune)
    print(json.dumps(results, indent=2, default=str))
    return 0


def _cmd_rag(args: argparse.Namespace) -> int:
    from apex.rag.index import build_index

    print(json.dumps(build_index(dataset=args.dataset), indent=2, default=str))
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    from apex.data.catalog import data_status

    print(json.dumps(data_status(), indent=2, default=str))
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    from apex.data.catalog import validate_all

    reports = validate_all()
    print(json.dumps(reports, indent=2, default=str))
    return 0 if all(r["ok"] for d in reports.values() for r in d) else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="apex", description="F1 Apex Intelligence")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="command")

    s = sub.add_parser("serve", help="start the dashboard")
    s.add_argument("--host", default=None)
    s.add_argument("--port", type=int, default=None)
    s.add_argument("--debug", action="store_true")
    s.set_defaults(func=_cmd_serve)

    d = sub.add_parser("demo", help="generate the synthetic demo dataset")
    d.add_argument("--seed", type=int, default=7)
    d.set_defaults(func=_cmd_demo)

    i = sub.add_parser("ingest", help="download real data")
    i.add_argument("source", choices=["jolpica", "openf1", "fastf1", "radio", "wiki", "history", "media", "all"])
    i.add_argument("--seasons", type=int, nargs="*")
    i.add_argument("--no-telemetry", action="store_true")
    i.add_argument("--no-transcribe", action="store_true")
    i.set_defaults(func=_cmd_ingest)

    t = sub.add_parser("train", help="train and evaluate models")
    t.add_argument("target", choices=["all", "race", "laptime", "risk", "radio", "strategy", "rl"])
    t.add_argument("--dataset", choices=["real", "synthetic", "auto"], default="auto")
    t.add_argument("--tune", action="store_true", help="run Optuna tuning where supported")
    t.set_defaults(func=_cmd_train)

    r = sub.add_parser("rag", help="RAG index operations")
    r.add_argument("action", choices=["build"])
    r.add_argument("--dataset", choices=["real", "synthetic", "auto"], default="auto")
    r.set_defaults(func=_cmd_rag)

    st = sub.add_parser("status", help="data and model status")
    st.set_defaults(func=_cmd_status)
    v = sub.add_parser("validate", help="validate warehouse tables")
    v.set_defaults(func=_cmd_validate)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    setup_logging("DEBUG" if args.verbose else "INFO")
    if not args.command:
        args = parser.parse_args(["serve", *(argv or [])])
    return int(args.func(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
