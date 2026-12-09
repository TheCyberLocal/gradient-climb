"""Small public command line for the completed experiment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .demo import DEFAULT_MODEL
from .evaluation import evaluate, summarize
from .policy import AlwaysGasPolicy, LinearPolicy, RandomPolicy, SpeedGovernorPolicy
from .training import train


def main(argv=None):
    parser = argparse.ArgumentParser(prog="gradientclimb")
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="Play against the frozen model locally")
    demo.add_argument("--host", default="127.0.0.1")
    demo.add_argument("--port", type=int, default=8765)
    training = commands.add_parser("train", help="Run a bounded independent CEM training run")
    training.add_argument("--output", type=Path, required=True)
    training.add_argument("--seed", type=int, required=True)
    training.add_argument("--seconds", type=float, default=90)
    training.add_argument("--generations", type=int, default=12)
    training.add_argument("--population", type=int, default=20)
    assessment = commands.add_parser("evaluate", help="Evaluate one controller on seeded courses")
    assessment.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    assessment.add_argument(
        "--baseline", choices=["model", "random", "always-gas", "governor"], default="model"
    )
    assessment.add_argument("--terrain", choices=["rolling", "rough", "alpine"], default="rolling")
    assessment.add_argument("--seed-start", type=int, default=50000)
    assessment.add_argument("--episodes", type=int, default=24)
    assessment.add_argument("--output", type=Path)
    qualification = commands.add_parser("qualify", help="Freeze held-out qualification once")
    qualification.add_argument("--evidence", type=Path)
    report = commands.add_parser("report", help="Verify evidence and rebuild final figures/report")
    report.add_argument("--evidence", type=Path)
    verify = commands.add_parser(
        "verify", help="Reconstruct evidence; optionally replay every episode"
    )
    verify.add_argument("--evidence", type=Path)
    verify.add_argument("--replay", action="store_true")
    args = parser.parse_args(argv)
    if args.command in {"qualify", "report", "verify"}:
        from .research import EVIDENCE, build_report, qualify
        from .research import verify as verify_evidence

        evidence = args.evidence or EVIDENCE
        if args.command == "qualify":
            result = qualify(evidence)
            print(json.dumps({"model": result["model"], "criteria": result["criteria"]}, indent=2))
        elif args.command == "report":
            build_report(evidence)
            print(json.dumps({"report": "research/final-report.md", "verified": True}, indent=2))
        else:
            print(json.dumps(verify_evidence(evidence, replay=args.replay), indent=2))
        return
    if args.command == "demo":
        import uvicorn

        from .demo import create_app

        uvicorn.run(create_app(), host=args.host, port=args.port, access_log=False)
        return
    if args.command == "train":
        print(
            json.dumps(
                train(
                    args.output,
                    seed=args.seed,
                    seconds=args.seconds,
                    max_generations=args.generations,
                    population=args.population,
                ),
                indent=2,
            )
        )
        return
    policies = {
        "model": lambda: LinearPolicy.load(args.model),
        "random": lambda: RandomPolicy(args.seed_start),
        "always-gas": AlwaysGasPolicy,
        "governor": SpeedGovernorPolicy,
    }
    rows = evaluate(
        policies[args.baseline](),
        list(range(args.seed_start, args.seed_start + args.episodes)),
        args.terrain,
    )
    result = {
        "controller": args.baseline,
        "terrain": args.terrain,
        "rows": rows,
        "summary": summarize(rows),
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["summary"], indent=2))
