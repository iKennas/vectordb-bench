import argparse
import json
import sys

from .runner import run_benchmark


def _run(args):
    report = run_benchmark(args.dataset, backends=args.backends)
    out = report.to_dict()
    if args.json:
        print(json.dumps(out, indent=2))
    else:
        print(f"dataset: {report.dataset}  k={report.k}\n")
        print(f"{'backend':<12} {'insert_ms':>10} {'recall@k':>10} {'avg_q_ms':>10}")
        print("-" * 46)
        for r in report.results:
            print(
                f"{r.backend:<12} {r.insert_ms:>10.2f} {r.recall_at_k:>10.4f} {r.avg_query_ms:>10.3f}"
            )
    return 0


def build_parser():
    p = argparse.ArgumentParser(prog="vdbench", description="benchmark vector databases")
    sub = p.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run", help="run benchmark on a dataset")
    run.add_argument("--dataset", required=True, help="path to samples.json")
    run.add_argument(
        "--backends",
        nargs="+",
        choices=["pinecone", "chroma", "qdrant", "pgvector"],
        help="subset of backends (default: all)",
    )
    run.add_argument("--json", action="store_true", help="emit JSON report")
    run.set_defaults(fn=_run)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
