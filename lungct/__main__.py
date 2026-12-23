import argparse
import json

from .common import MODELS, config


def main():
    parser = argparse.ArgumentParser(description="Educational lung CT research pipeline")
    parser.add_argument("--config", default="configs/default.json")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--data-root")
    p.add_argument("--patients", help="Verified CSV with relative path,patient_id columns")
    p.add_argument("--patient-provenance")
    p.add_argument("--exploratory", action="store_true")
    p = sub.add_parser("train")
    p.add_argument("--model", choices=MODELS+["all"], default="all")
    sub.add_parser("select")
    sub.add_parser("report")
    p = sub.add_parser("evaluate")
    p.add_argument("--model", choices=MODELS+["all"], default="all")
    args = parser.parse_args()
    cfg = config(args.config)
    if args.command == "prepare":
        from .prepare import prepare
        root = args.data_root or cfg.get("data_root")
        if not root:
            parser.error("Dataset location required: --data-root PATH or data_root in config")
        prepare(cfg, root, args.patients, args.patient_provenance, args.exploratory)
    elif args.command == "report":
        from .report import write_results
        print(write_results(cfg))
    elif args.command == "select":
        from .train import select
        print(json.dumps(select(cfg), indent=2))
    else:
        from .evaluate import evaluate
        from .train import train
        action = train if args.command == "train" else evaluate
        for name in MODELS if args.model == "all" else [args.model]:
            action(cfg, name)


if __name__ == "__main__":
    main()
