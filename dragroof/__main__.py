import json
from argparse import ArgumentParser
from pathlib import Path

import torch

from .inference import evaluate, predict
from .model import load_model
from .train import train


def positive(value):
    n = int(value)
    if n < 1:
        raise ValueError("Expected a positive integer")
    return n


def main():
    cli = ArgumentParser(prog="dragroof")
    sub = cli.add_subparsers(dest="command", required=True)
    for name in ("predict", "train"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--images", required=True)
        cmd.add_argument("--annotations", required=True)
        cmd.add_argument("--output", required=True)
        cmd.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
        if name == "predict":
            cmd.add_argument("--weights", required=True)
            cmd.add_argument("--steps", type=positive, default=5)
            cmd.add_argument("--threshold", type=float, default=0.5)
            cmd.add_argument("--chunk", type=positive, default=8)
            cmd.add_argument("--legacy-shift", action="store_true")
            cmd.add_argument("--visualize")
        else:
            group = cmd.add_mutually_exclusive_group()
            group.add_argument("--weights")
            group.add_argument(
                "--tiny", action="store_true", help="Small model for pipeline tests only"
            )
            cmd.add_argument("--epochs", type=positive, default=48)
            cmd.add_argument("--max-prompts", type=positive, default=60)
            cmd.add_argument("--lr", type=float, default=0.0025)
            cmd.add_argument("--seed", type=int, default=42)
            cmd.add_argument("--freeze-encoder", action="store_true")
    cmd = sub.add_parser("evaluate")
    cmd.add_argument("--annotations", required=True)
    cmd.add_argument("--predictions", required=True)
    cmd = sub.add_parser("convert")
    cmd.add_argument("source")
    cmd.add_argument("destination")
    args = cli.parse_args()
    if args.command == "train":
        train(args)
    elif args.command == "predict":
        predict(args)
    elif args.command == "evaluate":
        print(json.dumps(evaluate(args.annotations, args.predictions), indent=2))
    else:
        model = load_model(args.source)
        dst = Path(args.destination)
        dst.parent.mkdir(parents=True, exist_ok=True)
        with dst.open("xb") as f:
            torch.save({"state_dict": model.state_dict(), "tiny": model.tiny}, f)


if __name__ == "__main__":
    main()
