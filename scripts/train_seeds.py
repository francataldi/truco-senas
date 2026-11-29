import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents.ppo.train import TrainConfig, train


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/ppo_semillas.yaml")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--out", default=None)
    p.add_argument("--iterations", type=int, default=None)
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--spy", type=float, default=None)
    p.add_argument("--simultaneas", action="store_true")
    p.add_argument("--fresh", action="store_true")
    return p


def configure(args: argparse.Namespace, seed: int) -> TrainConfig:
    cfg = TrainConfig.from_yaml(args.config)
    cfg.seed = seed
    template = args.out or cfg.out_dir
    if "{seed}" not in template:
        template = f"{template}/seed_{{seed}}"
    cfg.out_dir = template.replace("{seed}", str(seed))
    if args.iterations:
        cfg.iterations = args.iterations
    if args.workers:
        cfg.workers = args.workers
    if args.spy is not None:
        cfg.rules = {**cfg.rules, "spy_prob": args.spy}
    if args.simultaneas:
        cfg.rules = {**cfg.rules, "simultaneous_signals": True}
    if args.fresh:
        cfg.resume = False
    return cfg


def main() -> None:
    args = parser().parse_args()
    for seed in args.seeds:
        cfg = configure(args, seed)
        print(f"=== semilla {seed} -> {cfg.out_dir}", flush=True)
        print(train(cfg), flush=True)


if __name__ == "__main__":
    main()
