import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from agents.base import RandomAgent
from agents.cfr import MCCFR
from agents.heuristic import HeuristicAgent
from agents.ppo.net import NetConfig, build_net, save_checkpoint
from agents.ppo.rollout import collect, run_rollouts
from agents.ppo.train import TrainConfig, train
from truco.rules import Rules

PAREJAS = Rules(num_players=4, signals=True)
HU = Rules(num_players=2, signals=False)
SETTINGS = {"hands": 10, "parallel": 4, "gamma": 1.0, "lam": 0.95, "reward_scale": 4.0, "opponent_prob": 1.0, "zero_score_prob": 0.5}


class Counting(RandomAgent):
    def __init__(self) -> None:
        super().__init__(seed=0)
        self.seats = set()

    def act(self, hand, seat):
        self.seats.add(seat % 2)
        return super().act(hand, seat)


def _tiny_cfg(tmp_path, name, rules, fixed):
    return TrainConfig(
        rules=rules.to_dict(),
        net={"hidden": 16, "depth": 1},
        iterations=2,
        workers=1,
        hands_per_worker=6,
        parallel_hands=3,
        minibatch=64,
        epochs=1,
        eval_every=2,
        eval_matches=2,
        save_every=2,
        snapshot_every=1,
        device="cpu",
        amp=False,
        fixed_opponent=fixed,
        out_dir=str(tmp_path / name),
    )


def test_rollouts_against_a_generic_agent_only_learn_from_the_other_team():
    net = build_net(PAREJAS, NetConfig(hidden=16, depth=1))
    rival = Counting()
    batch = run_rollouts(net, rival, PAREJAS, SETTINGS, seed=0)
    assert batch["stats"]["vs_snapshot"] == SETTINGS["hands"]
    assert rival.seats == {0, 1}
    assert batch["action"].shape[0] > 0
    assert batch["mask"][np.arange(batch["action"].shape[0]), batch["action"]].all()


def test_collect_builds_the_fixed_opponent_from_its_spec(tmp_path):
    net = build_net(PAREJAS, NetConfig(hidden=16, depth=1))
    rival = build_net(PAREJAS, NetConfig(hidden=8, depth=2))
    path = tmp_path / "rival.pt"
    save_checkpoint(path, rival, PAREJAS)
    state = {k: v.numpy() for k, v in net.state_dict().items()}
    for spec in (f"ppo:{path}", "heuristic"):
        batch = collect((state, spec, PAREJAS.to_dict(), net.cfg.to_dict(), SETTINGS, 1))
        assert batch["stats"]["vs_snapshot"] == SETTINGS["hands"]
        assert batch["action"].shape[0] > 0


def test_training_against_a_fixed_rival_reports_the_rate_against_it(tmp_path):
    rival = build_net(PAREJAS, NetConfig(hidden=8, depth=1))
    path = tmp_path / "rival.pt"
    save_checkpoint(path, rival, PAREJAS)
    cfg = _tiny_cfg(tmp_path, "explotador", PAREJAS, f"ppo:{path}")
    train(cfg)
    out = Path(cfg.out_dir)
    rows = list(csv.DictReader(open(out / "metrics.csv", newline="", encoding="utf-8")))
    assert rows[-1]["win_vs_fixed"] != ""
    last = json.loads((out / "eval.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert last["vs_fixed"]["matches"] == 2
    assert json.loads((out / "config.json").read_text(encoding="utf-8"))["fixed_opponent"] == f"ppo:{path}"
    assert torch.load(out / "state.pt", weights_only=False)["snapshots"] == []


def test_training_against_the_game_theory_bot_and_the_classic(tmp_path):
    solver = MCCFR(HU, seed=0)
    for _ in range(30):
        solver.iterate()
    path = tmp_path / "bot.npz"
    solver.policy().save(path)
    train(_tiny_cfg(tmp_path, "cfr", HU, f"cfr:{path}"))
    train(_tiny_cfg(tmp_path, "clasico", PAREJAS, "heuristic"))
    for name in ("cfr", "clasico"):
        assert (tmp_path / name / "iter_000002.pt").exists()


def test_fixed_rival_must_share_the_rules(tmp_path):
    rival = build_net(PAREJAS, NetConfig(hidden=8, depth=1))
    path = tmp_path / "rival.pt"
    save_checkpoint(path, rival, PAREJAS)
    cfg = _tiny_cfg(tmp_path, "mal", Rules(num_players=4, signals=True, spy_prob=0.5), f"ppo:{path}")
    with pytest.raises(ValueError, match="otras reglas"):
        train(cfg)


def test_classic_rival_plays_both_seats_of_its_team():
    rival = HeuristicAgent(seed=0)
    net = build_net(PAREJAS, NetConfig(hidden=16, depth=1))
    batch = run_rollouts(net, rival, PAREJAS, {**SETTINGS, "hands": 4}, seed=3)
    assert batch["stats"]["hands"] == 4
