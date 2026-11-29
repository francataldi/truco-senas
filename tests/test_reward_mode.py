import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from agents.ppo.net import NetConfig, build_net, load_checkpoint, save_checkpoint
from agents.ppo.rollout import run_rollouts
from agents.ppo.train import EQUITY_SCALE, TrainConfig, load_weights, reward_settings, train
from truco.rules import HEADS_UP, PAREJAS

ROOT = Path(__file__).resolve().parents[1]
TABLE = str(ROOT / "configs" / "probabilidad_ganar_parejas.json")
SETTINGS = {"hands": 24, "parallel": 6, "gamma": 1.0, "lam": 1.0, "reward_scale": 4.0, "opponent_prob": 0.0, "zero_score_prob": 0.3}


def _tiny(tmp_path: Path, name: str, **changes) -> TrainConfig:
    cfg = TrainConfig(
        rules=PAREJAS.to_dict(),
        net={"hidden": 16, "depth": 1},
        iterations=2,
        workers=1,
        hands_per_worker=8,
        parallel_hands=4,
        minibatch=64,
        epochs=1,
        eval_every=100,
        eval_matches=1,
        save_every=1,
        device="cpu",
        amp=False,
        out_dir=str(tmp_path / name),
    )
    for key, value in changes.items():
        setattr(cfg, key, value)
    return cfg


def test_points_mode_adds_nothing_to_the_rollout_settings():
    assert TrainConfig().reward_mode == "puntos"
    assert reward_settings(TrainConfig(), PAREJAS) == {}


def test_points_mode_keeps_the_same_rewards_as_before():
    net = build_net(PAREJAS, NetConfig(hidden=16, depth=1))
    before = run_rollouts(net, None, PAREJAS, SETTINGS, seed=3)
    explicit = run_rollouts(net, None, PAREJAS, {**SETTINGS, "reward_mode": "puntos"}, seed=3)
    for key in ("obs", "action", "logp", "value", "adv", "ret"):
        assert np.array_equal(before[key], explicit[key]), key
    assert np.allclose(before["ret"] * 4, np.round(before["ret"] * 4))


def test_match_mode_only_changes_the_rewards():
    net = build_net(PAREJAS, NetConfig(hidden=16, depth=1))
    points = run_rollouts(net, None, PAREJAS, SETTINGS, seed=5)
    extra = reward_settings(TrainConfig(reward_mode="partido", equity_table=TABLE), PAREJAS)
    match = run_rollouts(net, None, PAREJAS, {**SETTINGS, **extra}, seed=5)
    for key in ("obs", "action", "logp", "value"):
        assert np.array_equal(points[key], match[key]), key
    assert not np.allclose(points["ret"], match["ret"])
    assert np.abs(match["ret"]).max() <= EQUITY_SCALE / 4 + 1e-6


def test_match_mode_checks_its_table():
    with pytest.raises(ValueError):
        reward_settings(TrainConfig(reward_mode="partidos"), PAREJAS)
    with pytest.raises(ValueError):
        reward_settings(TrainConfig(reward_mode="partido"), PAREJAS)
    with pytest.raises(ValueError):
        reward_settings(TrainConfig(reward_mode="partido", equity_table=TABLE), HEADS_UP)


def test_match_mode_trains_two_iterations_on_cpu(tmp_path):
    cfg = _tiny(tmp_path, "partido", reward_mode="partido", equity_table=TABLE)
    train(cfg)
    rows = list(csv.DictReader(open(Path(cfg.out_dir) / "metrics.csv", newline="", encoding="utf-8")))
    assert [int(r["iteration"]) for r in rows] == [1, 2]
    saved = json.loads((Path(cfg.out_dir) / "config.json").read_text(encoding="utf-8"))
    assert saved["reward_mode"] == "partido" and saved["equity_scale"] == EQUITY_SCALE
    assert (Path(cfg.out_dir) / "last.pt").exists()


def test_init_from_loads_the_weights_and_resume_wins(tmp_path):
    first = build_net(PAREJAS, NetConfig(hidden=16, depth=1))
    second = build_net(PAREJAS, NetConfig(hidden=16, depth=1))
    save_checkpoint(tmp_path / "primero.pt", first, PAREJAS)
    save_checkpoint(tmp_path / "segundo.pt", second, PAREJAS)
    copy = build_net(PAREJAS, NetConfig(hidden=16, depth=1))
    load_weights(copy, str(tmp_path / "primero.pt"), NetConfig(hidden=16, depth=1))
    assert all(torch.equal(a, b) for a, b in zip(copy.state_dict().values(), first.state_dict().values()))
    with pytest.raises(ValueError):
        load_weights(build_net(PAREJAS, NetConfig(hidden=8, depth=1)), str(tmp_path / "primero.pt"), NetConfig(hidden=8, depth=1))
    cfg = _tiny(tmp_path, "desde", iterations=1, lr=0.0, lr_final=0.0, init_from=str(tmp_path / "primero.pt"))
    train(cfg)
    trained = load_checkpoint(Path(cfg.out_dir) / "last.pt")[0].state_dict()
    assert all(torch.equal(trained[k], v) for k, v in first.state_dict().items())
    cfg.iterations = 2
    cfg.init_from = str(tmp_path / "segundo.pt")
    train(cfg)
    resumed = load_checkpoint(Path(cfg.out_dir) / "last.pt")[0].state_dict()
    assert all(torch.equal(resumed[k], v) for k, v in first.state_dict().items())


PAIRS = [
    ("ppo_principal_partido", "ppo_principal_puntos_control", "ppo_principal_largo"),
    ("ppo_duelo_partido", "ppo_duelo_puntos_control", "ppo_duelo"),
]


@pytest.mark.parametrize("pair", PAIRS)
def test_experiment_configs_only_change_the_reward(pair):
    match, control, original = (TrainConfig.from_yaml(ROOT / "configs" / f"{name}.yaml") for name in pair)
    assert match.reward_mode == "partido" and control.reward_mode == "puntos"
    assert match.init_from == control.init_from == original.out_dir + "/last.pt"
    assert match.rules == control.rules == original.rules and match.net == control.net == original.net
    reward_settings(match, PAREJAS if match.rules["num_players"] == 4 else HEADS_UP)
    same = {k: v for k, v in vars(match).items() if k not in ("reward_mode", "equity_table", "out_dir")}
    assert same == {k: v for k, v in vars(control).items() if k not in ("reward_mode", "equity_table", "out_dir")}
    assert match.out_dir != control.out_dir and match.out_dir.startswith("runs_experimentos/")
