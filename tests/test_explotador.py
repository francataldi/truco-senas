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
from truco.rules import HEADS_UP, Rules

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
    assert torch.load(out / "state.pt", weights_only=True)["snapshots"] == []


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


ROOT = Path(__file__).resolve().parents[1]
RIVALES = {
    "senas": "ppo_principal_largo",
    "espias": "ppo_espias_largo",
    "sin_senas": "ppo_sin_senas_largo",
    "duelo": "ppo_duelo",
}


@pytest.mark.parametrize("name", ["senas", "espias", "sin_senas", "duelo", "teoria_de_juegos", "clasico"])
def test_exploiter_configs_play_with_the_rules_of_their_rival(name):
    cfg = TrainConfig.from_yaml(ROOT / "configs" / f"explotador_{name}.yaml")
    assert cfg.out_dir == f"runs_experimentos/explotador_{name}"
    rules = Rules(**cfg.rules)
    if name in RIVALES:
        rival = TrainConfig.from_yaml(ROOT / "configs" / f"{RIVALES[name]}.yaml")
        assert cfg.fixed_opponent == f"ppo:{rival.out_dir}/last.pt"
        assert rules == Rules(**rival.rules)
    elif name == "teoria_de_juegos":
        assert cfg.fixed_opponent == "cfr:runs_largo/cfr/heads_up.npz"
        assert rules == HEADS_UP
    else:
        assert cfg.fixed_opponent == "heuristic"
        assert rules == Rules()


def _fake_exploiter(base, key, rules, spec, measure, init="", start=None):
    run = base / f"explotador_{key}"
    run.mkdir(parents=True)
    config = {"rules": rules.to_dict(), "iterations": 100, "fixed_opponent": spec, "init_from": init}
    (run / "config.json").write_text(json.dumps(config), encoding="utf-8")
    if start is not None:
        (run / "vs_rival_inicio.json").write_text(json.dumps(start), encoding="utf-8")
    fixed = [{"matches": 100, "win_rate": 0.3 + i / 500, "ci95": [0.2, 0.5]} for i in (50, 100)]
    lines = [{"iteration": i, "vs_heuristic": {"win_rate": 0.5}, "vs_fixed": f} for i, f in zip((50, 100), fixed)]
    (run / "eval.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
    (run / "iter_000100.pt").write_bytes(b"")
    if measure is not None:
        (run / "vs_rival.json").write_text(json.dumps(measure), encoding="utf-8")
    return run


def test_exploitability_summary_reads_comparar_and_evaluate_outputs(tmp_path):
    import importlib.util
    import subprocess
    import sys

    base = tmp_path / "runs_experimentos"
    comparar = {"b": "heuristic", "rules": PAREJAS.to_dict(), "duplicado": True, "partidos": 400, "gana_a": 0.8, "diferencia_por_mano": {"diff": 0.9}}
    _fake_exploiter(base, "clasico", PAREJAS, "heuristic", comparar)
    evaluate = {"b": "ppo:runs_largo\\duelo\\last.pt", "rules": HU.to_dict(), "duplicado": True, "matches": 200, "win_rate": 0.55}
    _fake_exploiter(base, "duelo", HU, "ppo:runs_largo/duelo/last.pt", evaluate)
    _fake_exploiter(base, "teoria_de_juegos", HU, "cfr:x.npz", {**evaluate, "b": "cfr:x.npz", "rules": PAREJAS.to_dict(), "win_rate": 0.6})
    _fake_exploiter(base, "senas", PAREJAS, "ppo:runs_largo/parejas_senas/last.pt", None)
    out = tmp_path / "salida"
    script = ROOT / "scripts" / "explotabilidad.py"
    cmd = [sys.executable, str(script), "--base", str(base), "--out", str(out)]
    done = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", cwd=ROOT, timeout=300)
    assert done.returncode == 0, done.stderr
    summary = json.loads((out / "explotabilidad.json").read_text(encoding="utf-8"))
    rows = {r["clave"]: r for r in summary["explotadores"]}
    assert [r["clave"] for r in summary["explotadores"]] == ["senas", "duelo", "teoria_de_juegos", "clasico"]
    assert rows["senas"]["final"] is None and rows["senas"]["terminado"]
    assert rows["clasico"]["final"]["tasa"] == 0.8 and rows["clasico"]["final"]["ci95"][0] < 0.8 < rows["clasico"]["final"]["ci95"][1]
    assert rows["duelo"]["final"]["rival_coincide"] and rows["duelo"]["final"]["reglas_coinciden"]
    assert not rows["teoria_de_juegos"]["final"]["reglas_coinciden"]
    assert len(rows["duelo"]["curva"]) == 2
    assert (out / "explotabilidad.png").stat().st_size > 0
    assert "IA de mano a mano" in done.stdout and "80,0% (entre" in done.stdout
    spec = importlib.util.spec_from_file_location("explotabilidad", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert list(module._smooth(np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0]), 5)) == [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]


def test_exploitability_reports_where_each_exploiter_started_and_how_much_it_gained(tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location("explotabilidad", ROOT / "scripts" / "explotabilidad.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    base = tmp_path / "runs_experimentos"
    copy = {"b": "ppo:runs_largo\\duelo\\last.pt", "rules": HU.to_dict(), "duplicado": True, "matches": 200, "win_rate": 0.55}
    _fake_exploiter(base, "duelo", HU, "ppo:runs_largo/duelo/last.pt", copy, init="runs_largo/duelo/last.pt")
    final = {"a": "ppo:x", "b": "heuristic", "rules": PAREJAS.to_dict(), "duplicado": True, "partidos": 400, "gana_a": 0.8}
    start = {**final, "a": "ppo:runs_largo\\parejas_senas\\last.pt", "gana_a": 0.75}
    _fake_exploiter(base, "clasico", PAREJAS, "heuristic", final, init="runs_largo/parejas_senas/last.pt", start=start)
    cfr = {"b": "cfr:x.npz", "rules": HU.to_dict(), "duplicado": True, "matches": 200, "win_rate": 0.6}
    _fake_exploiter(base, "teoria_de_juegos", HU, "cfr:x.npz", cfr, init="runs_largo/duelo/last.pt")
    summary = module.gather(sorted(base.glob("explotador_*")), "vs_rival.json")
    rows = {r["clave"]: r for r in summary["explotadores"]}
    duelo = rows["duelo"]
    assert duelo["inicio"]["fuente"] == "copia del rival" and duelo["inicio"]["tasa"] == 0.5
    assert duelo["subio"]["diff"] == pytest.approx(0.05)
    assert duelo["subio"]["ci95"] == pytest.approx([duelo["final"]["ci95"][0] - 0.5, duelo["final"]["ci95"][1] - 0.5], abs=1e-4)
    clasico = rows["clasico"]
    assert clasico["inicio"]["fuente"] == "medido" and clasico["inicio"]["jugador_coincide"]
    assert clasico["subio"]["diff"] == pytest.approx(0.05)
    lo, hi = clasico["subio"]["ci95"]
    assert lo < 0 < 0.05 < hi
    assert rows["teoria_de_juegos"]["inicio"] is None and rows["teoria_de_juegos"]["subio"] is None
    text = module.table(summary)
    assert "50,0% (es una copia del rival)" in text and "75,0% (entre" in text and "+5,0 puntos porcentuales (entre" in text
    module.plot(summary, tmp_path / "explotabilidad.png")
    assert (tmp_path / "explotabilidad.png").stat().st_size > 0
