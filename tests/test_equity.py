import json
import os
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from agents.base import RandomAgent
from agents.equity import EquityTable, build_table, monotone, solve
from agents.simulate import Game, run_games, sample_rows
from truco.engine import TrucoMatch
from truco.rules import Rules

ROOT = Path(__file__).resolve().parents[1]
ENV = {**os.environ, "OMP_NUM_THREADS": "1", "PYTHONIOENCODING": "utf-8"}
TABLES = {4: ROOT / "configs" / "probabilidad_ganar_parejas.json", 2: ROOT / "configs" / "probabilidad_ganar_mano_a_mano.json"}


@pytest.fixture(scope="module", params=sorted(TABLES))
def table(request):
    return EquityTable.load(TABLES[request.param])


def test_table_matches_its_rules(table):
    rules = Rules(**table.meta["rules"])
    table.check(rules)
    assert table.w.shape == (2, rules.target, rules.target)
    assert table.meta["manos_por_marcador"] >= 1000
    assert table.meta["error_tipico"]["maximo"] < 0.02


def test_borders_are_zero_and_one(table):
    t = table.target
    for score in range(t):
        assert table.value(t, score, True) == 1.0
        assert table.value(t + 3, score, False) == 1.0
        assert table.value(score, t, True) == 0.0
        assert table.value(score, t + 2, False) == 0.0
    assert ((table.w >= 0) & (table.w <= 1)).all()


def test_more_own_points_never_lowers_the_chance(table):
    assert (np.diff(table.w, axis=1) >= 0).all()
    assert (np.diff(table.w, axis=2) <= 0).all()


def test_both_teams_add_up_to_one(table):
    assert np.allclose(table.w[0], 1.0 - table.w[1].T)


def test_starting_score_is_close_to_even(table):
    assert abs(table.value(0, 0, True) - 0.5) < 0.05


def _exact(target: int, p: float) -> np.ndarray:
    memo = {}

    def win(a: int, b: int, mano: bool) -> float:
        if a >= target:
            return 1.0
        if b >= target:
            return 0.0
        key = (a, b, mano)
        if key not in memo:
            q = p if mano else 1 - p
            memo[key] = q * win(a + 1, b, not mano) + (1 - q) * win(a, b + 1, not mano)
        return memo[key]

    return np.array([[[win(a, b, bool(m)) for b in range(target)] for a in range(target)] for m in range(2)])


def test_dynamic_programming_matches_exact_chain():
    target, p = 4, 0.7
    counts = np.zeros((target, target, target + 1, target + 1), dtype=np.int64)
    counts[:, :, 1, 0] = 70
    counts[:, :, 0, 1] = 30
    table = build_table(counts, samples=0)
    assert np.allclose(table.w, _exact(target, p))
    assert np.allclose(solve(counts), table.w[1])


def test_monotone_projection_fixes_small_violations():
    rng = np.random.default_rng(0)
    base = np.clip(0.5 + 0.03 * (np.arange(6)[:, None] - np.arange(6)[None, :]), 0, 1)
    noisy = base + rng.normal(0, 0.01, base.shape)
    fixed = monotone(noisy)
    assert (np.diff(fixed, axis=0) >= -1e-12).all()
    assert (np.diff(fixed, axis=1) <= 1e-12).all()
    assert np.abs(fixed - noisy).max() < 0.05


@pytest.mark.parametrize("players", [2, 4])
def test_rewards_of_a_full_match_telescope(players):
    table = EquityTable.load(TABLES[players])
    rules = Rules(num_players=players)
    for seed in range(3):
        first = seed % players
        match = TrucoMatch(rules, rng=random.Random(seed), first_mano=first)
        agents = [RandomAgent(seed=seed * 10 + s) for s in range(players)]
        totals = [0.0, 0.0]
        while not match.done:
            hand = match.new_hand()
            while not hand.done:
                hand.step(agents[hand.current_player].act(hand, hand.current_player))
            for team in (0, 1):
                totals[team] += table.delta(hand, team)
            match.close_hand()
        for team in (0, 1):
            start = table.value(0, 0, first % 2 == team)
            assert totals[team] == pytest.approx((1.0 if match.winner == team else 0.0) - start)


def test_sampling_respects_zero_probabilities():
    probs = np.array([[0.0, 1.0, 0.0], [0.5, 0.0, 0.5]] * 500)
    picks = sample_rows(probs, np.random.default_rng(0))
    assert (picks[::2] == 1).all()
    assert set(picks[1::2]) == {0, 2}


def test_parallel_runner_finishes_every_game():
    rules = Rules(num_players=4)
    rng = random.Random(0)
    left = [30]
    finished = []

    def new_game():
        if not left[0]:
            return None
        left[0] -= 1
        return Game(TrucoMatch(rules, rng=random.Random(rng.random())).new_hand(), (0, 1, 0, 1))

    def done(game):
        finished.append(game.hand.points[:])
        return False

    run_games([RandomAgent(seed=1), RandomAgent(seed=2)], new_game, done, parallel=8)
    assert len(finished) == 30
    assert all(sum(points) >= 1 for points in finished)


def test_equity_script_runs_with_minimal_values(tmp_path):
    out = tmp_path / "tabla.json"
    conteos = tmp_path / "conteos.npz"
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "equity.py"),
        "--politica",
        "heuristic",
        "--players",
        "2",
        "--target",
        "4",
        "--manos",
        "6",
        "--workers",
        "1",
        "--bootstrap",
        "3",
        "--conteos",
        str(conteos),
        "--out",
        str(out),
        "--figura",
        str(tmp_path / "w.png"),
    ]
    done = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", env=ENV, cwd=ROOT, timeout=300)
    assert done.returncode == 0, done.stderr
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["objetivo"] == 4 and data["manos_por_marcador"] == 6
    assert np.asarray(data["w"]).shape == (2, 4, 4)
    assert conteos.exists() and (tmp_path / "w.png").exists()
    again = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", env=ENV, cwd=ROOT, timeout=300)
    assert again.returncode == 0 and "conteos leídos" in again.stdout
