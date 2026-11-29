import json
import os
import subprocess
import sys
from pathlib import Path

import agents.registry as registry
from agents.base import Agent
from agents.finales import measure, observed_teams, parse_scores
from truco import actions as A
from truco.rules import HEADS_UP

ROOT = Path(__file__).resolve().parents[1]
ENV = {**os.environ, "OMP_NUM_THREADS": "1", "PYTHONIOENCODING": "utf-8"}


class Quitter(Agent):
    def act(self, hand, seat):
        legal = hand.legal_actions()
        if hand.pending is not None:
            return A.NO_QUIERO
        return A.MAZO if A.MAZO in legal else legal[0]


def test_scores_and_teams():
    assert parse_scores(["0-0", "10-29"]) == [(0, 0), (10, 29)]
    assert observed_teams(29, 29, True) == (0, 1)
    assert observed_teams(29, 29, False) == (0,)
    assert observed_teams(10, 29, True) == (0,)


def test_counts_every_mazo_and_every_lost_match(monkeypatch):
    monkeypatch.setattr(registry, "make_agent", lambda spec, seed=None: Quitter())
    result = measure(HEADS_UP, "quitter", None, [(0, 0), (10, 29), (29, 10)], hands=12, matches=6)
    rows = {row["marcador"]: row for row in result["marcadores"]}
    assert rows["0-0"]["mazo_por_turno"]["p"] == 1.0
    assert rows["0-0"]["mazo_por_turno"]["n"] == 18
    assert rows["0-0"]["se_mira"] == "los dos equipos"
    assert (rows["10-29"]["gana_el_partido"]["n"], rows["10-29"]["gana_el_partido"]["k"]) == (6, 0)
    assert rows["29-10"]["gana_el_partido"]["p"] == 1.0
    assert rows["10-29"]["rechaza_truco"]["n"] == 0


def test_against_a_rival_only_one_team_is_watched():
    result = measure(HEADS_UP, "heuristic", "random", [(29, 29)], hands=20, matches=10)
    row = result["marcadores"][0]
    assert result["rival"] == "random"
    assert row["se_mira"] == "el equipo que va 29"
    assert row["gana_el_partido"]["n"] == 10


def test_script_runs_with_minimal_values(tmp_path):
    out = tmp_path / "finales.json"
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "medir_finales.py"),
        "--agente",
        "heuristic",
        "--players",
        "2",
        "--marcadores",
        "0-0",
        "29-29",
        "--manos",
        "20",
        "--partidos",
        "4",
        "--workers",
        "1",
        "--tabla",
        str(ROOT / "configs" / "probabilidad_ganar_mano_a_mano.json"),
        "--json",
        str(out),
    ]
    done = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", env=ENV, cwd=ROOT, timeout=300)
    assert done.returncode == 0, done.stderr
    data = json.loads(out.read_text(encoding="utf-8"))
    assert [row["marcador"] for row in data["marcadores"]] == ["0-0", "29-29"]
    assert data["marcadores"][1]["gana_el_partido"]["n"] == 4
    assert 0 <= data["marcadores"][1]["tabla"] <= 1
    assert "gana el partido" in done.stdout
