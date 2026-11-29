import json
import random
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch

from agents.cfr import MCCFR
from agents.ppo.net import NetConfig, build_net, save_checkpoint
from agents.signal_analysis import ENVIDO_NAMES, TOP_CARD_NAMES, envido_bucket, summarize, top_card_bucket
from demo.catalog import Catalog
from demo.dictionary import RARE, UNUSED, concept_holds, from_summary
from demo.service import DemoService, Settings, route
from truco.cards import N_CARDS
from truco.features import FEATURE_NAMES, hand_features
from truco.rules import Rules

SIGNALS = Rules(num_players=4, signals=True)
DUEL = Rules(num_players=2, signals=False)
ANCHO = TOP_CARD_NAMES.index("ancho")
TRES = TOP_CARD_NAMES.index("tres")


def spoken(position: int, top: int) -> int:
    if position == 0:
        return 0 if top == ANCHO else 1
    if position == 3:
        return 0 if top == TRES else 2
    return 3


def fake_round(hands: int = 3000, seed: int = 0) -> dict:
    rng = random.Random(seed)
    tokens, feats, tops, envidos, positions = [], [], [], [], []
    for _ in range(hands):
        deck = rng.sample(range(N_CARDS), 12)
        for p in range(4):
            cards = deck[3 * p : 3 * p + 3]
            top = top_card_bucket(cards)
            tokens.append(spoken(p, top))
            feats.append(hand_features(cards))
            tops.append(top)
            envidos.append(envido_bucket(cards))
            positions.append(p)
    return {
        "tokens": np.array(tokens),
        "features": np.array(feats),
        "top": np.array(tops),
        "envido": np.array(envidos),
        "posicion": np.array(positions),
    }


@pytest.fixture(scope="module")
def summary():
    return summarize(fake_round(), SIGNALS.signal_vocab, bootstrap=0)


@pytest.fixture(scope="module")
def runs(tmp_path_factory, summary):
    root = tmp_path_factory.mktemp("runs")
    torch.manual_seed(0)
    old = {k: v for k, v in summary.items() if k != "por_posicion"}
    for name, data in (("parejas_senas", summary), ("viejo", old)):
        folder = root / name
        (folder / "senas").mkdir(parents=True)
        save_checkpoint(folder / "last.pt", build_net(SIGNALS, NetConfig(hidden=16, depth=1)), SIGNALS, {"iteration": 3})
        (folder / "senas" / "diccionario.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    (root / "parejas_senas" / "vs_heuristico.json").write_text(json.dumps({"win_rate": 0.769, "ci95": [0.75, 0.7869]}), encoding="utf-8")
    solver = MCCFR(DUEL, seed=0)
    for _ in range(30):
        solver.iterate()
    solver.policy().save(root / "cfr" / "heads_up.npz")
    (root / "cfr" / "heads_up.json").write_text(json.dumps({"iterations": 5_000_000, "vs_heuristic": {"win_rate": 0.7275}}), encoding="utf-8")
    (root / "cfr" / "heads_up_vs_heuristico.json").write_text(json.dumps({"win_rate": 0.7685, "ci95": [0.7495, 0.7865]}), encoding="utf-8")
    return root


@pytest.fixture(scope="module")
def service(runs):
    return DemoService(Settings(roots=[runs], base=runs.parent, dictionary_hands=80, prefetch=False, torch_threads=None))


def test_summary_keeps_a_full_dictionary_per_position(summary):
    vocab = SIGNALS.signal_vocab
    assert len(summary["p_tramo_envido_dada_seña"]) == vocab
    assert set(summary["diccionario"][0]["p_tramo_envido"]) == set(ENVIDO_NAMES)
    rows = summary["por_posicion"]["posiciones"]
    assert [r["nombre"] for r in rows] == ["mano", "segundo", "tercero", "pie"]
    for row in rows:
        assert row["señas_observadas"] == 3000
        assert np.array(row["p_rasgo_dada_seña"]).shape == (vocab, len(FEATURE_NAMES))
        assert len(row["p_rasgo_base"]) == len(FEATURE_NAMES)
        assert np.array(row["p_tramo_envido_dada_seña"]).shape == (vocab, len(ENVIDO_NAMES))
        for entry in row["diccionario"]:
            assert entry["frecuencia"] == pytest.approx(row["frecuencia"][entry["seña"]], abs=1e-4)
            assert sum(entry["p_tramo_envido"].values()) == pytest.approx(1, abs=0.01)
    mano = {e["seña"]: e for e in rows[0]["diccionario"]}
    pie = {e["seña"]: e for e in rows[3]["diccionario"]}
    assert mano[0]["p_carta_mas_alta"]["ancho"] == 1.0
    assert pie[0]["p_carta_mas_alta"]["tres"] == 1.0


def test_dictionary_reads_each_position_and_falls_back_without_them(summary):
    words = from_summary(summary, "archivo")
    assert [p.name for p in words.positions] == ["mano", "segundo", "tercero", "pie"]
    assert words.label(0, 0) == "un ancho"
    assert words.label(0, 3) == "un tres"
    assert words.label(0, 1) == UNUSED and words.label(0) in ("un ancho", "un tres")
    assert words.label(0, None) == words.label(0) and words.label(0, 7) == words.label(0)
    sides = words.contrast["sides"]
    assert words.contrast["gesture"] == "cejas" and {s["label"] for s in sides} == {"un ancho", "un tres"}
    old = from_summary({k: v for k, v in summary.items() if k != "por_posicion"}, "archivo")
    assert old.positions == [] and old.contrast is None
    assert all(old.label(t, p) == words.label(t) for t in range(8) for p in range(4))
    broken = json.loads(json.dumps(summary))
    broken["por_posicion"]["posiciones"][2]["p_rasgo_dada_seña"] = "nada"
    assert from_summary(broken, "archivo").positions == []


def test_rare_gestures_are_not_given_a_meaning(summary):
    rare = json.loads(json.dumps(summary))
    row = rare["por_posicion"]["posiciones"][0]
    for entry in row["diccionario"]:
        if entry["seña"] == 0:
            entry["frecuencia"] = 0.004
    assert from_summary(rare, "archivo").label(0, 0) == RARE


def find_game(service, seats, position, tries=60):
    for seed in range(tries):
        status, game = route(service, "POST", "/api/games", {"mode": "play", "seats": seats, "seed": seed})
        assert status == 201
        state = game["events"][-1]["state"]
        if state["signals"][0]["position"] == position and state["phase"] == "signals" and state["turn"] == 0:
            return game, state
    raise AssertionError(f"no salió una mano con el humano en la posición {position}")


def specs_of(service):
    agents = route(service, "GET", "/api/agents")[1]["agents"]
    return {a["spec"].split("/")[-2]: a["spec"] for a in agents if a["kind"] == "ppo"}


@pytest.mark.parametrize(("position", "meaning"), [(0, "un ancho"), (3, "un tres")])
def test_hint_uses_the_place_you_have_in_the_round(service, position, meaning):
    spec = specs_of(service)["parejas_senas"]
    game, state = find_game(service, ["human", "heuristic", spec, "heuristic"], position)
    options = {o["token"]: o for o in state["legal"] if o["kind"] == "signal"}
    assert options[0]["meaning"] == meaning and options[0]["position"] == position
    language = game["seats"][2]["language"]
    assert [len(p["tokens"]) for p in language["positions"]] == [8, 8, 8, 8]
    assert game["seats"][0]["language"] == language


def test_signals_and_checks_use_the_place_of_whoever_made_them(service):
    spec = specs_of(service)["parejas_senas"]
    words = from_summary(json.loads((service.catalog.resolve(spec).path.parent / "senas" / "diccionario.json").read_text(encoding="utf-8")), "archivo")
    status, game = route(service, "POST", "/api/games", {"mode": "watch", "seats": [spec, "heuristic", spec, "heuristic"], "seed": 5})
    gid = game["id"]
    events = list(game["events"])
    seq = game["seq"]
    while not any(e["type"] == "hand_end" for e in events):
        status, step = route(service, "POST", f"/api/games/{gid}/advance", {"steps": 64, "seq": seq})
        assert status == 200
        events += step["events"]
        seq = step["seq"]
    mano = events[0]["state"]["mano"]
    signals = [e for e in events if e["type"] == "signal"]
    assert [e["position"] for e in signals] == [0, 1, 2, 3]
    assert all(e["position"] == (e["seat"] - mano) % 4 for e in signals)
    checks = next(e for e in events if e["type"] == "hand_end")["checks"]
    for seat in (0, 2):
        check = checks[str(seat)]
        assert check["position"] == (seat - mano) % 4
        assert check["label"] == words.label(check["token"], check["position"])


def test_old_dictionary_without_positions_still_plays(service):
    spec = specs_of(service)["viejo"]
    status, words = route(service, "GET", f"/api/dictionary?spec={spec}")
    assert status == 200 and words["positions"] == [] and words["contrast"] is None
    game, state = find_game(service, ["human", "heuristic", spec, "heuristic"], 3)
    options = {o["token"]: o["meaning"] for o in state["legal"] if o["kind"] == "signal"}
    assert options == {t["token"]: t["label"] for t in words["tokens"]}


def test_descriptions_take_their_numbers_from_the_measurements(runs):
    catalog = Catalog([runs], base=runs.parent)
    found = {info.spec.split(":")[0] + ":" + "/".join(info.spec.split("/")[-2:]): info for info in catalog.discover()}
    senas = found["ppo:parejas_senas/last.pt"]
    assert "77 de cada 100 partidos (entre 75 y 79)" in senas.description
    assert "«Cejas» quiere decir" in senas.description and "el mano" in senas.description and "el pie" in senas.description
    assert senas.details["win_vs_heuristic_ci95"] == [0.75, 0.7869]
    cfr = found["cfr:cfr/heads_up.npz"]
    assert cfr.details["win_vs_heuristic"] == 0.7685
    assert "5 millones de repartos" in cfr.description and "77 de cada 100 partidos (entre 75 y 79)" in cfr.description


def test_build_web_bundles_positions_and_measurements(runs, tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts" / "build_web.py"
    out = tmp_path / "docs"
    command = [sys.executable, str(script), "--runs", str(runs), "--names", "parejas_senas", "--cfr", str(runs / "cfr" / "heads_up.npz"), "--out", str(out)]
    proc = subprocess.run(command, capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr
    with zipfile.ZipFile(out / "py" / "truco.zip") as zf:
        names = set(zf.namelist())
        assert {"runs/cfr/heads_up_vs_heuristico.json", "runs/parejas_senas/vs_heuristico.json"} <= names
        bundled = json.loads(zf.read("runs/parejas_senas/senas/diccionario.json"))
    assert len(bundled["por_posicion"]["posiciones"][3]["diccionario"]) > 0


def handmade_summary() -> dict:
    tops = {
        0: {"ancho": 0.6, "siete bravo": 0.4},
        1: {"tres": 0.3, "dos": 0.25, "falso o 12": 0.2, "11 o 10": 0.15, "baja": 0.1},
        2: {"tres": 1.0},
    }
    envidos = {
        0: {"menos de 20": 0.3, "20 a 26": 0.3, "27 a 29": 0.25, "30 o más": 0.15},
        1: {"menos de 20": 0.6, "20 a 26": 0.4},
        2: {"30 o más": 1.0},
    }
    freq = {0: 0.3, 1: 0.685, 2: 0.015}
    entries = [
        {
            "seña": t,
            "frecuencia": freq[t],
            "p_carta_mas_alta": {name: tops[t].get(name, 0.0) for name in TOP_CARD_NAMES},
            "p_tramo_envido": {name: envidos[t].get(name, 0.0) for name in ENVIDO_NAMES},
        }
        for t in freq
    ]
    cond = np.zeros((8, len(FEATURE_NAMES)))
    cond[0, :4] = [0.32, 0.3, 0.2, 0.2]
    cond[2, FEATURE_NAMES.index("envido_30")] = 1.0
    return {"diccionario": entries, "p_rasgo_dada_seña": cond.tolist(), "p_rasgo_base": (cond.T @ np.array([freq.get(t, 0.0) for t in range(8)])).tolist()}


def test_demo_labels_follow_the_readme_rule():
    words = from_summary(handmade_summary(), "archivo")
    assert words.tokens[0].label == "un ancho o un siete bravo" and words.tokens[0].confidence == 1.0
    assert words.tokens[1].label == "ni ancho ni siete bravo" and words.tokens[1].confidence == 1.0
    assert words.tokens[2].label == RARE


def test_new_labels_are_checked_against_the_cards():
    rng = random.Random(0)
    combos = [sorted(rng.sample(range(N_CARDS), 3)) for _ in range(400)]
    for cards in combos:
        brava = top_card_bucket(cards) <= TOP_CARD_NAMES.index("siete bravo")
        assert concept_holds("un ancho o un siete bravo", cards) is brava
        assert concept_holds("ni ancho ni siete bravo", cards) is (not brava)
        assert concept_holds("menos de 27 de envido", cards) is (envido_bucket(cards) <= ENVIDO_NAMES.index("20 a 26"))
        assert concept_holds("menos de 20 de envido", cards) is (envido_bucket(cards) == 0)
