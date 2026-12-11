import importlib.util
import json
from pathlib import Path

import numpy as np

from agents.base import Agent
from truco import actions as A
from truco.rules import Rules

ROOT = Path(__file__).resolve().parents[1]


def _script(name):
    spec = importlib.util.spec_from_file_location(f"script_{name}", ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Charlatan(Agent):
    def act(self, hand, seat):
        if hand.signal_phase:
            from agents.signal_analysis import top_card_bucket

            posicion = (seat - hand.mano) % hand.n
            if posicion == 1:
                return A.signal_action(0)
            fuerte = top_card_bucket(hand.hands[seat]) <= 1
            if posicion == 3:
                clave = hand.signal_view[seat][(seat - 2) % hand.n]
                return A.signal_action(2 + int(fuerte != (clave == 0)))
            return A.signal_action(4 + int(fuerte))
        return hand.legal_actions()[0]


def test_posiciones_mide_cada_lugar_de_la_ronda(tmp_path):
    mod = _script("figura_posiciones")
    rules = Rules(num_players=4, signals=True)
    data = mod.recolectar(rules, Charlatan(), 300, 0, 1.0, None)
    resumen = mod.analizar(data, rules.signal_vocab)
    mano, segundo, tercero, pie = resumen["posiciones"]
    assert resumen["manos"] == 300
    assert segundo["bits_carta"] == 0.0
    assert mano["bits_carta"] > 0.3
    assert mano["gestos"][5]["significado"]["texto"] == "tiene un ancho o un siete bravo"
    assert mano["gestos"][5]["significado"]["p"] == 1.0
    assert "significado" not in mano["gestos"][0]
    assert pie["compañero_carta"] >= pie["rival_ve_solo_esta_carta"]
    assert set(pie["respuesta"]) == {"cejas"}
    assert "cejas" in pie["diccionario_segun_compañero"]
    assert resumen["bits_carta_por_posicion"] > 0.3
    salida = tmp_path / "posiciones.png"
    mod.graficar(resumen, salida, "prueba")
    assert salida.stat().st_size > 0


def test_posiciones_con_marcador_fijo():
    mod = _script("figura_posiciones")
    rules = Rules(num_players=4, signals=True)
    data = mod.recolectar(rules, Charlatan(), 40, 1, 1.0, (15, 15))
    assert len(data["tokens"]) == 160
    assert np.array_equal(data["posicion"][:4], np.arange(4))


def test_clave_del_compañero_esconde_la_seña_del_pie():
    mod = _script("figura_posiciones")
    n = 4000
    rng = np.random.default_rng(0)
    top = rng.integers(0, 7, size=(n, 4))
    env = rng.integers(0, 4, size=(n, 4))
    tok = np.zeros((n, 4), dtype=int)
    tok[:, 1] = rng.integers(0, 2, size=n)
    tok[:, 3] = 2 + ((top[:, 3] <= 1).astype(int) ^ tok[:, 1])
    data = {"tokens": tok.reshape(-1), "top": top.reshape(-1), "envido": env.reshape(-1), "posicion": np.tile(np.arange(4), n)}
    pie = mod.analizar(data)["posiciones"][3]
    assert pie["rival_ve_solo_esta_carta"] < 0.01
    assert pie["compañero_carta"] > 0.5
    assert abs(pie["rival_ve_las_dos_carta"] - pie["compañero_carta"]) < 0.01


def test_figuras_de_ablaciones_y_liga(tmp_path):
    mod = _script("figuras_readme")
    valores = {k: {"diff": 0.1 * i - 0.05, "ci95": [0.1 * i - 0.08, 0.1 * i - 0.02]} for i, (k, _) in enumerate(mod.ABLACIONES)}
    abl = tmp_path / "abl.json"
    abl.write_text(json.dumps({"valores": valores}), encoding="utf-8")
    mod.figura_ablaciones([str(abl), str(abl)], ["uno", "otro"], tmp_path / "abl.png", "prueba")
    assert (tmp_path / "abl.png").stat().st_size > 0
    liga = {
        "ancla": "heuristico",
        "ratings": [
            {"nombre": "parejas_senas@12000", "elo": 170.0, "elo_lo": 150.0, "elo_hi": 190.0},
            {"nombre": "heuristico", "elo": 0.0, "elo_lo": 0.0, "elo_hi": 0.0},
        ],
    }
    ruta = tmp_path / "liga.json"
    ruta.write_text(json.dumps(liga), encoding="utf-8")
    mod.figura_liga(str(ruta), tmp_path / "liga.png", "prueba", 3000, 12000)
    assert (tmp_path / "liga.png").stat().st_size > 0
    assert mod.nombre_liga("parejas_senas@12000", 3000, 12000) == "IA con señas · larga"
    assert mod.nombre_liga("parejas_espias@3000", 3000, 12000) == "IA con espías · corta"
    assert mod.nombre_liga("heuristico_mudo", 3000, 12000) == "Clásico sin señas"
    assert mod._coma(-0.3) == "0"
    assert mod._coma(-4.6) == "−5"


def test_figuras_de_diccionario_y_crossplay_en_castellano_llano(tmp_path):
    mod = _script("figuras_readme")
    base = [0.08, 0.08, 0.07, 0.07, 0.28, 0.25, 0.09, 0.02]
    cond = [[min(1.0, b * (1 + i % 3)) for b in base] for i in range(len(mod.GESTOS))]
    dic = tmp_path / "diccionario.json"
    dic.write_text(json.dumps({"p_rasgo_dada_seña": cond, "p_rasgo_base": base}), encoding="utf-8")
    mod.figura_diccionario(str(dic), tmp_path / "dic.png", "prueba")
    assert (tmp_path / "dic.png").stat().st_size > 0
    assert [mod._veces(x) for x in (-2, 0, 3)] == ["÷4", "lo normal", "×8"]
    corto = tmp_path / "corto.json"
    corto.write_text(json.dumps({"p_rasgo_dada_seña": cond[:3], "p_rasgo_base": base}), encoding="utf-8")
    try:
        mod.figura_diccionario(str(corto), tmp_path / "corto.png", "prueba")
    except ValueError as error:
        assert "8 gestos" in str(error)
    else:
        raise AssertionError("tendría que haber fallado")
    agregado = {k: {"p": 0.6, "ci95": [0.58, 0.62]} for k, _ in mod.CROSSPLAY}
    cruce = tmp_path / "crossplay.json"
    cruce.write_text(json.dumps({"rival": "heuristic", "agregado": agregado}), encoding="utf-8")
    mod.figura_crossplay(str(cruce), tmp_path / "cruce.png", "prueba")
    assert (tmp_path / "cruce.png").stat().st_size > 0
