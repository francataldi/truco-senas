import json
import subprocess
import sys
from pathlib import Path

from agents.stats import proportion_summary

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "resumen_partido.py"


def _write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _compare(rate: float, lo: float, hi: float) -> dict:
    return {
        "partidos": 2000,
        "duplicado": True,
        "gana_a": rate,
        "gana_a_ci95": [lo, hi],
        "diferencia_por_mano": {"diff": 0.05, "ci95": [-0.01, 0.11]},
    }


def _endgames(refuse: int) -> dict:
    row = {
        "marcador": "29-29",
        "propios": 29,
        "rival": 29,
        "rechaza_truco": proportion_summary(refuse, 1000),
        "rechaza_envido": proportion_summary(100, 1000),
        "mazo_por_turno": proportion_summary(0, 0),
        "gana_el_partido": proportion_summary(500, 1000),
    }
    return {"marcadores": [row]}


def _run(base: Path) -> str:
    out = base / "resumen.md"
    cmd = [sys.executable, str(SCRIPT), "--base", str(base), "--out", str(out)]
    done = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", cwd=ROOT, timeout=120)
    assert done.returncode == 0, done.stderr
    return out.read_text(encoding="utf-8")


def test_match_reward_summary_says_what_has_not_run_yet(tmp_path):
    text = _run(tmp_path)
    assert "IA con señas: sin correr todavía." in text
    assert "IA de mano a mano: sin correr todavía." in text
    assert "una sola semilla" in text


def test_match_reward_summary_writes_rates_and_differences_in_plain_spanish(tmp_path):
    _write(tmp_path / "parejas_partido_vs_control.json", _compare(0.531, 0.509, 0.553))
    _write(tmp_path / "parejas_partido" / "vs_clasico.json", _compare(0.8, 0.78, 0.82))
    _write(tmp_path / "parejas_puntos" / "vs_clasico.json", _compare(0.75, 0.73, 0.77))
    _write(tmp_path / "parejas_partido" / "finales_vs_original.json", _endgames(100))
    _write(tmp_path / "parejas_puntos" / "finales_vs_original.json", _endgames(6))
    text = _run(tmp_path)
    assert "le gana a su control por puntos el 53,1% (entre 50,9% y 55,3%) de 2.000 partidos duplicados" in text
    assert "le saca +0,05 puntos (entre −0,01 y +0,11)" in text
    assert "| IA con señas | 80,0% (entre 78,0% y 82,0%) | 75,0% (entre 73,0% y 77,0%) | +5,0 puntos porcentuales (entre" in text
    assert "| IA de mano a mano | sin correr todavía | sin correr todavía | - |" in text
    assert "| 29 a 29 · no quiere el truco | 10,0% (entre" in text and "| +9,4 puntos porcentuales (entre" in text
    assert "se va al mazo" not in text
    assert "." not in text.split("80,0%")[1].split("|")[0]
