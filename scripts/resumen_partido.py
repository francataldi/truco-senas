import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents.stats import difference_summary

MODOS = {
    "parejas": ("IA con señas", "parejas_partido", "parejas_puntos"),
    "duelo": ("IA de mano a mano", "duelo_partido", "duelo_puntos"),
}
DECISIONES = {
    "rechaza_truco": "no quiere el truco",
    "rechaza_envido": "no quiere el envido",
    "mazo_por_turno": "se va al mazo, por turno",
    "gana_el_partido": "gana el partido contra la original",
}
AVISO = (
    "Cada condición es una sola corrida con una sola semilla, así que una diferencia entre la entrenada por partido "
    "y su control mezcla el efecto de la recompensa con el azar del entrenamiento. Los intervalos miden solo el azar "
    "de los partidos jugados."
)


def _read(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%".replace(".", ",")


def _signed(x: float, digits: int) -> str:
    return f"{x:+.{digits}f}".replace(".", ",").replace("-", "−")


def _miles(n: int) -> str:
    return f"{n:,}".replace(",", ".")


def _rate(p: float, ci: list[float]) -> str:
    return f"{_pct(p)} (entre {_pct(ci[0])} y {_pct(ci[1])})"


def _pp(entry: dict) -> str:
    lo, hi = entry["ci95"]
    return f"{_signed(100 * entry['diff'], 1)} puntos porcentuales (entre {_signed(100 * lo, 1)} y {_signed(100 * hi, 1)})"


def _wins(result: dict) -> tuple[float, int]:
    return result["gana_a"] * result["partidos"], result["partidos"]


def head_to_head(base: Path, mode: str) -> list[str]:
    name = MODOS[mode][0]
    result = _read(base / f"{mode}_partido_vs_control.json")
    if result is None:
        return [f"- {name}: sin correr todavía."]
    by_hand = result["diferencia_por_mano"]
    lo, hi = by_hand["ci95"]
    return [
        f"- {name}: la entrenada por partido le gana a su control por puntos el {_rate(result['gana_a'], result['gana_a_ci95'])} "
        f"de {_miles(result['partidos'])} partidos"
        + (" duplicados" if result.get("duplicado") else "")
        + f". Por mano le saca {_signed(by_hand['diff'], 2)} puntos (entre {_signed(lo, 2)} y {_signed(hi, 2)})."
    ]


def against_classic(base: Path) -> list[str]:
    lines = ["| Bot | Entrenada por partido | Control por puntos | Diferencia |", "|---|---|---|---|"]
    for name, match_run, points_run in MODOS.values():
        match_result = _read(base / match_run / "vs_clasico.json")
        points_result = _read(base / points_run / "vs_clasico.json")
        cells = [name]
        for result in (match_result, points_result):
            cells.append("sin correr todavía" if result is None else _rate(result["gana_a"], result["gana_a_ci95"]))
        if match_result and points_result:
            cells.append(_pp(difference_summary(*_wins(match_result), *_wins(points_result))))
        else:
            cells.append("-")
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def endgames(base: Path, mode: str) -> list[str]:
    name, match_run, points_run = MODOS[mode]
    match_result = _read(base / match_run / "finales_vs_original.json")
    points_result = _read(base / points_run / "finales_vs_original.json")
    if match_result is None or points_result is None:
        return [f"{name}: sin correr todavía."]
    points_rows = {row["marcador"]: row for row in points_result["marcadores"]}
    lines = [
        f"{name}, contra la original, en la primera mano desde cada marcador:",
        "",
        "| Marcador · qué hace el equipo que mira | Entrenada por partido | Control por puntos | Diferencia |",
        "|---|---|---|---|",
    ]
    for row in match_result["marcadores"]:
        other = points_rows.get(row["marcador"])
        if other is None:
            continue
        for key, label in DECISIONES.items():
            a, b = row[key], other[key]
            if not a["n"] or not b["n"]:
                continue
            cells = [
                f"{row['propios']} a {row['rival']} · {label}",
                _rate(a["p"], a["ci95"]),
                _rate(b["p"], b["ci95"]),
                _pp(difference_summary(a["k"], a["n"], b["k"], b["n"])),
            ]
            lines.append("| " + " | ".join(cells) + " |")
    return lines


def summary(base: Path) -> str:
    parts = ["## Recompensa por partido contra recompensa por puntos", "", AVISO, "", "### Una contra la otra", ""]
    for mode in MODOS:
        parts += head_to_head(base, mode)
    parts += ["", "### Contra el jugador clásico", "", *against_classic(base), ""]
    parts += [
        "Las dos se miden con los mismos repartos, así que el intervalo de la diferencia, que las trata como muestras "
        "independientes, queda algo más ancho de lo necesario.",
        "",
        "### Finales de partido",
        "",
    ]
    for mode in MODOS:
        parts += [*endgames(base, mode), ""]
    return "\n".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="runs_experimentos/partido")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    base = Path(args.base)
    text = summary(base)
    out = Path(args.out) if args.out else base / "resumen.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
