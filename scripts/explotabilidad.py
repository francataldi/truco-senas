import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents.stats import wilson_interval
from truco.rules import Rules

NOMBRES = {
    "senas": "IA con señas",
    "espias": "IA con espías",
    "sin_senas": "IA sin señas",
    "duelo": "IA de mano a mano",
    "teoria_de_juegos": "Bot de teoría de juegos",
    "clasico": "Jugador clásico",
}
VENTANA = 5


def _key(run: Path) -> str:
    return run.name.removeprefix("explotador_")


def _spec(spec: str) -> str:
    return (spec or "").replace("\\", "/")


def read_curve(run: Path) -> list[dict]:
    path = run / "eval.jsonl"
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        ev = json.loads(line)
        if "vs_fixed" in ev:
            fixed = ev["vs_fixed"]
            rows.append({"iteracion": ev["iteration"], "tasa": fixed["win_rate"], "ci95": fixed["ci95"], "partidos": fixed["matches"]})
    return rows


def read_measure(path: Path, config: dict) -> dict | None:
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if "gana_a" in data:
        rate, matches = data["gana_a"], data["partidos"]
        diff = data.get("diferencia_por_mano")
    else:
        rate, matches = data["win_rate"], data["matches"]
        diff = {"diff": data.get("point_diff_per_hand"), "ci95": data.get("point_diff_ci95")}
    lo, hi = wilson_interval(round(rate * matches), matches)
    return {
        "tasa": rate,
        "ci95": [round(lo, 4), round(hi, 4)],
        "partidos": matches,
        "duplicado": bool(data.get("duplicado")),
        "diferencia_por_mano": diff,
        "reglas_coinciden": Rules.from_dict(data["rules"]) == Rules.from_dict(config["rules"]),
        "rival_coincide": _spec(data.get("b")) == _spec(config.get("fixed_opponent")),
    }


def summarize_run(run: Path, measure: str) -> dict:
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    curve = read_curve(run)
    iterations = int(config["iterations"])
    return {
        "clave": _key(run),
        "rival": NOMBRES.get(_key(run), _key(run)),
        "spec_rival": _spec(config.get("fixed_opponent")),
        "carpeta": run.as_posix(),
        "iteraciones": iterations,
        "terminado": (run / f"iter_{iterations:06d}.pt").exists(),
        "curva": curve,
        "final": read_measure(run / measure, config),
    }


def gather(runs: list[Path], measure: str) -> dict:
    order = list(NOMBRES)
    found = [r for r in runs if (r / "config.json").exists()]
    found.sort(key=lambda r: (order.index(_key(r)) if _key(r) in order else len(order), r.name))
    return {"medicion": measure, "explotadores": [summarize_run(r, measure) for r in found]}


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%".replace(".", ",")


def table(summary: dict) -> str:
    lines = ["| Rival | Gana el explotador | Partidos | Iteraciones |", "|---|---|---|---|"]
    for row in summary["explotadores"]:
        final = row["final"]
        if final is None:
            rate, matches = "sin medir", "-"
        else:
            lo, hi = final["ci95"]
            rate = f"{_pct(final['tasa'])} (entre {_pct(lo)} y {_pct(hi)})"
            matches = str(final["partidos"])
            if not (final["reglas_coinciden"] and final["rival_coincide"]):
                rate += " (otras reglas o rival)"
        done = row["curva"][-1]["iteracion"] if row["curva"] else 0
        lines.append(f"| {row['rival']} | {rate} | {matches} | {done} de {row['iteraciones']} |")
    return "\n".join(lines)


def _smooth(y: np.ndarray, window: int) -> np.ndarray:
    if len(y) < window:
        return y
    kernel = np.ones(window) / window
    head = np.array([y[: i + 1].mean() for i in range(window - 1)])
    return np.concatenate([head, np.convolve(y, kernel, mode="valid")])


def plot(summary: dict, path: Path) -> None:
    from agents.plots import BLUE, INK_SECONDARY, MUTED, SURFACE, _save, pyplot, series_color

    plt = pyplot()
    rows = summary["explotadores"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 4.4), gridspec_kw={"width_ratios": [1.25, 1]})
    left.axhline(50, color=MUTED, linewidth=0.8)
    for i, row in enumerate(rows):
        if not row["curva"]:
            continue
        x = np.array([c["iteracion"] for c in row["curva"]], dtype=float)
        y = _smooth(np.array([c["tasa"] for c in row["curva"]], dtype=float), VENTANA)
        left.plot(x, 100 * y, color=series_color(i), label=row["rival"], marker="o" if len(x) == 1 else None)
    left.set_ylim(0, 100)
    left.set_title("Mientras entrena (media de 5 evaluaciones)", loc="left")
    left.set_xlabel("Iteraciones de entrenamiento del explotador")
    left.set_ylabel("Partidos que gana contra su rival (%)")
    if any(row["curva"] for row in rows):
        left.legend(loc="lower right")
    measured = [row for row in rows if row["final"] is not None]
    y = np.arange(len(measured))[::-1]
    right.axvline(50, color=MUTED, linewidth=0.8)
    for yi, row in zip(y, measured):
        final = row["final"]
        lo, hi = 100 * final["ci95"][0], 100 * final["ci95"][1]
        right.plot([lo, hi], [yi, yi], color=BLUE, linewidth=1.8)
        right.plot([100 * final["tasa"]], [yi], "o", color=BLUE, markersize=6, markeredgecolor=SURFACE, markeredgewidth=1.5)
        right.annotate(_pct(final["tasa"]), (hi, yi), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8, color=INK_SECONDARY)
    right.set_yticks(y, [row["rival"] for row in measured])
    right.grid(axis="y", visible=False)
    right.set_xlim(0, 105)
    right.set_ylim(-0.6, max(len(measured), 1) - 0.4)
    right.annotate("50% = parejo", (50, max(len(measured), 1) - 0.4), xytext=(4, -10), textcoords="offset points", fontsize=8, color=MUTED)
    right.set_title("Al terminar (partidos duplicados, intervalo del 95%)", loc="left")
    right.set_xlabel("Partidos que gana el explotador (%)")
    if not measured:
        right.text(0.5, 0.5, "Todavía no hay mediciones finales", transform=right.transAxes, ha="center", va="center", color=INK_SECONDARY)
        right.set_yticks([])
    fig.suptitle("Cuánto le saca a cada rival congelado una red entrenada solo para ganarle", x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    _save(fig, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", default=None)
    parser.add_argument("--base", default="runs_experimentos")
    parser.add_argument("--medicion", default="vs_rival.json")
    parser.add_argument("--out", default="runs_experimentos/explotabilidad")
    args = parser.parse_args()
    runs = [Path(r) for r in args.runs] if args.runs else sorted(Path(args.base).glob("explotador_*"))
    summary = gather(runs, args.medicion)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "explotabilidad.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    plot(summary, out / "explotabilidad.png")
    print(table(summary))


if __name__ == "__main__":
    main()
