import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ABLACIONES = (
    ("valor_escuchar_compañero", "Entender al compañero:\nsus señas le llegan mezcladas"),
    ("valor_neto_de_señalar", "Señalar:\nhace siempre el mismo gesto"),
    ("valor_de_todas_las_señas", "Todas las señas,\npropias y espiadas"),
    ("valor_espiar_rivales", "Espiar:\nnunca ve las señas rivales"),
    ("costo_rivales_mezclados", "Creerle a lo espiado:\nve las señas rivales cambiadas"),
)
NOMBRES_LIGA = {
    "parejas_senas": "IA con señas",
    "parejas_sin_senas": "IA sin señas",
    "parejas_espias": "IA con espías",
    "heuristico": "Jugador clásico",
    "heuristico_mudo": "Clásico sin señas",
    "random": "Jugador al azar",
    "duelo": "IA de mano a mano",
    "cfr_heads_up": "Bot de teoría de juegos",
}


def _coma(x: float, fmt: str = "{:.0f}") -> str:
    decimales = int(fmt.split(".")[1][0]) if "." in fmt else 0
    return fmt.format(round(x, decimales) + 0.0).replace(".", ",").replace("-", "−")


def nombre_liga(nombre: str, cortas: int, largas: int) -> str:
    base, _, paso = nombre.partition("@")
    texto = NOMBRES_LIGA.get(base, base)
    if paso.isdigit():
        vueltas = int(paso)
        if vueltas == largas:
            texto += " · larga"
        elif vueltas == cortas:
            texto += " · corta"
        else:
            texto += f" · {vueltas} vueltas"
    return texto


def figura_ablaciones(archivos: list[str], nombres: list[str], out: str | Path, titulo: str) -> None:
    from agents.plots import AXIS, INK_SECONDARY, _save, pyplot, series_color

    plt = pyplot()
    datos = [json.loads(Path(a).read_text(encoding="utf-8"))["valores"] for a in archivos]
    filas = np.arange(len(ABLACIONES))
    n = len(datos)
    banda = 0.8 / n
    fig, ax = plt.subplots(figsize=(8.6, 1.4 + 0.55 * len(ABLACIONES) * n))
    for i, (nombre, valores) in enumerate(zip(nombres, datos)):
        v = np.array([100 * valores[k]["diff"] for k, _ in ABLACIONES])
        lo = np.array([100 * valores[k]["ci95"][0] for k, _ in ABLACIONES])
        hi = np.array([100 * valores[k]["ci95"][1] for k, _ in ABLACIONES])
        y = filas + (i - (n - 1) / 2) * banda
        ax.barh(y, v, height=banda * 0.86, color=series_color(i), label=nombre, zorder=2)
        ax.errorbar(v, y, xerr=np.vstack([v - lo, hi - v]), fmt="none", ecolor=INK_SECONDARY, elinewidth=0.8, capsize=0, zorder=3)
        for valor, yy, a, b in zip(v, y, lo, hi):
            x = (b + 0.8) if valor >= 0 else (a - 0.8)
            lado = "left" if valor >= 0 else "right"
            ax.text(x, yy, f"{_coma(valor)} (entre {_coma(a)} y {_coma(b)})", va="center", ha=lado, fontsize=8, color=INK_SECONDARY)
    ax.axvline(0, color=AXIS, linewidth=1, zorder=1)
    ax.set_yticks(filas, [t for _, t in ABLACIONES])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    izq, der = ax.get_xlim()
    ax.set_xlim(min(izq, -2) - 8, der + 14)
    ax.set_xlabel("Partidos de cada 100 que pierde de más contra una copia sana de sí misma")
    if n > 1:
        ax.legend(loc="lower right")
    ax.set_title(titulo, loc="left")
    _save(fig, out)


def figura_liga(archivo: str, out: str | Path, titulo: str, cortas: int, largas: int) -> None:
    from agents.plots import plot_intervals

    liga = json.loads(Path(archivo).read_text(encoding="utf-8"))
    filas = liga["ratings"]
    plot_intervals(
        [nombre_liga(r["nombre"], cortas, largas) for r in filas],
        [r["elo"] for r in filas],
        [r["elo_lo"] for r in filas],
        [r["elo_hi"] for r in filas],
        out,
        titulo,
        "Puntaje Elo, con el jugador clásico en 0 (entre corchetes, el margen de error)",
        reference=0.0,
        highlight=[r["nombre"] == liga.get("ancla") for r in filas],
        fmt="{:+.0f}",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="figura", required=True)
    abl = sub.add_parser("ablaciones")
    abl.add_argument("--json", nargs="+", required=True)
    abl.add_argument("--nombres", nargs="+", required=True)
    abl.add_argument("--titulo", default="Cuánto pierde la IA si le rompemos una parte de las señas")
    abl.add_argument("--out", required=True)
    lig = sub.add_parser("liga")
    lig.add_argument("--json", required=True)
    lig.add_argument("--titulo", default="Tabla de posiciones de la liga en pareja")
    lig.add_argument("--cortas", type=int, default=3000)
    lig.add_argument("--largas", type=int, default=12000)
    lig.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.figura == "ablaciones":
        if len(args.json) != len(args.nombres):
            parser.error("hace falta un nombre por cada json")
        figura_ablaciones(args.json, args.nombres, args.out, args.titulo)
    else:
        figura_liga(args.json, args.out, args.titulo, args.cortas, args.largas)


if __name__ == "__main__":
    main()
