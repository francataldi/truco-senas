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
GESTOS = ("cejas", "guiño", "boca a la derecha", "boca a la izquierda", "labio mordido", "lengua afuera", "ojos cerrados", "beso")
RASGOS = (
    "ancho\nde espada",
    "ancho\nde basto",
    "siete\nde espada",
    "siete\nde oro",
    "algún\ntres",
    "27 o más\nde envido",
    "30 o más\nde envido",
    "dos de las\ncuatro bravas",
)
CROSSPLAY = (
    ("self_play", "Con su compañero de siempre"),
    ("cross_play", "Con un compañero de otra pareja"),
    ("self_play_mezclado", "Con su compañero de siempre,\npero sus señas mezcladas al azar"),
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


def figura_crossplay(archivo: str, out: str | Path, titulo: str) -> None:
    from agents.plots import plot_intervals

    datos = json.loads(Path(archivo).read_text(encoding="utf-8"))
    agregado = datos["agregado"]
    rival = "al jugador clásico" if datos.get("rival", "heuristic") == "heuristic" else f"a {datos['rival']}"
    filas = [(agregado[k], texto) for k, texto in CROSSPLAY if agregado.get(k)]
    plot_intervals(
        [texto for _, texto in filas],
        [100 * f["p"] for f, _ in filas],
        [100 * f["ci95"][0] for f, _ in filas],
        [100 * f["ci95"][1] for f, _ in filas],
        out,
        titulo,
        f"Partidos de cada 100 que le gana {rival} (entre corchetes, el margen de error)",
        reference=50.0,
        fmt="{:.0f}",
    )


def _veces(x: float) -> str:
    if x == 0:
        return "lo normal"
    return f"×{2 ** x:.0f}" if x > 0 else f"÷{2 ** -x:.0f}"


def figura_diccionario(archivo: str, out: str | Path, titulo: str) -> None:
    from agents.plots import INK, _save, diverging_cmap, pyplot

    plt = pyplot()
    datos = json.loads(Path(archivo).read_text(encoding="utf-8"))
    cond = np.array(datos["p_rasgo_dada_seña"])
    base = np.array(datos["p_rasgo_base"])
    if cond.shape != (len(GESTOS), len(RASGOS)):
        raise ValueError(f"se esperaban {len(GESTOS)} gestos y {len(RASGOS)} rasgos, llegó {cond.shape}")
    escala = np.log2(np.maximum(cond, 1e-3) / np.maximum(base, 1e-9))
    fig, ax = plt.subplots(figsize=(11.5, 6))
    im = ax.imshow(escala, cmap=diverging_cmap(), vmin=-3, vmax=3, aspect="auto")
    ax.set_xticks(range(len(RASGOS)), [f"{r}\n(normal: {_coma(100 * b)}%)" for r, b in zip(RASGOS, base)], fontsize=8)
    ax.set_yticks(range(len(GESTOS)), GESTOS)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i in range(cond.shape[0]):
        for j in range(cond.shape[1]):
            color = "#ffffff" if abs(escala[i, j]) > 1.8 else INK
            ax.text(j, i, f"{_coma(100 * cond[i, j])}%", ha="center", va="center", fontsize=8, color=color)
    marcas = [-3, -2, -1, 0, 1, 2, 3]
    barra = fig.colorbar(im, ax=ax, ticks=marcas)
    barra.ax.set_yticklabels([_veces(m) for m in marcas])
    barra.set_label("Cuántas veces más (×) o menos (÷) seguido que lo normal")
    barra.outline.set_visible(False)
    ax.set_title(f"{titulo}\nCada casilla: de las manos en que hizo ese gesto, en qué porcentaje tenía ese rasgo", loc="left")
    _save(fig, out)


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
    dic = sub.add_parser("diccionario")
    dic.add_argument("--json", required=True)
    dic.add_argument("--titulo", default="Qué anuncia cada gesto")
    dic.add_argument("--out", required=True)
    cro = sub.add_parser("crossplay")
    cro.add_argument("--json", required=True)
    cro.add_argument("--titulo", default="¿Se entienden con un compañero de otra pareja?")
    cro.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.figura == "ablaciones":
        if len(args.json) != len(args.nombres):
            parser.error("hace falta un nombre por cada json")
        figura_ablaciones(args.json, args.nombres, args.out, args.titulo)
    elif args.figura == "liga":
        figura_liga(args.json, args.out, args.titulo, args.cortas, args.largas)
    elif args.figura == "crossplay":
        figura_crossplay(args.json, args.out, args.titulo)
    else:
        figura_diccionario(args.json, args.out, args.titulo)


if __name__ == "__main__":
    main()
