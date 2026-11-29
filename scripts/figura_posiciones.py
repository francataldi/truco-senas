import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents.signal_analysis import (
    ENVIDO_NAMES,
    POSITION_NAMES,
    TOP_CARD_NAMES,
    collect_signals,
    conditional_mutual_information,
    envido_bucket,
    guess_accuracy,
    mutual_information,
    top_card_bucket,
)
from truco import actions as A
from truco.engine import TrucoHand

GESTOS = ("cejas", "guiño", "boca a la derecha", "boca a la izquierda", "labio mordido", "lengua afuera", "ojos cerrados", "beso")
POSICIONES = ("mano", "segundo", "tercero", "pie")
ENUNCIADOS = (
    ("tiene un ancho", "carta", (0,)),
    ("tiene un siete bravo", "carta", (1,)),
    ("tiene un ancho o un siete bravo", "carta", (0, 1)),
    ("su mejor carta es un tres", "carta", (2,)),
    ("a lo sumo un dos", "carta", (3, 4, 5, 6)),
    ("ni ancho ni siete bravo", "carta", (2, 3, 4, 5, 6)),
    ("30 o más de envido", "envido", (3,)),
    ("27 o más de envido", "envido", (2, 3)),
    ("menos de 20 de envido", "envido", (0,)),
    ("menos de 27 de envido", "envido", (0, 1)),
)
USO_MINIMO = 0.02
PROB_MINIMA = 0.4
LIFT_MINIMO = 1.2


def recolectar(rules, agente, manos: int, semilla: int, prob_cero: float, marcador: tuple[int, int] | None) -> dict:
    if marcador is None:
        return collect_signals(rules, [agente] * rules.num_players, manos, seed=semilla, zero_score_prob=prob_cero)
    rng = random.Random(semilla)
    tokens, tops, envidos, posiciones = [], [], [], []
    for _ in range(manos):
        mano = TrucoHand(rules, rng=random.Random(rng.random()), scores=marcador, mano=rng.randrange(rules.num_players))
        while mano.signal_phase:
            asiento = mano.current_player
            accion = agente.act(mano, asiento)
            tokens.append(A.signal_token(accion))
            tops.append(top_card_bucket(mano.hands[asiento]))
            envidos.append(envido_bucket(mano.hands[asiento]))
            posiciones.append((asiento - mano.mano) % mano.n)
            mano.step(accion)
    return {"tokens": np.array(tokens), "top": np.array(tops), "envido": np.array(envidos), "posicion": np.array(posiciones)}


def _bits(x: float) -> float:
    return round(float(x), 4)


def _kl(p: float, q: float) -> float:
    total = 0.0
    for a, b in ((p, q), (1 - p, 1 - q)):
        if a > 0:
            total += a * np.log2(a / max(b, 1e-12))
    return float(total)


def significado(tops: np.ndarray, envidos: np.ndarray, base_tops: np.ndarray, base_envidos: np.ndarray) -> dict:
    mejor = None
    for texto, tipo, valores in ENUNCIADOS:
        datos, base = (tops, base_tops) if tipo == "carta" else (envidos, base_envidos)
        p = float(np.isin(datos, valores).mean())
        p_base = float(np.isin(base, valores).mean())
        lift = p / max(p_base, 1e-9)
        candidato = {"texto": texto, "p": round(p, 3), "p_base": round(p_base, 3), "lift": round(lift, 2), "bits": round(_kl(p, p_base), 4)}
        if p >= PROB_MINIMA and lift >= LIFT_MINIMO and (mejor is None or candidato["bits"] > mejor["bits"]):
            mejor = candidato
    return mejor or {"texto": "nada claro", "p": None, "p_base": None, "lift": None, "bits": None}


def describir(tok: np.ndarray, top: np.ndarray, env: np.ndarray, base_top: np.ndarray, base_env: np.ndarray, vocab: int) -> list[dict]:
    filas = []
    for g in range(vocab):
        sel = tok == g
        uso = float(sel.mean()) if len(tok) else 0.0
        fila = {"gesto": g, "nombre": GESTOS[g], "uso": round(uso, 4)}
        if uso >= USO_MINIMO:
            fila["carta"] = (np.bincount(top[sel], minlength=len(TOP_CARD_NAMES)) / sel.sum()).round(3).tolist()
            fila["envido"] = (np.bincount(env[sel], minlength=len(ENVIDO_NAMES)) / sel.sum()).round(3).tolist()
            fila["significado"] = significado(top[sel], env[sel], base_top, base_env)
        filas.append(fila)
    return filas


def analizar(data: dict, vocab: int = len(GESTOS)) -> dict:
    tokens, tops, envidos, posiciones = data["tokens"], data["top"], data["envido"], data["posicion"]
    n = int(posiciones.max()) + 1
    tok, top, env = tokens.reshape(-1, n), tops.reshape(-1, n), envidos.reshape(-1, n)
    filas = []
    for p in range(n):
        sin, con = guess_accuracy(tok[:, p], top[:, p])
        gestos = describir(tok[:, p], top[:, p], env[:, p], top[:, p], env[:, p], vocab)
        fila = {
            "posicion": p,
            "nombre": POSITION_NAMES[p] if n == 4 else str(p),
            "bits_carta": _bits(mutual_information(tok[:, p], top[:, p])),
            "bits_envido": _bits(mutual_information(tok[:, p], env[:, p])),
            "acierto_carta": {"sin_seña": round(sin, 4), "con_seña": round(con, 4)},
            "carta_base": (np.bincount(top[:, p], minlength=len(TOP_CARD_NAMES)) / len(top)).round(3).tolist(),
            "envido_base": (np.bincount(env[:, p], minlength=len(ENVIDO_NAMES)) / len(env)).round(3).tolist(),
            "gestos": gestos,
        }
        if n == 4 and p >= 2:
            compa = tok[:, p - 2]
            usados = [g for g in range(vocab) if (compa == g).mean() >= USO_MINIMO]
            fila["bits_con_seña_del_compañero"] = _bits(mutual_information(tok[:, p], compa))
            fila["respuesta"] = {
                GESTOS[g]: (np.bincount(tok[compa == g, p], minlength=vocab) / max((compa == g).sum(), 1)).round(3).tolist() for g in usados
            }
            fila["diccionario_segun_compañero"] = {
                GESTOS[g]: describir(tok[compa == g, p], top[compa == g, p], env[compa == g, p], top[:, p], env[:, p], vocab) for g in usados
            }
            for nombre, h in (("carta", top[:, p]), ("envido", env[:, p])):
                solo = mutual_information(tok[:, p], h)
                par = mutual_information(tok[:, p] * vocab + compa, h)
                fila[f"rival_ve_solo_esta_{nombre}"] = _bits(solo)
                fila[f"rival_ve_las_dos_{nombre}"] = _bits(par)
                fila[f"compañero_{nombre}"] = _bits(conditional_mutual_information(tok[:, p], h, compa))
        filas.append(fila)
    return {
        "manos": int(len(tok)),
        "bits_carta_juntando": _bits(mutual_information(tokens, tops)),
        "bits_carta_por_posicion": _bits(conditional_mutual_information(tokens, tops, posiciones)),
        "bits_envido_juntando": _bits(mutual_information(tokens, envidos)),
        "bits_envido_por_posicion": _bits(conditional_mutual_information(tokens, envidos, posiciones)),
        "acierto_carta_juntando": dict(zip(("sin_seña", "con_seña"), (round(v, 4) for v in guess_accuracy(tokens, tops)))),
        "acierto_carta_por_posicion": round(float(np.mean([f["acierto_carta"]["con_seña"] for f in filas])), 4),
        "tramos_envido": list(ENVIDO_NAMES),
        "cartas": list(TOP_CARD_NAMES),
        "posiciones": filas,
    }


def _pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def graficar(resumen: dict, path: str | Path, titulo: str) -> None:
    from agents.plots import BLUE, INK, INK_SECONDARY, MUTED, SURFACE, _save, pyplot

    plt = pyplot()
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("uso", [SURFACE, BLUE])
    filas = resumen["posiciones"]
    n = len(filas)
    uso = np.array([[f["gestos"][g]["uso"] for f in filas] for g in range(len(GESTOS))])
    fig, ax = plt.subplots(figsize=(2.55 * n + 1.6, 6.2))
    ax.imshow(uso, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for g in range(len(GESTOS)):
        for p, f in enumerate(filas):
            gesto = f["gestos"][g]
            if gesto["uso"] < USO_MINIMO:
                ax.text(p, g, "no la usa", ha="center", va="center", fontsize=8, color=MUTED)
                continue
            color = "#ffffff" if gesto["uso"] > 0.55 else INK
            s = gesto["significado"]
            arriba = s["texto"] if s["p"] is None else f"{s['texto']} ({_pct(s['p'])})"
            ax.text(p, g - 0.12, arriba, ha="center", va="center", fontsize=8, color=color, wrap=True)
            abajo = color if color != INK else INK_SECONDARY
            ax.text(p, g + 0.24, f"la hace el {_pct(gesto['uso'])} de las veces", ha="center", va="center", fontsize=7, color=abajo)
    etiquetas = []
    for p, f in enumerate(filas):
        quien = POSICIONES[p] if n == 4 else str(p)
        extra = "\nhabla después de su compañero" if n == 4 and p >= 2 else "\nhabla antes que su compañero"
        texto = f"{p + 1}º · {quien}{extra}\n{f['bits_carta']:.2f} bits sobre su mejor carta"
        if "bits_con_seña_del_compañero" in f:
            texto += f"\nsu seña comparte {f['bits_con_seña_del_compañero']:.2f} bits\ncon la de su compañero"
        etiquetas.append(texto.replace(".", ","))
    ax.set_xticks(range(n), etiquetas, fontsize=8)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(GESTOS)), GESTOS, fontsize=9)
    ax.grid(False)
    ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(GESTOS), 1), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="both", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(titulo, loc="left", pad=12)
    carta = np.mean([f["carta_base"] for f in filas], axis=0)
    envido = np.mean([f["envido_base"] for f in filas], axis=0)
    base = (
        f"Sin mirar la seña: tiene un ancho el {_pct(carta[0])} de las veces, un siete bravo el {_pct(carta[1])}, "
        f"su mejor carta es un tres el {_pct(carta[2])}, a lo sumo un dos el {_pct(carta[3:].sum())}; "
        f"27 o más de envido el {_pct(envido[2:].sum())}, 30 o más el {_pct(envido[3])}, menos de 20 el {_pct(envido[0])}."
    )
    nota = "Entre paréntesis: qué tan seguido es cierto cuando hace ese gesto. Color: qué tan seguido usa ese gesto en ese lugar de la ronda."
    fig.text(0.01, 0.035, nota, fontsize=7, color=INK_SECONDARY)
    fig.text(0.01, 0.01, base, fontsize=7, color=INK_SECONDARY)
    _save(fig, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--manos", type=int, default=20_000)
    parser.add_argument("--semilla", type=int, default=0)
    parser.add_argument("--zero-score-prob", type=float, default=1.0)
    parser.add_argument("--marcador", type=int, nargs=2, default=None)
    parser.add_argument("--titulo", default="Qué quiere decir cada gesto según quién lo hace")
    parser.add_argument("--json", required=True)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    if args.checkpoint is None:
        if not (args.out and Path(args.json).exists()):
            parser.error("sin --checkpoint hace falta un --json ya medido y un --out para graficarlo")
        graficar(json.loads(Path(args.json).read_text(encoding="utf-8")), args.out, args.titulo)
        return
    from agents.base import limit_threads
    from agents.ppo.agent import PPOAgent
    from agents.ppo.net import load_checkpoint

    net, rules, _ = load_checkpoint(args.checkpoint)
    agente = PPOAgent(net, seed=args.semilla)
    limit_threads()
    marcador = tuple(args.marcador) if args.marcador else None
    data = recolectar(rules, agente, args.manos, args.semilla, args.zero_score_prob, marcador)
    resumen = analizar(data, rules.signal_vocab)
    resumen.update({"checkpoint": args.checkpoint, "semilla": args.semilla, "prob_marcador_0_0": args.zero_score_prob, "marcador": marcador})
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.out:
        graficar(resumen, args.out, args.titulo)
    print(json.dumps({k: v for k, v in resumen.items() if k != "posiciones"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
