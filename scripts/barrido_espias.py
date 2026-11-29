import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents.stats import wilson_interval

POSICIONES = ("mano", "segundo", "tercero", "pie")
METRICAS = (
    "bits_mejor_carta",
    "bits_envido",
    "bits_mejor_carta_juntando_posiciones",
    "bits_envido_juntando_posiciones",
    "bits_con_seña_del_compañero",
    "tasa_vs_clasico",
)


def finished_runs(base: Path) -> list[Path]:
    runs = []
    for config in sorted(base.rglob("config.json")):
        run = config.parent
        iterations = int(json.loads(config.read_text(encoding="utf-8"))["iterations"])
        if (run / f"iter_{iterations:06d}.pt").exists() and (run / "last.pt").exists():
            runs.append(run)
    return runs


def analyze_run(task: dict) -> dict:
    import torch

    from agents.arena import head_to_head
    from agents.heuristic import HeuristicAgent
    from agents.ppo.agent import PPOAgent
    from agents.ppo.net import load_checkpoint
    from agents.signal_analysis import collect_signals, summarize

    torch.set_num_threads(1)
    net, rules, extra = load_checkpoint(task["checkpoint"])
    agent = PPOAgent(net, seed=task["seed"])
    data = collect_signals(rules, [agent] * rules.num_players, task["hands"], seed=task["seed"])
    summary = summarize(data, rules.signal_vocab, bootstrap=0)
    positions = summary["por_posicion"]
    rows = positions["posiciones"]
    partner = [rows[p]["mi_con_seña_del_compañero_bits"] for p in (2, 3)]
    stats = head_to_head(rules, [agent], [HeuristicAgent(seed=task["seed"] + 1)], task["matches"], seed=task["seed"] + 2, duplicate=True)
    return {
        "corrida": task["run"],
        "iteracion": int(extra.get("iteration", 0)),
        "reglas": rules.to_dict(),
        "spy_prob": rules.spy_prob,
        "simultaneas": rules.simultaneous_signals,
        "manos_analizadas": task["hands"],
        "bits_mejor_carta": positions["mi_carta_mas_alta_dada_posicion_bits"],
        "bits_envido": positions["mi_envido_dada_posicion_bits"],
        "bits_mejor_carta_juntando_posiciones": summary["mi_carta_mas_alta_bits"],
        "bits_envido_juntando_posiciones": positions["mi_envido_bits"],
        "bits_con_seña_del_compañero": float(np.mean(partner)),
        "por_posicion": {
            row["nombre"]: {
                "bits_mejor_carta": row["mi_carta_mas_alta_bits"],
                "bits_envido": row["mi_envido_bits"],
                **({"bits_con_seña_del_compañero": row["mi_con_seña_del_compañero_bits"]} if "mi_con_seña_del_compañero_bits" in row else {}),
            }
            for row in rows
        },
        "vs_clasico": {"partidos": stats.matches, "ganados": stats.wins_a, **stats.to_dict()},
        "tasa_vs_clasico": stats.win_rate,
    }


def _cache_path(out: Path, base: Path, run: Path) -> Path:
    return out / "corridas" / (run.relative_to(base).as_posix().replace("/", "__") + ".json")


def analyze(base: Path, out: Path, hands: int, matches: int, seed: int, workers: int) -> list[dict]:
    import torch

    results, tasks = [], []
    for run in finished_runs(base):
        cache = _cache_path(out, base, run)
        iteration = int(torch.load(run / "last.pt", map_location="cpu", weights_only=True)["extra"].get("iteration", 0))
        if cache.exists():
            cached = json.loads(cache.read_text(encoding="utf-8"))
            if cached.get("iteracion") == iteration and cached.get("manos_analizadas") == hands and cached["vs_clasico"]["partidos"] == matches:
                results.append(cached)
                continue
        name = run.relative_to(base).as_posix()
        tasks.append({"run": name, "checkpoint": str(run / "last.pt"), "hands": hands, "matches": matches, "seed": seed, "cache": str(cache)})
    if tasks:
        print(f"analizando {len(tasks)} corridas; {len(results)} ya estaban", flush=True)
    if workers > 1 and len(tasks) > 1:
        with mp.get_context("spawn").Pool(min(workers, len(tasks))) as pool:
            fresh = pool.map(analyze_run, tasks)
    else:
        fresh = [analyze_run(t) for t in tasks]
    for task, result in zip(tasks, fresh):
        cache = Path(task["cache"])
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        results.append(result)
    return sorted(results, key=lambda r: r["corrida"])


def _spread(values: list[float]) -> dict:
    v = np.asarray(values, dtype=np.float64)
    return {
        "media": round(float(v.mean()), 4),
        "desvio": round(float(v.std(ddof=1)), 4) if len(v) > 1 else 0.0,
        "min": round(float(v.min()), 4),
        "max": round(float(v.max()), 4),
        "valores": [round(float(x), 4) for x in v],
    }


def aggregate(results: list[dict]) -> list[dict]:
    groups: dict[tuple[float, bool], list[dict]] = {}
    for r in results:
        groups.setdefault((float(r["spy_prob"]), bool(r["simultaneas"])), []).append(r)
    out = []
    for (spy, simultaneous), rows in sorted(groups.items()):
        wins = sum(r["vs_clasico"]["ganados"] for r in rows)
        matches = sum(r["vs_clasico"]["partidos"] for r in rows)
        lo, hi = wilson_interval(wins, matches)
        pooled = {"partidos": matches, "tasa": round(wins / matches, 4) if matches else 0.0, "ci95": [round(lo, 4), round(hi, 4)]}
        out.append(
            {
                "spy_prob": spy,
                "simultaneas": simultaneous,
                "semillas": len(rows),
                "corridas": [r["corrida"] for r in rows],
                **{m: _spread([r[m] for r in rows]) for m in METRICAS},
                "por_posicion": {
                    p: {k: _spread([r["por_posicion"][p][k] for r in rows]) for k in rows[0]["por_posicion"][p]} for p in rows[0]["por_posicion"]
                },
                "vs_clasico_juntando_semillas": pooled,
            }
        )
    return out


def _find(groups: list[dict], spy: float, simultaneous: bool) -> dict | None:
    for g in groups:
        if abs(g["spy_prob"] - spy) < 1e-9 and g["simultaneas"] == simultaneous:
            return g
    return None


def _pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def plot_sweep(groups: list[dict], path: Path) -> None:
    from agents.plots import INK_SECONDARY, SURFACE, _save, pyplot, series_color

    plt = pyplot()
    seq = [g for g in groups if not g["simultaneas"]]
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    for i, (metric, label) in enumerate((("bits_mejor_carta", "Sobre la mejor carta"), ("bits_envido", "Sobre el envido"))):
        color = series_color(i)
        x = np.array([100 * g["spy_prob"] for g in seq])
        mean = np.array([g[metric]["media"] for g in seq])
        lo = np.array([g[metric]["min"] for g in seq])
        hi = np.array([g[metric]["max"] for g in seq])
        if len(x):
            ax.fill_between(x, lo, hi, color=color, alpha=0.14, linewidth=0)
            for g in seq:
                ax.plot([100 * g["spy_prob"]] * len(g[metric]["valores"]), g[metric]["valores"], ".", color=color, alpha=0.5, markersize=5)
            ax.plot(x, mean, "-o", color=color, label=label, markersize=5, markeredgecolor=SURFACE, markeredgewidth=1.2)
    ax.set_xlabel("Probabilidad de que los rivales vean cada gesto (%)")
    ax.set_ylabel("Información que pasa la seña (bits)")
    ax.set_ylim(bottom=0)
    ax.set_title("Cuánto dicen las señas según cuánto espían los rivales", loc="left")
    note = "Línea: media de las semillas · franja: de la semilla que menos a la que más · puntos: cada semilla"
    ax.text(0.0, -0.2, note, transform=ax.transAxes, fontsize=8, color=INK_SECONDARY)
    if seq:
        ax.legend(loc="best")
        ax.set_xticks(x, [_pct(g["spy_prob"]) for g in seq])
    else:
        ax.text(0.5, 0.5, "Todavía no hay corridas terminadas", transform=ax.transAxes, ha="center", va="center", color=INK_SECONDARY)
    _save(fig, path)


def plot_comparison(seq: dict | None, sim: dict | None, path: Path) -> None:
    from agents.plots import INK_SECONDARY, _save, pyplot, series_color

    plt = pyplot()
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2))
    pairs = [(g, name, series_color(i)) for i, (g, name) in enumerate(((seq, "En orden (como hoy)"), (sim, "Simultáneas"))) if g is not None]
    width = 0.38

    def bars(ax, labels, getter, title, ylabel):
        x = np.arange(len(labels))
        for k, (g, name, color) in enumerate(pairs):
            offset = (k - (len(pairs) - 1) / 2) * width
            means = [getter(g, lab)["media"] for lab in labels]
            ax.bar(x + offset, means, width * 0.9, color=color, label=name)
            for j, lab in enumerate(labels):
                values = getter(g, lab)["valores"]
                ax.plot([x[j] + offset] * len(values), values, ".", color=INK_SECONDARY, markersize=4)
        ax.set_xticks(x, labels)
        ax.set_title(title, loc="left")
        ax.set_ylabel(ylabel)
        ax.grid(axis="x", visible=False)

    bars(axes[0, 0], list(POSICIONES), lambda g, p: g["por_posicion"][p]["bits_mejor_carta"], "Sobre la mejor carta, por lugar en la ronda", "bits")
    bars(axes[0, 1], list(POSICIONES), lambda g, p: g["por_posicion"][p]["bits_envido"], "Sobre el envido, por lugar en la ronda", "bits")
    bars(
        axes[1, 0],
        ["tercero", "pie"],
        lambda g, p: g["por_posicion"][p]["bits_con_seña_del_compañero"],
        "Cuánto depende la seña del que habla segundo\nde la de su compañero",
        "bits",
    )
    ax = axes[1, 1]
    for k, (g, name, color) in enumerate(pairs):
        total = g["vs_clasico_juntando_semillas"]
        lo, hi = total["ci95"]
        ax.bar([k], [100 * total["tasa"]], 0.6, color=color, label=name)
        ax.plot([k, k], [100 * lo, 100 * hi], color=INK_SECONDARY, linewidth=1.4)
        ax.plot([k] * g["semillas"], [100 * v for v in g["tasa_vs_clasico"]["valores"]], ".", color=INK_SECONDARY, markersize=4)
        ax.annotate(f"{100 * total['tasa']:.1f}%".replace(".", ","), (k, 100 * hi), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=8)
    ax.axhline(50, color=INK_SECONDARY, linewidth=0.6)
    ax.set_xticks(range(len(pairs)), [name for _, name, _ in pairs])
    ax.set_ylim(0, 100)
    ax.set_title("Partidos que le ganan al clásico\n(todas las semillas juntas, intervalo del 95%)", loc="left")
    ax.set_ylabel("%")
    ax.grid(axis="x", visible=False)
    if pairs:
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper right", ncol=2, bbox_to_anchor=(0.995, 0.995))
    else:
        for a in axes.flat:
            a.text(0.5, 0.5, "Sin corridas", transform=a.transAxes, ha="center", va="center", color=INK_SECONDARY)
    fig.suptitle("Señas en orden contra señas simultáneas (rivales que ven el 20% de los gestos)", x=0.01, ha="left", fontsize=12)
    fig.text(0.01, -0.01, "Barras: media de las semillas · puntos: cada semilla", fontsize=8, color=INK_SECONDARY)
    fig.tight_layout()
    _save(fig, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="runs_experimentos/barrido_espias")
    parser.add_argument("--out", default="runs_experimentos/barrido_espias/resultados")
    parser.add_argument("--manos", type=int, default=20_000)
    parser.add_argument("--partidos", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--espionaje-comparado", type=float, default=0.2)
    args = parser.parse_args()
    base, out = Path(args.base), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results = analyze(base, out, args.manos, args.partidos, args.seed, args.workers)
    groups = aggregate(results)
    seq = _find(groups, args.espionaje_comparado, False)
    sim = _find(groups, args.espionaje_comparado, True)
    summary = {
        "manos_analizadas": args.manos,
        "partidos_vs_clasico_por_corrida": args.partidos,
        "barrido": [g for g in groups if not g["simultaneas"]],
        "comparacion": {"spy_prob": args.espionaje_comparado, "en_orden": seq, "simultaneas": sim},
        "corridas": results,
    }
    (out / "barrido.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    plot_sweep(groups, out / "bits_segun_espionaje.png")
    plot_comparison(seq, sim, out / "en_orden_vs_simultaneas.png")
    for g in groups:
        kind = "simultáneas" if g["simultaneas"] else "en orden"
        print(
            f"espían {_pct(g['spy_prob']):>4s} ({kind}, {g['semillas']} semillas): "
            f"carta {g['bits_mejor_carta']['media']:.3f} ± {g['bits_mejor_carta']['desvio']:.3f} bits, "
            f"envido {g['bits_envido']['media']:.3f} ± {g['bits_envido']['desvio']:.3f} bits, "
            f"contra el clásico {g['vs_clasico_juntando_semillas']['tasa']:.3f}"
        )


if __name__ == "__main__":
    main()
