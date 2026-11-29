import argparse
import sys
import time
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from agents.equity import build_table, plot_table, simulate_counts
from agents.registry import spec_rules
from truco.rules import Rules


def resolve_rules(spec: str, players: int | None, target: int, spy: float | None, no_signals: bool) -> Rules:
    base = spec_rules(spec) or Rules()
    fields = base.to_dict()
    fields["target"] = target
    if players is not None:
        fields["num_players"] = players
    if spy is not None:
        fields["spy_prob"] = spy
    if no_signals:
        fields["signals"] = False
    return Rules(**fields)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--politica", required=True)
    parser.add_argument("--players", type=int, default=None, choices=(2, 4))
    parser.add_argument("--target", type=int, default=30)
    parser.add_argument("--spy", type=float, default=None)
    parser.add_argument("--no-signals", action="store_true")
    parser.add_argument("--manos", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--bootstrap", type=int, default=200)
    parser.add_argument("--conteos", default=None)
    parser.add_argument("--figura", default=None)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    rules = resolve_rules(args.politica, args.players, args.target, args.spy, args.no_signals)
    start = time.time()
    counts = None
    if args.conteos and Path(args.conteos).exists():
        with np.load(args.conteos) as data:
            counts = data["conteos"]
        print(f"conteos leídos de {args.conteos}")
    if counts is None:

        def progress(done: int, total: int) -> None:
            print(f"  {done}/{total} grupos de marcadores ({time.time() - start:.0f} s)", flush=True)

        counts = simulate_counts(args.politica, rules, args.manos, seed=args.seed, workers=args.workers, progress=progress)
        if args.conteos:
            Path(args.conteos).parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(args.conteos, conteos=counts)
    hands = int(counts[0, 0].sum())
    meta = {
        "que_es": "probabilidad de ganar el partido; w[m][a][b] con a los puntos propios, b los del rival y m = 1 si el equipo es mano en la próxima mano",
        "politica": args.politica,
        "rules": rules.to_dict(),
        "manos_por_marcador": hands,
        "manos_totales": int(counts.sum()),
        "semilla": args.seed,
        "remuestreos": args.bootstrap,
        "segundos": round(time.time() - start, 1),
        "fecha": date.today().isoformat(),
    }
    table = build_table(counts, samples=args.bootstrap, seed=args.seed, meta=meta)
    path = table.save(args.out)
    print(f"tabla guardada en {path}")
    print(f"a 0 a 0: {table.meta['a_0_0']}")
    if "error_tipico" in table.meta:
        print(f"error típico: {table.meta['error_tipico']}")
    print(f"ajuste monótono máximo: {table.meta['ajuste_monotono_maximo']}")
    if args.figura:
        plot_table(table, args.figura)
        print(f"figura guardada en {args.figura}")


if __name__ == "__main__":
    main()
