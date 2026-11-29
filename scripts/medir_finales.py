import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents.equity import EquityTable
from agents.finales import DEFAULT_SCORES, measure, parse_scores
from agents.simulate import resolve_rules


def _pct(summary: dict) -> str:
    if not summary["n"]:
        return "-"
    lo, hi = summary["ci95"]
    return f"{100 * summary['p']:5.1f}% ({100 * lo:.1f} a {100 * hi:.1f}; n={summary['n']})".replace(".", ",")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--agente", required=True)
    parser.add_argument("--rival", default=None)
    parser.add_argument("--players", type=int, default=None, choices=(2, 4))
    parser.add_argument("--target", type=int, default=30)
    parser.add_argument("--spy", type=float, default=None)
    parser.add_argument("--no-signals", action="store_true")
    parser.add_argument("--marcadores", nargs="+", default=[f"{a}-{b}" for a, b in DEFAULT_SCORES])
    parser.add_argument("--manos", type=int, default=10000)
    parser.add_argument("--partidos", type=int, default=4000)
    parser.add_argument("--tabla", default=None)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", default=None)
    args = parser.parse_args()
    rules = resolve_rules(args.agente, args.players, args.target, args.spy, args.no_signals)
    table = None
    if args.tabla:
        table = EquityTable.load(args.tabla)
        table.check(rules)
    start = time.time()
    scores = parse_scores(args.marcadores)
    result = measure(rules, args.agente, args.rival, scores, args.manos, args.partidos, seed=args.seed, workers=args.workers, table=table)
    result["segundos"] = round(time.time() - start, 1)
    print(f"{args.agente} contra {result['rival']}, {rules.num_players} jugadores a {rules.target}")
    for row in result["marcadores"]:
        print(f"  {row['marcador']:>6s} ({row['se_mira']})")
        print(f"    no quiere el truco  {_pct(row['rechaza_truco'])}")
        print(f"    no quiere el envido {_pct(row['rechaza_envido'])}")
        print(f"    se va al mazo       {_pct(row['mazo_por_turno'])} de sus turnos")
        print(f"    gana el partido     {_pct(row['gana_el_partido'])}" + (f"  tabla {100 * row['tabla']:.1f}%".replace(".", ",") if "tabla" in row else ""))
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
