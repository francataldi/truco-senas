from __future__ import annotations

import random

from truco import actions as A
from truco.engine import TrucoMatch
from truco.rules import Rules

from .stats import proportion_summary

DEFAULT_SCORES = ((0, 0), (10, 29), (29, 29), (29, 10), (27, 29))
COUNTERS = ("truco_responde", "truco_rechaza", "envido_responde", "envido_rechaza", "turnos", "mazo", "partidos", "ganados")


def parse_scores(texts: list[str]) -> list[tuple[int, int]]:
    scores = []
    for text in texts:
        mine, _, rival = text.partition("-")
        scores.append((int(mine), int(rival)))
    return scores


def observed_teams(mine: int, rival: int, self_play: bool) -> tuple[int, ...]:
    return (0, 1) if self_play and mine == rival else (0,)


def _task(task: dict) -> dict:
    from .base import limit_threads
    from .registry import make_agent
    from .simulate import Game, run_games

    limit_threads()
    rules = Rules(**task["rules"])
    mine, rival = task["score"]
    self_play = task["rival"] == task["agent"]
    agents = [make_agent(task["agent"], seed=task["seed"])]
    if not self_play:
        agents.append(make_agent(task["rival"], seed=task["seed"] + 1))
    seats = tuple(0 if self_play or s % 2 == 0 else 1 for s in range(rules.num_players))
    watch = observed_teams(mine, rival, self_play)
    whole = task["kind"] == "partidos"
    rng = random.Random(task["seed"])
    counts = dict.fromkeys(COUNTERS, 0)
    started = 0

    def new_game() -> Game | None:
        nonlocal started
        if started >= task["n"]:
            return None
        match = TrucoMatch(rules, rng=random.Random(rng.random()), first_mano=started % rules.num_players)
        match.scores = [mine, rival]
        started += 1
        return Game(match.new_hand(), seats, {"match": match, "first": True})

    def before_step(game: Game, action: int) -> None:
        hand = game.hand
        if not game.data["first"] or hand.signal_phase or hand.team(hand.current_player) not in watch:
            return
        pending = hand.pending
        if pending is None:
            counts["turnos"] += 1
            counts["mazo"] += int(action == A.MAZO)
        else:
            kind = "truco" if pending.kind == "truco" else "envido"
            counts[f"{kind}_responde"] += 1
            counts[f"{kind}_rechaza"] += int(action == A.NO_QUIERO)

    def hand_done(game: Game) -> bool:
        match: TrucoMatch = game.data["match"]
        match.close_hand()
        game.data["first"] = False
        if whole and not match.done:
            game.hand = match.new_hand()
            return True
        if whole:
            counts["partidos"] += 1
            counts["ganados"] += int(match.winner == 0)
        return False

    run_games(agents, new_game, hand_done, parallel=task["parallel"], seed=task["seed"], before_step=before_step)
    return {"score": task["score"], "kind": task["kind"], "counts": counts}


def measure(
    rules: Rules,
    agent: str,
    rival: str | None,
    scores: list[tuple[int, int]],
    hands: int,
    matches: int,
    seed: int = 0,
    workers: int = 1,
    parallel: int = 256,
    table=None,
) -> dict:
    import multiprocessing as mp

    rival = rival or agent
    tasks = []
    for i, score in enumerate(scores):
        for kind, n in (("manos", hands), ("partidos", matches)):
            if n > 0:
                task_seed = seed * 7919 + 2 * i + (kind == "partidos")
                base = {"rules": rules.to_dict(), "agent": agent, "rival": rival, "parallel": parallel}
                tasks.append({**base, "score": score, "kind": kind, "n": n, "seed": task_seed})
    if workers > 1 and len(tasks) > 1:
        with mp.get_context("spawn").Pool(min(workers, len(tasks))) as pool:
            results = pool.map(_task, tasks)
    else:
        results = [_task(t) for t in tasks]
    totals = {score: dict.fromkeys(COUNTERS, 0) for score in scores}
    for r in results:
        for key, value in r["counts"].items():
            totals[tuple(r["score"])][key] += value
    rows = []
    for mine, other in scores:
        c = totals[(mine, other)]
        both = len(observed_teams(mine, other, rival == agent)) == 2
        row = {
            "marcador": f"{mine}-{other}",
            "propios": mine,
            "rival": other,
            "se_mira": "los dos equipos" if both else f"el equipo que va {mine}",
            "rechaza_truco": proportion_summary(c["truco_rechaza"], c["truco_responde"]),
            "rechaza_envido": proportion_summary(c["envido_rechaza"], c["envido_responde"]),
            "mazo_por_turno": proportion_summary(c["mazo"], c["turnos"]),
            "gana_el_partido": proportion_summary(c["ganados"], c["partidos"]),
        }
        if table is not None:
            row["tabla"] = round(0.5 * (table.value(mine, other, True) + table.value(mine, other, False)), 4)
        rows.append(row)
    return {
        "agente": agent,
        "rival": rival,
        "rules": rules.to_dict(),
        "manos_por_marcador": hands,
        "partidos_por_marcador": matches,
        "decisiones": "se cuentan en la primera mano desde el marcador, tanto en las manos sueltas como en los partidos",
        "semilla": seed,
        "marcadores": rows,
    }
