from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from truco.engine import TrucoHand
from truco.rules import Rules


@dataclass
class EquityTable:
    w: np.ndarray
    error: np.ndarray | None = None
    meta: dict = field(default_factory=dict)

    @property
    def target(self) -> int:
        return int(self.w.shape[1])

    def value(self, mine: int, rival: int, mano: bool) -> float:
        if mine >= self.target:
            return 1.0
        if rival >= self.target:
            return 0.0
        return float(self.w[int(bool(mano)), mine, rival])

    def before(self, hand: TrucoHand, team: int) -> float:
        return self.value(hand.scores[team], hand.scores[1 - team], hand.team(hand.mano) == team)

    def after(self, hand: TrucoHand, team: int) -> float:
        mine = hand.scores[team] + hand.points[team]
        rival = hand.scores[1 - team] + hand.points[1 - team]
        return self.value(mine, rival, hand.team(hand.mano) != team)

    def delta(self, hand: TrucoHand, team: int) -> float:
        return self.after(hand, team) - self.before(hand, team)

    def check(self, rules: Rules) -> None:
        players = self.meta.get("rules", {}).get("num_players", rules.num_players)
        if self.target != rules.target or players != rules.num_players:
            raise ValueError(f"la tabla es para {players} jugadores a {self.target} y las reglas piden {rules.num_players} a {rules.target}")

    def to_dict(self) -> dict:
        out = dict(self.meta)
        out["objetivo"] = self.target
        out["w"] = np.round(self.w, 5).tolist()
        if self.error is not None:
            out["error"] = np.round(self.error, 5).tolist()
        return out

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=1), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> EquityTable:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        w = np.asarray(data.pop("w"), dtype=np.float64)
        error = data.pop("error", None)
        return cls(w, None if error is None else np.asarray(error, dtype=np.float64), data)


def solve(counts: np.ndarray) -> np.ndarray:
    target = counts.shape[0]
    totals = counts.sum(axis=(2, 3)).astype(np.float64)
    if (totals <= 0).any():
        raise ValueError("hay marcadores sin manos simuladas")
    probs = counts / totals[:, :, None, None]
    mano = np.zeros((target, target))
    pie = np.zeros((target + 1, target + 1))
    pie[target, :] = 1.0
    pie[:target, target] = 0.0
    for total in range(2 * target - 2, -1, -1):
        for p in range(max(0, total - target + 1), min(total, target - 1) + 1):
            q = total - p
            mano[p, q] = float((probs[p, q, : target + 1 - p, : target + 1 - q] * pie[p:, q:]).sum())
            pie[q, p] = 1.0 - mano[p, q]
    return mano


def monotone(mano: np.ndarray) -> np.ndarray:
    upper = np.maximum.accumulate(mano, axis=0)
    upper = np.maximum.accumulate(upper[:, ::-1], axis=1)[:, ::-1]
    lower = np.minimum.accumulate(mano[::-1], axis=0)[::-1]
    lower = np.minimum.accumulate(lower, axis=1)
    return 0.5 * (upper + lower)


def both_sides(mano: np.ndarray) -> np.ndarray:
    return np.stack([1.0 - mano.T, mano])


def bootstrap(counts: np.ndarray, samples: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(samples):
        resampled = rng.poisson(counts)
        empty = resampled.sum(axis=(2, 3)) == 0
        resampled[empty] = counts[empty]
        draws.append(both_sides(monotone(solve(resampled))))
    return np.stack(draws)


def _states_hands(task: dict) -> np.ndarray:
    from .base import limit_threads
    from .registry import make_agent
    from .simulate import Game, run_games

    limit_threads()
    rules = Rules(**task["rules"])
    target = rules.target
    agent = make_agent(task["spec"], seed=task["seed"])
    rng = random.Random(task["seed"])
    counts = np.zeros((len(task["states"]), target + 1, target + 1), dtype=np.int64)
    mano_seats = [s for s in range(rules.num_players) if s % 2 == 0]
    queue = [(k, p, q) for k, (p, q) in enumerate(task["states"]) for _ in range(task["hands"])]
    position = 0

    def new_game() -> Game | None:
        nonlocal position
        if position >= len(queue):
            return None
        k, p, q = queue[position]
        position += 1
        hand = TrucoHand(rules, rng=random.Random(rng.random()), scores=(p, q), mano=rng.choice(mano_seats))
        return Game(hand, (0,) * rules.num_players, {"k": k, "p": p, "q": q})

    def hand_done(game: Game) -> bool:
        d = game.data
        x = min(game.hand.points[0], target - d["p"])
        y = min(game.hand.points[1], target - d["q"])
        counts[d["k"], x, y] += 1
        return False

    run_games([agent], new_game, hand_done, parallel=task["parallel"], seed=task["seed"])
    return counts


def simulate_counts(spec: str, rules: Rules, hands: int, seed: int = 0, workers: int = 1, parallel: int = 256, progress=None) -> np.ndarray:
    import multiprocessing as mp

    target = rules.target
    states = [(p, q) for p in range(target) for q in range(target)]
    chunk = max(1, len(states) // max(1, 8 * workers))
    groups = [states[i : i + chunk] for i in range(0, len(states), chunk)]
    tasks = [
        {"spec": spec, "rules": rules.to_dict(), "states": g, "hands": hands, "seed": seed * 1_000_003 + i, "parallel": parallel}
        for i, g in enumerate(groups)
    ]
    counts = np.zeros((target, target, target + 1, target + 1), dtype=np.int64)
    if workers > 1:
        with mp.get_context("spawn").Pool(workers) as pool:
            results = pool.imap(_states_hands, tasks)
            for done, (task, result) in enumerate(zip(tasks, results), start=1):
                _store(counts, task["states"], result)
                if progress is not None:
                    progress(done, len(tasks))
    else:
        for done, task in enumerate(tasks, start=1):
            _store(counts, task["states"], _states_hands(task))
            if progress is not None:
                progress(done, len(tasks))
    return counts


def _store(counts: np.ndarray, states: list[tuple[int, int]], result: np.ndarray) -> None:
    for k, (p, q) in enumerate(states):
        counts[p, q] = result[k]


def build_table(counts: np.ndarray, samples: int = 200, seed: int = 0, meta: dict | None = None) -> EquityTable:
    raw = solve(counts)
    mano = monotone(raw)
    w = both_sides(mano)
    draws = bootstrap(counts, samples, seed) if samples > 1 else None
    error = None if draws is None else draws.std(axis=0, ddof=1)
    info = dict(meta or {})
    info["ajuste_monotono_maximo"] = round(float(np.abs(mano - raw).max()), 5)
    if error is not None:
        info["error_tipico"] = {
            "medio": round(float(error.mean()), 5),
            "maximo": round(float(error.max()), 5),
            "a_0_0_siendo_mano": round(float(error[1, 0, 0]), 5),
            "a_0_0_siendo_pie": round(float(error[0, 0, 0]), 5),
        }
    info["a_0_0"] = {"siendo_mano": round(float(w[1, 0, 0]), 5), "siendo_pie": round(float(w[0, 0, 0]), 5)}
    return EquityTable(w, error, info)


def _pct(value: float) -> str:
    return f"{100 * value:.0f}%"


def plot_table(table: EquityTable, path: str | Path, title: str | None = None) -> None:
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.ticker import FuncFormatter

    from .plots import BLUE, INK, INK_SECONDARY, NEUTRAL, RED, _save, pyplot

    plt = pyplot()
    target = table.target
    grid = 0.5 * (table.w[0] + table.w[1])
    cmap = LinearSegmentedColormap.from_list("perder_ganar", [RED, NEUTRAL, BLUE])
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    image = ax.imshow(grid, origin="lower", cmap=cmap, vmin=0.0, vmax=1.0, interpolation="nearest", extent=(-0.5, target - 0.5, -0.5, target - 0.5))
    levels = [0.1, 0.25, 0.5, 0.75, 0.9]
    lines = ax.contour(np.arange(target), np.arange(target), grid, levels=levels, colors=INK_SECONDARY, linewidths=0.8)
    ax.clabel(lines, fmt=lambda v: _pct(v), fontsize=8, inline=True)
    half, high = target // 2, target - 5
    marks = {(half, half), (high, half), (half, high), (target - 3, target - 1), (target - 1, target - 3)}
    for a, b in sorted(m for m in marks if min(m) >= 0):
        ax.plot(b, a, marker="o", markersize=4, color=INK, zorder=3)
        right = b >= high
        offset = (-6 if right else 5, -11 if a >= target - 2 else 4)
        ax.annotate(_pct(grid[a, b]), (b, a), xytext=offset, textcoords="offset points", fontsize=8, color=INK, ha="right" if right else "left")
    ticks = list(range(0, target, 5)) + [target - 1]
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.grid(False)
    ax.set_xlabel("Puntos del rival")
    ax.set_ylabel("Puntos de tu pareja")
    rules = table.meta.get("rules", {})
    who = "parejas" if rules.get("num_players", 4) == 4 else "mano a mano"
    ax.set_title(title or f"Probabilidad de ganar el partido según el marcador ({who}, a {target})", loc="left")
    bar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.03)
    bar.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: _pct(v)))
    bar.outline.set_visible(False)
    fig.text(0.01, 0.01, "Promedio entre ser mano y ser pie en la mano siguiente. Estimado jugando la IA contra sí misma.", fontsize=7.5, color=INK_SECONDARY)
    _save(fig, path)
