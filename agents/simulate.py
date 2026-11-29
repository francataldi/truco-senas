from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from truco import actions as A
from truco.engine import TrucoHand
from truco.rules import Rules

from .base import Agent
from .ppo.policy import PolicyAgent
from .registry import spec_rules


@dataclass
class Game:
    hand: TrucoHand
    seats: tuple[int, ...]
    data: dict = field(default_factory=dict)


def sample_rows(probs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    cum = np.cumsum(probs, axis=1)
    u = rng.random(len(probs)) * cum[:, -1]
    return np.minimum((cum <= u[:, None]).sum(1), probs.shape[1] - 1)


def decide_batch(agent: Agent, items: list[tuple[TrucoHand, int]], rng: np.random.Generator) -> list[int]:
    if not isinstance(agent, PolicyAgent):
        return [agent.act(hand, seat) for hand, seat in items]
    out = [A.signal_action(0)] * len(items)
    speak = [k for k, (hand, _) in enumerate(items) if not agent.is_mute(hand)]
    if not speak:
        return out
    pairs = [agent.observe(*items[k]) for k in speak]
    probs = agent.probabilities_batch(np.stack([p[0] for p in pairs]), np.stack([p[1] for p in pairs]))
    picks = probs.argmax(1) if agent.greedy else sample_rows(probs, rng)
    for k, a in zip(speak, picks):
        out[k] = int(a)
    return out


def run_games(
    agents: list[Agent],
    new_game: Callable[[], Game | None],
    hand_done: Callable[[Game], bool],
    parallel: int = 256,
    seed: int = 0,
    before_step: Callable[[Game, int], None] | None = None,
) -> None:
    rng = np.random.default_rng(seed)
    active: list[Game] = []
    exhausted = False

    def refill() -> None:
        nonlocal exhausted
        while not exhausted and len(active) < parallel:
            game = new_game()
            if game is None:
                exhausted = True
            else:
                active.append(game)

    refill()
    while active:
        groups: dict[int, list[int]] = {}
        for i, game in enumerate(active):
            groups.setdefault(game.seats[game.hand.current_player], []).append(i)
        chosen = [0] * len(active)
        for k, idx in groups.items():
            picks = decide_batch(agents[k], [(active[i].hand, active[i].hand.current_player) for i in idx], rng)
            for i, a in zip(idx, picks):
                chosen[i] = a
        survivors = []
        for game, action in zip(active, chosen):
            if before_step is not None:
                before_step(game, action)
            game.hand.step(action)
            if not game.hand.done or hand_done(game):
                survivors.append(game)
        active[:] = survivors
        refill()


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
