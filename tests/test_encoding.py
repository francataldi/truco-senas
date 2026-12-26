import random

import numpy as np

from truco import actions as A
from truco.cards import MAX_ENVIDO, MAX_STRENGTH, N_CARDS, STRENGTH, envido_points, has_flor
from truco.encoding import encode, layout_for, obs_size
from truco.engine import PARDA, TrucoHand
from truco.rules import Rules


def _one_hot(index, size):
    v = np.zeros(size, dtype=np.float32)
    if index is not None and 0 <= index < size:
        v[index] = 1.0
    return v


def reference_encode(hand, seat):
    rules = hand.rules
    n = hand.n
    me = hand.team(seat)
    target = float(rules.target)
    parts = []
    slots = np.zeros((3, N_CARDS), dtype=np.float32)
    strengths = np.zeros(3, dtype=np.float32)
    for i, card in enumerate(hand.hands[seat]):
        if not hand.played_slot[seat][i]:
            slots[i, card] = 1.0
            strengths[i] = STRENGTH[card] / MAX_STRENGTH
    parts += [slots.ravel(), strengths]
    parts.append(np.array([envido_points(hand.hands[seat]) / MAX_ENVIDO, float(has_flor(hand.hands[seat]))], dtype=np.float32))
    table = np.zeros((3, n, N_CARDS), dtype=np.float32)
    for r in range(3):
        for s in range(n):
            card = hand.table[r][s]
            if card is not None:
                table[r, (s - seat) % n, card] = 1.0
    parts.append(table.ravel())
    rounds = np.zeros((3, 3), dtype=np.float32)
    for r, w in enumerate(hand.round_winners):
        rounds[r, 2 if w == PARDA else (0 if w == me else 1)] = 1.0
    parts.append(rounds.ravel())
    parts.append(_one_hot(min(hand.round, 2), 3))
    parts.append(_one_hot((hand.mano - seat) % n, n))
    parts.append(_one_hot((hand.round_leader - seat) % n, n))
    parts.append(_one_hot(hand.truco_level, 4))
    holder = 0 if hand.truco_holder is None else (1 if hand.truco_holder == me else 2)
    parts.append(_one_hot(holder, 3))
    pending = hand.pending
    kind = 0 if pending is None else (1 if pending.kind == "truco" else 2)
    parts.append(_one_hot(kind, 3))
    parts.append(_one_hot(pending.level if pending is not None and pending.kind == "truco" else None, 4))
    parts.append(np.array([float(pending is not None and pending.responder == seat)], dtype=np.float32))
    parts.append(_one_hot((pending.caller - seat) % n if pending is not None else None, n))
    calls = hand.envido_calls
    parts.append(
        np.array(
            [calls.count(A.ENVIDO) / 2.0, float(A.REAL_ENVIDO in calls), float(A.FALTA_ENVIDO in calls), float(hand.envido_done), float(hand.flor_done)],
            dtype=np.float32,
        )
    )
    revealed = np.zeros((n, 2), dtype=np.float32)
    for s in range(n):
        value = hand.revealed_envido[s]
        if value is not None:
            revealed[(s - seat) % n] = (value / MAX_ENVIDO, 1.0)
    parts.append(revealed.ravel())
    parts.append(
        np.array(
            [hand.scores[me] / target, hand.scores[1 - me] / target, hand.falta_value() / target, hand.points[me] / target, hand.points[1 - me] / target],
            dtype=np.float32,
        )
    )
    if rules.signals:
        k = rules.signal_vocab
        parts.append(np.array([float(hand.signal_phase)], dtype=np.float32))
        sig = np.zeros((n, k + 1), dtype=np.float32)
        for s in range(n):
            token = hand.signal_view[seat][s]
            sig[(s - seat) % n, k if token is None else token] = 1.0
        parts.append(sig.ravel())
    return np.concatenate(parts)


def test_fast_encoding_matches_reference():
    rng = random.Random(0)
    for rules in (
        Rules(num_players=4, signals=True),
        Rules(num_players=2, signals=False),
        Rules(num_players=4, flor=True, signals=True),
        Rules(num_players=4, signals=True, spy_prob=0.5, simultaneous_signals=True),
    ):
        assert obs_size(rules) == reference_encode(TrucoHand(rules), 0).shape[0]
        for _ in range(60):
            hand = TrucoHand(rules, rng=random.Random(rng.random()), scores=(rng.randrange(30), rng.randrange(30)), mano=rng.randrange(rules.num_players))
            while not hand.done:
                for seat in range(rules.num_players):
                    assert np.array_equal(encode(hand, seat), reference_encode(hand, seat))
                hand.step(rng.choice(hand.legal_actions()))


def test_encode_into_buffer():
    rules = Rules()
    hand = TrucoHand(rules, rng=random.Random(1))
    buf = np.ones(layout_for(rules).size, dtype=np.float32)
    out = encode(hand, 0, out=buf)
    assert out is buf
    assert np.array_equal(buf, reference_encode(hand, 0))


def test_observation_does_not_leak_hidden_information():
    rng = random.Random(0)
    for rules in (
        Rules(num_players=4, signals=True, spy_prob=0.2),
        Rules(num_players=2, signals=False),
        Rules(num_players=4, signals=True, spy_prob=0.2, simultaneous_signals=True),
    ):
        for _ in range(150):
            hand = TrucoHand(rules, rng=random.Random(rng.random()), scores=(rng.randrange(30), rng.randrange(30)), mano=rng.randrange(rules.num_players))
            while not hand.done:
                seat = hand.current_player
                other = hand.clone()
                hidden = [(s, i) for s in range(hand.n) if s != seat for i in range(3) if not hand.played_slot[s][i]]
                dealt = {c for cards in hand.hands for c in cards}
                pool = [hand.hands[s][i] for s, i in hidden] + [c for c in range(N_CARDS) if c not in dealt]
                rng.shuffle(pool)
                for (s, i), card in zip(hidden, pool):
                    other.hands[s][i] = card
                other.envido_of = [v if s == seat or hand.revealed_envido[s] is not None else 0 for s, v in enumerate(hand.envido_of)]
                other.flor_of = [v if s == seat else False for s, v in enumerate(hand.flor_of)]
                other.signals_sent = [t if s == seat else None for s, t in enumerate(hand.signals_sent)]
                assert np.array_equal(encode(hand, seat), encode(other, seat))
                hand.step(rng.choice(hand.legal_actions()))



def test_simultaneous_signals_hide_every_signal_until_the_round_ends():
    rules = Rules(num_players=4, signals=True, spy_prob=1.0, simultaneous_signals=True)
    rng = random.Random(3)
    for _ in range(40):
        seed = rng.random()
        mano = rng.randrange(4)
        a = TrucoHand(rules, rng=random.Random(seed), mano=mano)
        b = TrucoHand(rules, rng=random.Random(seed), mano=mano)
        while a.signal_phase:
            seat = a.current_player
            assert all(a.signal_view[seat][s] is None for s in range(4) if s != seat)
            assert np.array_equal(encode(a, seat), encode(b, seat))
            a.step(A.signal_action(rng.randrange(8)))
            b.step(A.signal_action(rng.randrange(8)))
            assert a.signal_view[seat][seat] == a.signals_sent[seat]
        for seat in range(4):
            assert a.signal_view[seat][(seat + 2) % 4] == a.signals_sent[(seat + 2) % 4]
            assert a.signal_view[seat][(seat + 1) % 4] == a.signals_sent[(seat + 1) % 4]


def test_a_shorter_match_looks_like_the_end_of_the_match_the_network_trained_on():
    rng = random.Random(5)
    for _ in range(60):
        seed, mano, scores = rng.random(), rng.randrange(2), (rng.randrange(15), rng.randrange(15))
        short = TrucoHand(Rules(num_players=2, target=15), rng=random.Random(seed), scores=scores, mano=mano)
        long = TrucoHand(Rules(num_players=2, target=30), rng=random.Random(seed), scores=(scores[0] + 15, scores[1] + 15), mano=mano)
        while not short.done:
            seat = short.current_player
            assert np.array_equal(encode(short, seat, target=30), encode(long, seat))
            action = rng.choice(short.legal_actions())
            short.step(action)
            long.step(action)
        assert long.done and long.points == short.points
