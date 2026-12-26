"""Generate DeepHokm parity golden vectors (research tooling, not shipped weights).

Plays random legal DeepHokm matches at the pinned revision, captures public
observations at card-play decisions, translates them to HokmYar Observable
terms, and records the exact DH feature planes/scalars + NumpyQNet values.
The TS encoder/forward in src/core/deephokm.ts must reproduce these numbers.

Usage (weights are NOT committed):
  .venv/bin/python scripts/deephokm-golden.py --deephokm /tmp/deephokm \
      --weights /tmp/deephokm/checkpoints/qhybrid_k6144.npz \
      --out training/bridge/deephokm-golden.json --cases 8 --seed 20261226
"""
import argparse
import json
import random
import sys
from pathlib import Path


def dh_to_hy(card: int) -> int:
    suit, rank = divmod(card, 13)
    return (3 - suit) * 13 + rank


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--deephokm", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cases", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261226)
    args = ap.parse_args()

    sys.path.insert(0, str(Path(args.deephokm) / "src"))
    import numpy as np
    from deephokm.env.spaces import observation_for
    from deephokm.nn.features import build_features
    from deephokm.nn.numpy_qnet import NumpyQNet, load_weights
    from deephokm.rules.engine import HokmEngine
    from deephokm.rules.state import Phase, team_of

    net = NumpyQNet(load_weights(Path(args.weights)))
    rng = random.Random(args.seed)
    cases = []
    guard = 0
    while len(cases) < args.cases and guard < 40:
        guard += 1
        engine = HokmEngine()
        engine.start_match(seed=rng.randrange(1 << 30))
        steps = 0
        while len(cases) < args.cases and steps < 400:
            steps += 1
            state = engine.state
            hands = state.hands
            if hands.phase is Phase.TRUMP_CALL:
                seat = engine.current_seat()
                legal = engine.legal_actions(seat)
                trump_actions = [a for a in legal if a >= 52]
                engine.apply_action(rng.choice(trump_actions), seat=seat)
                continue
            seat = engine.current_seat()
            legal = engine.legal_actions(seat)
            # capture a spread of trick positions
            if len(cases) < args.cases and (steps % 7 == 0 or len(hands.current_trick) == 0):
                obs = observation_for(hands, seat, state.game_points)
                mask = np.zeros(56, dtype=np.int8)
                mask[legal] = 1
                planes, scalars = build_features(obs, mask, feature_mode="trick_context")
                values = net(planes[None].astype(np.float32), scalars[None].astype(np.float32))[0]

                completed = len(hands.played) - len(hands.current_trick)
                hist_cards = hands.played[:completed]
                hist_seats = hands.played_by[:completed]
                # HY voids: off-suit vs led suit within each trick (completed + current)
                voids: list[list[int]] = [[], [], [], []]
                seq = list(zip(hands.played_by, hands.played))
                for t0 in range(0, len(seq) - 3, 4):
                    trick = seq[t0:t0 + 4]
                    led = trick[0][1] // 13
                    for s_, c_ in trick[1:]:
                        if c_ // 13 != led and led not in voids[s_]:
                            voids[s_].append(led)
                if hands.current_trick:
                    led = hands.current_trick[0][1] // 13
                    for s_, c_ in hands.current_trick[1:]:
                        if c_ // 13 != led and led not in voids[s_]:
                            voids[s_].append(led)

                played_counts = [0] * 52
                for c in hands.played:
                    played_counts[dh_to_hy(c)] += 1
                cases.append({
                    "actorSeat": seat,
                    "trumpHY": 3 - int(hands.trump),
                    "userHandHY": sorted(dh_to_hy(c) for c in hands.hands[seat]),
                    "playedCountsHY": played_counts,
                    "historyHY": [{"seat": s_, "cardId": dh_to_hy(c_)} for s_, c_ in zip(hist_seats, hist_cards)],
                    "currentPlaysHY": [{"seat": s_, "cardId": dh_to_hy(c_)} for s_, c_ in hands.current_trick],
                    "voidSuitsHY": [[3 - su for su in v] for v in voids],
                    "tricksByTeamHY": list(hands.tricks_won),
                    "scoresHY": list(state.game_points),
                    "capacitiesHY": [len(h) for h in hands.hands],
                    "leaderHY": hands.current_trick[0][0] if hands.current_trick else seat,
                    "planes": np.asarray(planes).reshape(-1).round(6).tolist(),
                    "scalars": np.asarray(scalars).round(6).tolist(),
                    "values": np.asarray(values).round(6).tolist(),
                })
            engine.apply_action(rng.choice(legal), seat=seat)
            if engine.state.winner is not None:
                break

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"cases": cases}, indent=1))
    print(f"wrote {len(cases)} cases to {args.out}")


if __name__ == "__main__":
    main()
