#!/usr/bin/env python3
"""KSR-48: stochastic recurrence (hidden Markov regimes), blind block starts.

Regimes follow a hidden Markov chain. Each block has one BLIND mission (no
signature) followed by five observed missions. On the blind mission the chain must
predict the next regime from learned transition counts; RESET has no transition
model and guesses; FIXED always uses operator 0. The oracle knows the true regime.

This is the stronger version of the non-stationary test: the recurrence is
stochastic, so the chain must learn P(next | current), not a fixed schedule.
"""
from __future__ import annotations

import json
import math
import random
import statistics
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts" / "ksr48"
R, OPS = 6, 6
BLOCKS, MISS = 24, 6
SIG_NOISE, REW_NOISE = 0.05, 0.02
BEST, OTHER = 0.90, 0.30
SALTS = [f"ksr48-{c}" for c in "abcdefghijklmnopqrstuvwxyz0123456789"]


def transition():
    P = [[0.04] * R for _ in range(R)]
    for i in range(R):
        P[i][i] = 0.80
    return P


P = transition()


def sample_next(rng, r):
    x, acc = rng.random(), 0.0
    for j in range(R):
        acc += P[r][j]
        if x <= acc:
            return j
    return R - 1


def sig(rng, r):
    return [0.9 if i == r else 0.1 + rng.gauss(0, SIG_NOISE) for i in range(R)]


def reward(rng, r, op):
    return (BEST if op == r else OTHER) + rng.gauss(0, REW_NOISE)


def infer(sigv):
    return max(range(R), key=lambda r: sum((sigv[i] - (0.9 if i == r else 0.1)) ** 2 for i in range(R)) * -1)


def best_op(Q, C, r):
    """Optimistic initialization: unobserved operators are worth 1.0, so each is tried."""
    if r not in Q:
        return None
    return max(range(OPS), key=lambda o: (Q[r][o] / C[r][o]) if C[r][o] else 1.0)


def run(salt, arm):
    rng = random.Random(f"{salt}|{arm}")
    T = [[0] * R for _ in range(R)]      # transition counts
    Q = {}                                # regime -> sum reward per op
    C = {}                                # regime -> per-op counts
    prev = rng.randrange(R)
    rows = []
    for b in range(BLOCKS):
        if arm == "RESET":
            Q, C = {}, {}
        r = prev if b == 0 else sample_next(rng, prev)
        # blind mission: no signature
        if arm == "BEST_FIXED":
            op = 0
        elif arm == "RESET":
            op = rng.randrange(OPS)
        else:
            pred = max(range(R), key=lambda j: T[prev][j]) if sum(T[prev]) else rng.randrange(R)
            bo = best_op(Q, C, pred)
            op = bo if bo is not None else rng.randrange(OPS)
            rows.append({"block": b, "t": 0, "true": r, "pred": pred, "op": op,
                         "blind": True, "reward": round(reward(rng, r, op), 6),
                         "regret": round(BEST - reward(rng, r, op), 6),
                         "hit": int(pred == r)})
        if arm != "CHAIN":
            rows.append({"block": b, "t": 0, "true": r, "pred": None, "op": op,
                         "blind": True, "reward": round(reward(rng, r, op), 6),
                         "regret": round(BEST - reward(rng, r, op), 6), "hit": None})
        # observed missions: signature reveals the regime
        for t in range(1, MISS):
            sv = sig(rng, r)
            r_hat = infer(sv)
            if arm == "BEST_FIXED":
                op = 0
            elif arm == "RESET":
                op = best_op(Q, C, r_hat) if r_hat in Q else rng.randrange(OPS)
            else:
                op = best_op(Q, C, r_hat) if r_hat in Q else rng.randrange(OPS)
            rw = reward(rng, r, op)
            Q.setdefault(r_hat, [0.0] * OPS)[op] += rw
            C.setdefault(r_hat, [0] * OPS)[op] += 1
            rows.append({"block": b, "t": t, "true": r, "pred": r_hat, "op": op,
                         "blind": False, "reward": round(rw, 6),
                         "regret": round(BEST - rw, 6), "hit": int(r_hat == r)})
        if arm != "RESET":
            T[prev][r] += 1
        prev = r
    return rows


def summ(rows):
    blind = [x for x in rows if x["blind"]]
    hits = [x["hit"] for x in blind if x["hit"] is not None]
    early = [x["regret"] for x in blind if x["block"] < 8]
    late = [x["regret"] for x in blind if x["block"] >= 16]
    return {"n": len(rows), "mean_regret": round(statistics.mean(x["regret"] for x in rows), 6),
            "blind_regret": round(statistics.mean(x["regret"] for x in blind), 6),
            "blind_pred_accuracy": round(statistics.mean(hits), 6) if hits else None,
            "early_blind_regret": round(statistics.mean(early), 6),
            "late_blind_regret": round(statistics.mean(late), 6)}


def paired(x):
    n = len(x); m = statistics.mean(x); sd = statistics.stdev(x); se = sd / math.sqrt(n)
    return {"n": n, "mean": round(m, 6), "ci95": [round(m - 1.96 * se, 6), round(m + 1.96 * se, 6)],
            "mde80": round(2.8 * se, 6)}


def main():
    t0 = time.time()
    arms = ("CHAIN", "RESET", "BEST_FIXED")
    allrows = {a: [] for a in arms}
    per = {}
    for s in SALTS:
        per[s] = {}
        for a in arms:
            rows = run(s, a)
            allrows[a] += rows
            per[s][a] = summ(rows)
    summary = {a: summ(allrows[a]) for a in arms}
    d_blind = [per[s]["CHAIN"]["blind_regret"] - per[s]["RESET"]["blind_regret"] for s in SALTS]
    d_late = [per[s]["CHAIN"]["late_blind_regret"] - per[s]["RESET"]["late_blind_regret"] for s in SALTS]
    out = {"schema": "cain42.ksr48.hmm.v1",
           "status_line": "AGI: NOT ESTABLISHED · RSI: EXPERIMENTAL · LEVEL E: NOT ESTABLISHED",
           "design": {"regimes": R, "blocks": BLOCKS, "missions_per_block": MISS,
                      "blind_per_block": 1, "salts": len(SALTS),
                      "transition": "HMM, persistence 0.80, off-diagonal 0.04",
                      "matched": "same missions, same exploration, one blind mission per block"},
           "summary": summary,
           "chain_minus_reset_blind_regret": paired(d_blind),
           "chain_minus_reset_late_blind": paired(d_late),
           "per_salt": per, "wall_clock_s": round(time.time() - t0, 2), "model_calls": 0,
           "limits": ["constructed HMM world", "blind mission is 1/6 of missions",
                      "no external reproduction"]}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "KSR48_HMM.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ("summary", "chain_minus_reset_blind_regret",
                                          "chain_minus_reset_late_blind")}, indent=1))


if __name__ == "__main__":
    main()
