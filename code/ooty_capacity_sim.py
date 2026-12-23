"""Capacity-aware re-ranking for Ooty - SIMULATION ONLY (placeholder capacities, simulated tourists).

The demand forecast predicts how many tourists arrive on a day (A_hat).  During the day, the projected
end-of-day occupancy of place c after t arrivals is   C_c(t) = load_c(t) * (A_hat / t) / cap_c.
Recommendation scores are then re-ranked with a smooth log-barrier penalty:

    score = U(u, c) * (1 - lam * Phi(C)),
    Phi(C) = 0                    if C <= C_nom
           = x / (1 + x),  x = -ln((mu - C) / (mu - C_nom))   if C_nom < C < mu
           = 1                    if C >= mu

(U = ontology relevance from ontology_xai_demo; C_nom = 0.6, mu = 0.85.)  Compared with no penalty and
hard cut-offs.  Tourists follow the #1 recommendation with probability COMPLY, otherwise choose on their own.
Nothing here is measured data: capacities, compliance and arrivals are assumptions for illustration.
"""
import json
import random
import numpy as np
import ontology_xai_demo as O

C_NOM, MU, COMPLY, BASE_ARRIVALS, SEEDS = 0.6, 0.85, 0.7, 3000, 20
N = len(O.PLACES)
# placeholder daily capacities: proportional to popularity, total = 90% of peak-day arrivals
CAP = np.array(O.POP) / sum(O.POP) * 0.9 * BASE_ARRIVALS


def phi(C):
    C = np.asarray(C, float)
    out = np.zeros_like(C)
    mid = (C > C_NOM) & (C < MU)
    x = -np.log((MU - C[mid]) / (MU - C_NOM))
    out[mid] = x / (1 + x)
    out[C >= MU] = 1.0
    return out


WP = np.array([[O.wu_palmer(O.LEAF[a], O.LEAF[b]) for b in range(N)] for a in range(N)])
RATE = np.array(O.RATING) / 5


def relevance(hist):
    return WP[hist].mean(0) * RATE


def policy_scores(U, C, pol):
    kind, lam = pol
    if kind == "none":
        return U
    if kind == "hard":
        return np.where(C >= lam, -1.0, U)           # lam = cut-off level here
    return U * (1 - lam * phi(C))


POLICIES = [("none", 0), ("hard", 1.0), ("hard", MU)] + [("log", l) for l in (0.25, 0.5, 0.75, 1.0)]
LABEL = {("none", 0): "No capacity awareness", ("hard", 1.0): "Hard cut-off at 100%", ("hard", MU): f"Hard cut-off at {MU:.0%}"}
LABEL.update({("log", l): f"Log-barrier, lambda={l}" for l in (0.25, 0.5, 0.75, 1.0)})


def simulate(seed, month, pol, forecast_err=0.0):
    rng, prng = random.Random(seed), np.random.default_rng(seed)
    A = int(BASE_ARRIVALS * O.CROWD[month])
    A_hat = A * (1 + forecast_err)
    load = np.zeros(N)
    u_got, u_best, hits = [], [], []
    for t in range(1, A + 1):
        _, hist, test = O.sample_user(rng)
        U = relevance(hist)
        U[hist] = -1
        # projected end-of-day occupancy; early in the day (t < 10% of forecast) use current load only
        C = load * (A_hat / t) / CAP if t >= 0.1 * A_hat else load / CAP
        s = policy_scores(U, C, pol) + 1e-6 * U          # tie-break by relevance when everything is penalised
        s[hist] = -2
        top3 = np.argsort(-s, kind="stable")[:3]
        if prng.random() < COMPLY:
            c = int(top3[0])
        else:                                           # own choice: popularity x relevance, ignores the app
            w = np.clip(U, 0, None) * np.array(O.POP)
            c = int(prng.choice(N, p=w / w.sum()))
        load[c] += 1
        u_got.append(U[c]); u_best.append(U.max()); hits.append(any(x in test for x in top3))
    over = np.maximum(load - CAP, 0)
    return dict(overflow=over.sum() / A, places_over=int((load > CAP).sum()), peak_util=float((load / CAP).max()),
                relevance_kept=float(np.sum(u_got) / np.sum(u_best)), hit3=float(np.mean(hits)))


def main():
    assert phi([0.5])[0] == 0 and phi([0.9])[0] == 1 and abs(phi([0.75])[0] - 0.4779) < 1e-3
    out = {}
    for month, err in [(5, 0.0), (12, 0.0), (8, 0.0), (5, -0.2), (5, 0.2)]:
        key = f"month{month}_err{err:+.0%}"
        print(f"\n== month {month} ({int(BASE_ARRIVALS * O.CROWD[month])} arrivals), forecast error {err:+.0%} ==")
        print(f"   {'policy':26s} {'overflow':>9s} {'#over':>6s} {'peak util':>10s} {'relev. kept':>12s} {'HR@3':>6s}")
        out[key] = {}
        for pol in POLICIES:
            runs = [simulate(s, month, pol, err) for s in range(SEEDS)]
            m = {k: (float(np.mean([r[k] for r in runs])), float(np.std([r[k] for r in runs]))) for k in runs[0]}
            out[key][LABEL[pol]] = m
            print(f"   {LABEL[pol]:26s} {m['overflow'][0]:9.3f} {m['places_over'][0]:6.1f} {m['peak_util'][0]:10.2f} "
                  f"{m['relevance_kept'][0]:12.3f} {m['hit3'][0]:6.3f}", flush=True)
    json.dump(out, open("results_capacity_sim.json", "w"), indent=1)
    print("\nsaved results_capacity_sim.json  (SIMULATION - placeholder capacities and tourists)")


if __name__ == "__main__":
    main()
