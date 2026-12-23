"""
Cold-start (new tourist) experiment for HAOS. A NEW user is known only by their first m check-ins (m = 3, 5, 10, 20);
we rank categories and test on the NEXT 20 check-ins (novel categories only). Co-visit / popularity statistics come only
from a disjoint group of 'fit' users (50% of users); hyper-parameters are tuned on validation users (25%), results are
reported on test users (25%). Needs haos_experiment.py and the data files in the same folder.
Usage: python haos_coldstart.py nyc|tky
"""
import json
import sys
import time

import numpy as np

import haos_experiment as H


class ColdStage:
    def __init__(self, users_eval, users_fit, K, m, n_next=20):
        self.K = K
        _, B_fit = H.build_hist(users_fit, K, 1.0, np.inf)
        self.B_fit = B_fit
        self.popn = B_fit.sum(0) / B_fit.sum(0).max()
        self.Scov, (self.Sraw, self.C), self.Scos = H.covisit(B_fit), H.covisit_raw(B_fit), H.cosine(B_fit)
        U = len(users_eval)
        P, B, T = np.zeros((U, K)), np.zeros((U, K)), np.zeros((U, K))
        for u, (cat, _) in enumerate(users_eval):
            np.add.at(P[u], cat[:m], 1.0)
            B[u, np.unique(cat[:m])] = 1
            T[u, np.unique(cat[m:m + n_next])] = 1
        self.P = {tau: P / P.sum(1, keepdims=True) for tau in H.TAUS}
        self.B, self.T = B, T
        self.seen = B > 0
        self.Tnov = T * (~self.seen)
        self.hlen, self.svd = np.full(U, m), {}
        cnt = B_fit.sum(0)
        self.Ttail = self.Tnov * (cnt <= np.median(cnt))[None, :]
        self.valid = {"novel": self.Tnov.sum(1) > 0, "all": T.sum(1) > 0, "tail": self.Ttail.sum(1) > 0}


MODES = [("pop", "Popularity"), ("cos", "Item-kNN cosine (CF)"), ("svd", "SVD rank-k (CF)"),
         ("cov", "Co-visit NPMI only (behaviour)"), ("wp", "Wu-Palmer (taxonomy)"), ("lin", "Lin, intrinsic IC (taxonomy)"),
         ("lvl", "Learned level weights (taxonomy)"), ("haos", "HAOS-1 fixed blend"), ("haos2", "HAOS-2 evidence-adaptive")]


def main(name, ms=(3, 5, 10, 20)):
    t0 = time.time()
    nodes = H.load_hierarchy()
    users, cats, cover, n_rows = H.load_data(name, nodes)
    K, tax = len(cats), H.taxonomy_matrices(nodes, cats)
    rng = np.random.default_rng(1)
    perm = rng.permutation(len(users))
    nA, nV = int(0.5 * len(users)), int(0.25 * len(users))
    UA, UV, UT = ([users[i] for i in perm[a:b]] for a, b in ((0, nA), (nA, nA + nV), (nA + nV, len(users))))
    print(f"[{name}] users {len(users)} -> fit {len(UA)} / validation {len(UV)} / test {len(UT)}; categories {K}", flush=True)
    out = {"dataset": name, "groups": [len(UA), len(UV), len(UT)]}
    for m in ms:
        sv, stt = ColdStage(UV, UA, K, m), ColdStage(UT, UA, K, m)
        per, rows, cfgs = {}, [], {}
        for mode, label in MODES:
            cfg, _ = H.tune(sv, tax, mode, "novel")
            res = H.evaluate(stt, H.scores(stt, tax, mode, cfg), "novel")
            per[mode], cfgs[mode] = res, cfg
            rows.append((mode, label, {k: float(v.mean()) for k, v in res.items()}))
        print(f"\n--- new user with m = {m} check-ins (novel categories among the next 20; {int(stt.valid['novel'].sum())} test users) ---")
        print(f"  {'method':40s} {'HR@10':>7s} {'R@10':>7s} {'NDCG@10':>8s} {'NDCG@20':>8s}")
        for mode, label, v in rows:
            print(f"  {label:40s} {v['HR@10']:7.3f} {v['R@10']:7.3f} {v['NDCG@10']:8.3f} {v['NDCG@20']:8.3f}")
        best_cf = max(("cos", "svd", "cov"), key=lambda k: per[k]["NDCG@10"].mean())
        refs = list(dict.fromkeys(["pop", "wp", best_cf, "cov"]))
        res_stats = [H.paired(per, "haos", r, rng) for r in refs]
        adj = H.holm([r[2] for r in res_stats])
        print("  HAOS-1 vs reference (mean NDCG@10 diff, 95% bootstrap CI, Holm p):")
        st_out = {}
        for r, (d, ci, _), pa in zip(refs, res_stats, adj):
            print(f"     vs {r:5s} {d:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]  p = {pa:.2e}")
            st_out[r] = dict(mean_diff=d, ci95=ci, p_holm=float(pa))
        h = cfgs["haos"]
        print(f"  HAOS-1 tuned: lam={h.get('lam')}, beta={h.get('beta')}, v={np.round(h['v'], 3).tolist()}   ({time.time() - t0:.0f}s)", flush=True)
        out[f"m={m}"] = dict(table={r[0]: r[2] for r in rows}, stats=st_out, best_cf=best_cf,
                             tuned={k: H.jsonable(c) for k, c in cfgs.items()})
    json.dump(out, open(f"results_cold_{name}.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "nyc")
