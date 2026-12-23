"""
Extra baseline + extra universe. Taxonomy-augmented SVD (taxonomy-aware CF in the spirit of Ziegler et al. 2008 and
Kanagal et al. 2012): the user-category matrix is extended with the ancestor categories of every visited category, SVD is
fitted on the extended matrix, and scores are read back for the real categories. Also adds an 'attractions' universe
(Arts & Entertainment + Outdoors & Recreation), added AFTER the main results were seen (post hoc).
Usage: python haos_taxsvd.py nyc tky nyc:food tky:attractions ...      (needs haos_experiment.py and the data files)
"""
import json, sys
import numpy as np
from scipy import stats
from sklearn.decomposition import TruncatedSVD
import haos_experiment as H

H.BRANCHES["attractions"] = {"Arts & Entertainment", "Outdoors & Recreation"}


def anc_matrix(nodes, cats):
    anc = sorted({a for c in cats for a in H.chain(nodes, c)[1:] if a != "ROOT"})
    idx = {a: i for i, a in enumerate(anc)}
    A = np.zeros((len(cats), len(anc)))
    for i, c in enumerate(cats):
        for a in H.chain(nodes, c)[1:]:
            if a != "ROOT":
                A[i, idx[a]] = 1
    return A


def tsvd_scores(st, A, k, beta):
    key = ("t", k)
    if key not in st.svd:
        Baug = np.hstack([st.B, ((st.B @ A) > 0).astype(float)])
        m = TruncatedSVD(k, random_state=0).fit(Baug)
        st.svd[key] = m.inverse_transform(m.transform(Baug))[:, :st.K]
    return st.svd[key] + beta * st.popn


def paired(a, b, rng):
    d = a - b
    if not np.any(d != 0):
        return 0.0, [0.0, 0.0], 1.0
    boot = [rng.choice(d, len(d)).mean() for _ in range(500)]
    return float(d.mean()), [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))], float(stats.wilcoxon(d).pvalue)


def run(name, tag):
    nodes = H.load_hierarchy()
    users, cats, _, n = H.load_data(name, nodes, H.BRANCHES.get(tag))
    K, tax = len(cats), H.taxonomy_matrices(nodes, cats)
    A = anc_matrix(nodes, cats)
    sv, st = H.Stage(users, K, .6, .8), H.Stage(users, K, .8, 1.0)
    rng = np.random.default_rng(0)
    res = {}
    for mode in ("pop", "svd", "cov", "wp", "haos2"):
        cfg, _ = H.tune(sv, tax, mode, "novel")
        res[mode] = H.evaluate(st, H.scores(st, tax, mode, cfg), "novel")["NDCG@10"]
    best = (-1, None)
    for k in (10, 20, 40):
        for b in H.BETAS:
            v = H.evaluate(sv, tsvd_scores(sv, A, k, b), "novel")["NDCG@10"].mean()
            if v > best[0]:
                best = (v, (k, b))
    res["tsvd"] = H.evaluate(st, tsvd_scores(st, A, *best[1]), "novel")["NDCG@10"]
    out = {"universe": f"{name}/{tag or 'all'}", "users": len(users), "categories": K, "checkins": n,
           "ndcg10": {k: float(v.mean()) for k, v in res.items()},
           "tsvd_vs_svd": paired(res["tsvd"], res["svd"], rng), "haos2_vs_tsvd": paired(res["haos2"], res["tsvd"], rng),
           "haos2_vs_cov": paired(res["haos2"], res["cov"], rng), "haos2_vs_wp": paired(res["haos2"], res["wp"], rng)}
    f = lambda t: f"{t[0]:+.4f} (p={t[2]:.2g})"
    print(f"{out['universe']:22s} U={len(users):5d} K={K:3d} | " + " ".join(f"{k}:{v:.3f}" for k, v in out["ndcg10"].items()) +
          f" | tsvd-svd {f(out['tsvd_vs_svd'])} | haos2-tsvd {f(out['haos2_vs_tsvd'])} | haos2-cov {f(out['haos2_vs_cov'])} | haos2-wp {f(out['haos2_vs_wp'])}", flush=True)
    json.dump(out, open(f"results_extra_{name}_{tag or 'all'}.json", "w"), indent=1)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        name, _, tag = arg.partition(":")
        run(name, tag or None)
