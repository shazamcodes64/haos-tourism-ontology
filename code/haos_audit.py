"""Checks added during the review of the HAOS paper.  Re-uses haos_experiment.py; no tuning is repeated for the
methods already tuned there (their settings are read from results_*.json).

  A  confusion-matrix metrics at K = 10 (precision, sensitivity, specificity, accuracy, F1) - asked for in the
     paper outline; old algorithm (Wu-Palmer) vs improved (HAOS-2), with popularity / co-visit / SVD for reference
  B  ablation: HAOS-2 with the taxonomy prior removed (prior = identity, kappa/tau/beta re-tuned on validation)
  C  explanation faithfulness, corrected: users whose history has a single category are excluded (deleting it
     leaves an empty profile), and the random reference is drawn from the OTHER history categories
  D  new-user experiment: HAOS-2 against popularity, Wu-Palmer, the best CF method and co-visit (paired tests)
  E  a hierarchy induced from behaviour (average-linkage clustering of co-visit NPMI, same number of groups per
     level as the Foursquare tree, built from the first 60% of each timeline) used in place of the Foursquare tree

Usage: python haos_audit.py            -> results_audit.json
"""
import json
import time

import numpy as np
from scipy import stats
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

import haos_experiment as H
import haos_coldstart as C

UNIVERSES = [("nyc", None), ("tky", None), ("nyc", "food"), ("tky", "food"), ("nyc", "leisure"), ("tky", "leisure")]
METHODS_A = ["pop", "wp", "cov", "svd", "haos2"]


def cfg_of(js):
    c = dict(js)
    if "tau" in c:
        c["tau"] = np.inf if c["tau"] is None else c["tau"]
    if "v" in c:
        c["v"] = np.asarray(c["v"], float)
    return c


def ranked_novel(st, sc):
    s = sc.copy()
    s[st.seen] = -np.inf
    return s + 1e-9 * st.popn


def confusion(st, sc, k=10):
    valid = st.valid["novel"]
    s = ranked_novel(st, sc)[valid]
    T = st.Tnov[valid] > 0
    top = H.topk_idx(s, k)
    tp = np.take_along_axis(T, top, 1).sum(1).astype(float)
    n_cand = (~st.seen[valid]).sum(1).astype(float)
    nT = T.sum(1)
    fp, fn = k - tp, nT - tp
    tn = n_cand - tp - fp - fn
    return dict(precision=tp / k, sensitivity=tp / nT, specificity=tn / (tn + fp), accuracy=(tp + tn) / n_cand,
                f1=2 * tp / (2 * tp + fp + fn), n_candidates=n_cand)


def wilcoxon_p(d):
    return 1.0 if not np.any(d != 0) else float(stats.wilcoxon(d).pvalue)


def tune_fixed_v(st, tax, v):
    """coordinate search over kappa, tau, beta for HAOS-2 with a fixed level-weight vector (same grids as H.tune)."""
    cfg, best = {"kappa": 10, "tau": np.inf, "beta": 0.0, "v": np.asarray(v, float)}, -1.0
    grids = {"kappa": H.KAPPAS, "tau": H.TAUS, "beta": H.BETAS}
    for _ in range(2):
        for name in ("kappa", "tau", "beta"):
            for val in grids[name]:
                trial = dict(cfg, **{name: val})
                sc = float(H.evaluate(st, H.scores(st, tax, "haos2", trial), "novel")["NDCG@10"].mean())
                if sc > best + 1e-9:
                    best, cfg = sc, trial
    return cfg


def explain_fixed(st, tax, cfg, rng):
    beh, pri = H.components(st, tax, "haos2", cfg)
    S = beh + pri
    P = st.P[cfg["tau"]]
    sc = P @ S + cfg["beta"] * st.popn
    sc[st.seen] = -np.inf
    out = dict(cited_bigger=[], tax_supported=[], same_l1=[], leaves_top10=[], ratio=[])
    n_single = 0
    for u in np.where(st.valid["novel"])[0]:
        hist = np.where(P[u] > 0)[0]
        if len(hist) < 2:
            n_single += 1
            continue
        c = int(np.argmax(sc[u] + 1e-9 * st.popn))
        h = int(np.argmax(P[u] * S[:, c]))

        def score_without(hh):
            p = P[u].copy()
            p[hh] = 0
            p /= p.sum()
            return p @ S + cfg["beta"] * st.popn

        base = sc[u, c]
        d_cited = base - score_without(h)[c]
        others = hist[hist != h]
        picks = rng.choice(others, size=min(5, len(others)), replace=False)
        d_rand = float(np.mean([base - score_without(int(r))[c] for r in picks]))
        out["cited_bigger"].append(d_cited > d_rand)
        out["ratio"].append(d_cited / d_rand if d_rand > 0 else np.nan)
        out["tax_supported"].append(pri[h, c] >= beh[h, c])
        out["same_l1"].append(tax["paths"][h][1] == tax["paths"][c][1])
        s2 = score_without(h)
        s2[st.seen[u]] = -np.inf
        out["leaves_top10"].append(c not in np.argsort(-(s2 + 1e-9 * st.popn))[:10])
    res = {k: float(np.nanmean(np.asarray(v, float))) for k, v in out.items() if k != "ratio"}
    res["median_drop_ratio"] = float(np.nanmedian(np.asarray(out["ratio"], float)))
    res["users"] = len(out["cited_bigger"])
    res["excluded_single_category"] = n_single
    return res


def induced_tax(st_v, tax):
    """behaviour-induced hierarchy with the same number of groups per level as the Foursquare tree."""
    K = st_v.K
    D = 1.0 - np.clip(st_v.Scov, 0, 1)
    np.fill_diagonal(D, 0.0)
    Z = linkage(squareform(D, checks=False), method="average")
    sizes = [len({p[l] for p in tax["paths"]}) for l in range(3)]
    labels = [fcluster(Z, t=max(1, n), criterion="maxclust") for n in sizes] + [np.arange(K)]
    M = np.stack([(lab[:, None] == lab[None, :]).astype(float) for lab in labels])
    t = dict(tax)
    t["M"] = M
    return t, sizes, [int(len(set(l))) for l in labels]


def main():
    t0 = time.time()
    nodes = H.load_hierarchy()
    rng = np.random.default_rng(7)
    out = {"A": {}, "B": {}, "C": {}, "D": {}, "E": {}}
    pB, pE = [], []
    for name, tag in UNIVERSES:
        key = f"{name}/{tag or 'all'}"
        users, cats, _, _ = H.load_data(name, nodes, H.BRANCHES.get(tag))
        K, tax = len(cats), H.taxonomy_matrices(nodes, cats)
        st_v, st_t = H.Stage(users, K, 0.6, 0.8), H.Stage(users, K, 0.8, 1.0)
        tuned = json.load(open(f"results_{name}{'_' + tag if tag else ''}.json"))["novel"]["tuned"]
        cfg = {m: cfg_of(tuned[m]) for m in METHODS_A}
        sc = {m: H.scores(st_t, tax, m, cfg[m]) for m in METHODS_A}

        # A: confusion-matrix metrics
        conf = {m: confusion(st_t, sc[m]) for m in METHODS_A}
        out["A"][key] = {m: {k: float(v.mean()) for k, v in conf[m].items()} for m in METHODS_A}
        out["A"][key]["p_sensitivity_haos2_vs_wp_raw"] = wilcoxon_p(conf["haos2"]["sensitivity"] - conf["wp"]["sensitivity"])

        # B: HAOS-2 without the taxonomy prior
        ident = np.array([0, 0, 0, 1.0])
        cfg_nt = tune_fixed_v(st_v, tax, ident)
        r_full = H.evaluate(st_t, sc["haos2"], "novel")["NDCG@10"]
        r_nt = H.evaluate(st_t, H.scores(st_t, tax, "haos2", cfg_nt), "novel")["NDCG@10"]
        d = r_full - r_nt
        out["B"][key] = dict(haos2=float(r_full.mean()), haos2_no_taxonomy=float(r_nt.mean()), diff=float(d.mean()),
                             cfg_no_taxonomy=H.jsonable(cfg_nt), p_raw=wilcoxon_p(d))
        pB.append(out["B"][key]["p_raw"])

        # C: corrected faithfulness
        out["C"][key] = explain_fixed(st_t, tax, cfg["haos2"], rng)

        # E: behaviour-induced hierarchy
        tax_ind, want, got = induced_tax(st_v, tax)
        cfg_ind, _ = H.tune(st_v, tax_ind, "haos2", "novel")
        r_ind = H.evaluate(st_t, H.scores(st_t, tax_ind, "haos2", cfg_ind), "novel")["NDCG@10"]
        r_cov = H.evaluate(st_t, sc["cov"], "novel")["NDCG@10"]
        e = dict(groups_per_level_foursquare=want, groups_per_level_induced=got, haos2_induced=float(r_ind.mean()),
                 haos2_foursquare=float(r_full.mean()), cov=float(r_cov.mean()), cfg_induced=H.jsonable(cfg_ind),
                 diff_vs_foursquare=float((r_ind - r_full).mean()), p_vs_foursquare_raw=wilcoxon_p(r_ind - r_full),
                 diff_vs_cov=float((r_ind - r_cov).mean()), p_vs_cov_raw=wilcoxon_p(r_ind - r_cov))
        out["E"][key] = e
        pE += [e["p_vs_foursquare_raw"], e["p_vs_cov_raw"]]
        print(f"{key:12s} A/B/C/E done  B diff {d.mean():+.4f}  E induced {r_ind.mean():.4f} vs FSQ {r_full.mean():.4f}"
              f" vs cov {r_cov.mean():.4f}   ({time.time() - t0:.0f}s)", flush=True)

    for (name, tag), p in zip(UNIVERSES, H.holm(pB)):
        out["B"][f"{name}/{tag or 'all'}"]["p_holm6"] = float(p)
    adj = H.holm(pE)
    for i, (name, tag) in enumerate(UNIVERSES):
        k = f"{name}/{tag or 'all'}"
        out["E"][k]["p_vs_foursquare_holm12"], out["E"][k]["p_vs_cov_holm12"] = float(adj[2 * i]), float(adj[2 * i + 1])

    # D: new users, HAOS-2 paired tests (same groups and tuned settings as haos_coldstart.py)
    for name in ("nyc", "tky"):
        users, cats, _, _ = H.load_data(name, nodes)
        K, tax = len(cats), H.taxonomy_matrices(nodes, cats)
        perm = np.random.default_rng(1).permutation(len(users))
        nA, nV = int(0.5 * len(users)), int(0.25 * len(users))
        UA = [users[i] for i in perm[:nA]]
        UT = [users[i] for i in perm[nA + nV:]]
        cold = json.load(open(f"results_cold_{name}.json"))
        out["D"][name] = {}
        for m in (3, 5, 10, 20):
            stt = C.ColdStage(UT, UA, K, m)
            tuned = cold[f"m={m}"]["tuned"]
            per = {k: H.evaluate(stt, H.scores(stt, tax, k, cfg_of(tuned[k])), "novel") for k in ("pop", "wp", "cos", "svd", "cov", "haos2")}
            best_cf = max(("cos", "svd", "cov"), key=lambda k: per[k]["NDCG@10"].mean())
            refs = list(dict.fromkeys(["pop", "wp", best_cf, "cov"]))
            diffs = {r: per["haos2"]["NDCG@10"] - per[r]["NDCG@10"] for r in refs}
            adjp = H.holm([wilcoxon_p(diffs[r]) for r in refs])
            out["D"][name][f"m={m}"] = dict(
                ndcg={k: float(v["NDCG@10"].mean()) for k, v in per.items()}, best_cf=best_cf,
                haos2_vs={r: dict(diff=float(diffs[r].mean()), p_holm=float(p)) for r, p in zip(refs, adjp)})
        print(f"D {name} done ({time.time() - t0:.0f}s)", flush=True)

    json.dump(out, open("results_audit.json", "w"), indent=1, default=float)
    print(f"saved results_audit.json  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
