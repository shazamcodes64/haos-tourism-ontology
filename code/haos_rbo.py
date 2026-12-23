"""Explanation-agreement analysis with Rank-Biased Overlap (Webber, Moffat & Zobel, ACM TOIS 2010).

For every test user's top-1 novel recommendation c*, the explanation is a ranked list of the user's
history categories h, ordered by how much each one contributes to the score of c*.
We compare ranked explanation lists with truncated, normalised RBO:

    RBO@K(A, B) = (1 - p) / (1 - p^K) * sum_{d=1..K} p^(d-1) * |A[:d] & B[:d]| / d       (1 = identical lists)

Three questions:
  A) faithfulness - does the built-in attribution  P_u(h) * S(h, c*)  rank history items the same way
     as actually deleting them from the profile (leave-one-out score drop)?  Random ordering = baseline.
  B) does adding the taxonomy change the reasons?  HAOS-2 attribution vs co-visit-only attribution and
     vs Wu-Palmer attribution, all for the same recommended c*.
  C) top-1 agreement: is the single cited reason the same?

Usage: python haos_rbo.py      (needs nyc.csv, tky.csv, the hierarchy, and results_*.json from haos_experiment.py)
"""
import json
import numpy as np
import haos_experiment as H

P_RBO, K_RBO, MIN_HIST = 0.9, 5, 3


def rbo(a, b, p=P_RBO, k=K_RBO):
    k = min(k, len(a), len(b))
    sa, sb, s = set(), set(), 0.0
    for d in range(k):
        sa.add(a[d]); sb.add(b[d])
        s += p ** d * len(sa & sb) / (d + 1)
    return (1 - p) / (1 - p ** k) * s


def cfg_from(js):
    c = dict(js)
    if "tau" in c:
        c["tau"] = np.inf if c["tau"] is None else c["tau"]
    if "v" in c:
        c["v"] = np.asarray(c["v"])
    return c


def ranked(vals, hist):
    return list(hist[np.argsort(-vals[hist], kind="stable")])


def analyse(name, tag):
    nodes = H.load_hierarchy()
    users, cats, _, _ = H.load_data(name, nodes, H.BRANCHES.get(tag))
    tax = H.taxonomy_matrices(nodes, cats)
    st = H.Stage(users, len(cats), 0.8, 1.0)
    res = json.load(open(f"results_{name}{'_' + tag if tag else ''}.json"))["novel"]["tuned"]
    cfg = cfg_from(res["haos2"])
    S = H.get_S(st, tax, "haos2", cfg)
    S_cov = H.get_S(st, tax, "cov", cfg_from(res["cov"]))
    S_wp = H.get_S(st, tax, "wp", cfg_from(res["wp"]))
    P = st.P[cfg["tau"]]
    sc = P @ S + cfg["beta"] * st.popn
    sc[st.seen] = -np.inf
    rng = np.random.default_rng(0)
    out = {k: [] for k in ("faith", "faith_rand", "vs_cov", "vs_wp", "top1_cov", "top1_wp", "top1_faith")}
    for u in np.where(st.valid["novel"])[0]:
        hist = np.where(P[u] > 0)[0]
        if len(hist) < MIN_HIST:
            continue
        c = int(np.argmax(sc[u] + 1e-9 * st.popn))
        attr = P[u] * S[:, c]
        s_c = P[u] @ S[:, c]
        with np.errstate(all="ignore"):   # exact leave-one-out drop with renormalised profile
            drop = np.where(P[u] < 1, P[u] * (S[:, c] - s_c) / (1 - P[u]), 0.0)
        A, D = ranked(attr, hist), ranked(drop, hist)
        out["faith"].append(rbo(A, D))
        out["faith_rand"].append(rbo(list(rng.permutation(hist)), D))
        out["top1_faith"].append(A[0] == D[0])
        Ac, Aw = ranked(P[u] * S_cov[:, c], hist), ranked(P[u] * S_wp[:, c], hist)
        out["vs_cov"].append(rbo(A, Ac)); out["top1_cov"].append(A[0] == Ac[0])
        out["vs_wp"].append(rbo(A, Aw)); out["top1_wp"].append(A[0] == Aw[0])
    r = {"users": len(out["faith"])}
    for k, v in out.items():
        v = np.asarray(v, float)
        boot = [rng.choice(v, len(v)).mean() for _ in range(1000)]
        r[k] = dict(mean=float(v.mean()), ci95=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))])
    return r


if __name__ == "__main__":
    assert abs(rbo([1, 2, 3, 4, 5], [1, 2, 3, 4, 5]) - 1) < 1e-12        # identical -> 1
    assert rbo([1, 2, 3, 4, 5], [6, 7, 8, 9, 10]) == 0                     # disjoint  -> 0
    allr = {}
    for name in ("nyc", "tky"):
        for tag in (None, "food", "leisure"):
            key = f"{name}/{tag or 'all'}"
            r = analyse(name, tag)
            allr[key] = r
            print(f"{key:12s} n={r['users']:4d}  faith RBO {r['faith']['mean']:.3f} (random {r['faith_rand']['mean']:.3f}, "
                  f"same top-1 {r['top1_faith']['mean']:.1%})  HAOS-2 vs co-visit {r['vs_cov']['mean']:.3f} "
                  f"(top-1 {r['top1_cov']['mean']:.1%})  vs Wu-Palmer {r['vs_wp']['mean']:.3f} (top-1 {r['top1_wp']['mean']:.1%})",
                  flush=True)
    json.dump(allr, open("results_rbo.json", "w"), indent=1)
    print("saved results_rbo.json")
