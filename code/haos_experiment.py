"""
HAOS - Hybrid Adaptive Ontology Similarity.  Real-data experiment on Foursquare check-ins (NYC / Tokyo).

TASK   Category-level preference inference. From the first 80% of a user's check-ins, rank venue categories and
       predict which categories the user visits in the last 20%. Two settings:
         novel : only categories the user NEVER visited before (discovery - where ontology reasoning should matter)
         all   : any category (includes repeats)
DATA   Yang et al. (2015) TSMC2014 Foursquare check-ins (real users). Taxonomy = the real Foursquare category
       hierarchy (4 levels, ~770 categories).
METHOD score(u,c) = sum_h p_u(h) * S(h,c) + beta*popularity(c)
         p_u(h)  recency-weighted share of the user's check-ins in category h (half-life tau days)
         S       lam * S_level(h,c) + (1-lam) * S_cov(h,c)
         S_level = sum_l v_l * [ancestor_l(h) == ancestor_l(c)]     (learned level weights v, sum = 1)
         S_cov   = max(0, NPMI of two categories being visited by the same user)
       Hyper-parameters (v, lam, tau, beta) are tuned on a validation window (60-80% of each timeline) only.
USAGE  python haos_experiment.py nyc      (or tky)       expects nyc.csv / tky.csv and cf_mab-master/ in this folder
"""
import itertools
import json
import math
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import TruncatedSVD

HIER = "cf_mab-master/data/category_hierarchy.json"
MIN_CHECKINS = 30
TAUS = [np.inf, 120, 60, 30, 14]
LAMS = [0.0, 0.25, 0.5, 0.75, 1.0]
BETAS = [0.0, 0.05, 0.1, 0.3]
KAPPAS = [1, 3, 10, 30, 100]
V_STEP = 8
DISC = 1.0 / np.log2(np.arange(2, 22))


# ------------------------------------------------------------------ taxonomy
def load_hierarchy():
    d = json.load(open(HIER))
    nodes = {"ROOT": dict(name="Venue", parent=None, depth=1, children=[])}

    def walk(cats, parent):
        for c in cats:
            nodes[c["id"]] = dict(name=c["name"], parent=parent, depth=nodes[parent]["depth"] + 1, children=[])
            nodes[parent]["children"].append(c["id"])
            walk(c.get("categories", []), c["id"])

    walk(d["response"]["categories"], "ROOT")
    return nodes


def chain(nodes, c):
    out = [c]
    while nodes[out[-1]]["parent"] is not None:
        out.append(nodes[out[-1]]["parent"])
    return out  # c ... ROOT


def taxonomy_matrices(nodes, cats):
    K = len(cats)
    ch = [chain(nodes, c) for c in cats]
    depth = np.array([nodes[c]["depth"] for c in cats], float)
    memo = {}

    def n_desc(c):
        if c not in memo:
            memo[c] = sum(1 + n_desc(k) for k in nodes[c]["children"])
        return memo[c]

    N = len(nodes)
    ic = lambda c: 1 - math.log(n_desc(c) + 1) / math.log(N)
    ic_cat = np.array([ic(c) for c in cats])
    WP, LIN = np.zeros((K, K)), np.zeros((K, K))
    for i in range(K):
        si = ch[i]
        for j in range(i, K):
            sj = set(ch[j])
            lca = next(x for x in si if x in sj)
            wp = 2 * nodes[lca]["depth"] / (depth[i] + depth[j])
            den = ic_cat[i] + ic_cat[j]
            lin = 1.0 if i == j else (2 * ic(lca) / den if den > 0 else 0.0)
            WP[i, j] = WP[j, i] = wp
            LIN[i, j] = LIN[j, i] = lin
    paths = []
    for i in range(K):
        p = [x for x in reversed(ch[i]) if x != "ROOT"]       # top-level ... category
        paths.append((p + [p[-1]] * 4)[:4])                   # pad to 4 levels
    A = np.array([[hash(x) for x in p] for p in paths])
    M = np.stack([(A[:, l][:, None] == A[:, l][None, :]).astype(float) for l in range(4)])
    return dict(WP=WP, LIN=LIN, M=M, names=[nodes[c]["name"] for c in cats], paths=paths,
                depth=depth, top=[nodes[p[0]]["name"] for p in paths])


# ------------------------------------------------------------------ data
BRANCHES = {"food": {"Food"}, "leisure": {"Food", "Nightlife Spot", "Arts & Entertainment", "Outdoors & Recreation"}}


def load_data(name, nodes, branches=None):
    df = pd.read_csv(f"{name}.csv", usecols=["userId", "venueCategoryId", "utcTimestamp"])
    n0 = len(df)
    df = df[df.venueCategoryId.isin(nodes)].copy()
    cover = len(df) / n0
    if branches:
        top = {c: nodes[chain(nodes, c)[-2]]["name"] if len(chain(nodes, c)) > 1 else "ROOT" for c in df.venueCategoryId.unique()}
        df = df[df.venueCategoryId.map(top).isin(branches)].copy()
    df["t"] = pd.to_datetime(df.utcTimestamp, format="%a %b %d %H:%M:%S %z %Y", utc=True)
    df = df.sort_values(["userId", "t"], kind="stable")
    cnt = df.userId.value_counts()
    df = df[df.userId.isin(cnt[cnt >= MIN_CHECKINS].index)]
    cats = sorted(df.venueCategoryId.unique())
    ci = {c: i for i, c in enumerate(cats)}
    t0 = pd.Timestamp("2012-01-01", tz="UTC")
    users = []
    for _, g in df.groupby("userId", sort=True):
        users.append((g.venueCategoryId.map(ci).to_numpy(), ((g.t - t0).dt.total_seconds() / 86400).to_numpy()))
    return users, cats, cover, len(df)


def build_hist(users, K, f_hist, tau):
    U = len(users)
    P, B = np.zeros((U, K)), np.zeros((U, K))
    for u, (cat, t) in enumerate(users):
        h = int(f_hist * len(cat))
        c, tt = cat[:h], t[:h]
        B[u, np.unique(c)] = 1
        w = np.ones(h) if np.isinf(tau) else 2.0 ** (-(tt[-1] - tt) / tau)
        np.add.at(P[u], c, w)
    return P / P.sum(1, keepdims=True), B


def build_targets(users, K, f_hist, f_end):
    T = np.zeros((len(users), K))
    for u, (cat, _) in enumerate(users):
        n = len(cat)
        T[u, np.unique(cat[int(f_hist * n):int(f_end * n)])] = 1
    return T


def covisit(B, min_co=3):
    U = B.shape[0]
    C = B.T @ B
    p = np.diag(C) / U
    pij = C / U
    with np.errstate(all="ignore"):
        npmi = np.log(pij / np.outer(p, p)) / (-np.log(pij))
    S = np.clip(np.nan_to_num(np.where(C >= min_co, npmi, 0.0)), 0, 1)
    np.fill_diagonal(S, 1.0)
    return S


def covisit_raw(B):
    """NPMI without a hard count threshold, plus the co-visit counts (evidence) per category pair."""
    U = B.shape[0]
    C = B.T @ B
    p, pij = np.diag(C) / U, C / U
    with np.errstate(all="ignore"):
        npmi = np.log(pij / np.outer(p, p)) / (-np.log(pij))
    S = np.clip(np.nan_to_num(np.where(C > 0, npmi, 0.0)), 0, 1)
    np.fill_diagonal(S, 1.0)
    return S, C


def cosine(B):
    Bn = B / np.maximum(np.linalg.norm(B, axis=0), 1e-9)
    S = Bn.T @ Bn
    np.fill_diagonal(S, 1.0)
    return S


class Stage:
    def __init__(self, users, K, f_hist, f_end):
        self.K = K
        self.P = {}
        for tau in TAUS:
            self.P[tau], self.B = build_hist(users, K, f_hist, tau)
        self.T = build_targets(users, K, f_hist, f_end)
        self.seen = self.B > 0
        self.Tnov = self.T * (~self.seen)
        self.popn = self.B.sum(0) / self.B.sum(0).max()
        self.Scov, self.Scos = covisit(self.B), cosine(self.B)
        self.Sraw, self.C = covisit_raw(self.B)
        self.hlen = np.array([int(f_hist * len(c)) for c, _ in users])
        cnt = self.B.sum(0)
        self.tail = cnt <= np.median(cnt)                      # long-tail categories (rarer half)
        self.Ttail = self.Tnov * self.tail[None, :]
        self.svd = {}
        self.valid = {"novel": self.Tnov.sum(1) > 0, "all": self.T.sum(1) > 0, "tail": self.Ttail.sum(1) > 0}


# ------------------------------------------------------------------ scoring + metrics
def level_kernel(M, v):
    return np.tensordot(np.asarray(v), M, axes=(0, 0))


def components(st, tax, mode, cfg):
    """(behaviour part, taxonomy-prior part) of the similarity, so reasons can be attributed to either."""
    if mode == "haos":
        return (1 - cfg["lam"]) * st.Scov, cfg["lam"] * level_kernel(tax["M"], cfg["v"])
    prior = tax["WP"] if mode == "adapt_wp" else level_kernel(tax["M"], cfg["v"])
    W = st.C / (st.C + cfg["kappa"])                          # evidence weight: more co-visits -> trust behaviour
    return W * st.Sraw, (1 - W) * prior


def get_S(st, tax, mode, cfg):
    lam = cfg.get("lam", 1.0)
    if mode in ("adapt_wp", "haos2"):
        b, pr = components(st, tax, mode, cfg)
        return b + pr
    if mode == "freq":
        return np.eye(st.K)
    if mode == "cov":
        return st.Scov
    if mode == "cos":
        return st.Scos
    if mode == "wp":
        return tax["WP"]
    if mode == "lin":
        return tax["LIN"]
    if mode == "lvl":
        return level_kernel(tax["M"], cfg["v"])
    if mode == "wp+cov":
        return lam * tax["WP"] + (1 - lam) * st.Scov
    if mode == "lin+cov":
        return lam * tax["LIN"] + (1 - lam) * st.Scov
    if mode == "haos":
        return lam * level_kernel(tax["M"], cfg["v"]) + (1 - lam) * st.Scov
    raise ValueError(mode)


def scores(st, tax, mode, cfg):
    if mode == "pop":
        return np.tile(st.popn, (st.B.shape[0], 1))
    if mode == "svd":
        k = cfg["k"]
        if k not in st.svd:
            m = TruncatedSVD(k, random_state=0).fit(getattr(st, "B_fit", st.B))
            st.svd[k] = m.inverse_transform(m.transform(st.B))
        return st.svd[k] + cfg.get("beta", 0) * st.popn
    return st.P[cfg["tau"]] @ get_S(st, tax, mode, cfg) + cfg.get("beta", 0) * st.popn


def topk_idx(s, k):
    part = np.argpartition(-s, k - 1, axis=1)[:, :k]
    o = np.argsort(-np.take_along_axis(s, part, 1), axis=1)
    return np.take_along_axis(part, o, 1)


def evaluate(st, sc, setting):
    T = {"novel": st.Tnov, "all": st.T, "tail": st.Ttail}[setting]
    valid = st.valid[setting]
    s, Tv = sc[valid].copy(), T[valid]
    if setting in ("novel", "tail"):
        s[st.seen[valid]] = -np.inf
    s = s + 1e-9 * st.popn
    hits = np.take_along_axis(Tv, topk_idx(s, 20), 1)
    nT = Tv.sum(1)
    out = {}
    for k in (10, 20):
        h = hits[:, :k]
        out[f"HR@{k}"] = (h.sum(1) > 0).astype(float)
        out[f"R@{k}"] = h.sum(1) / nT
        idcg = np.array([DISC[:int(min(k, n))].sum() for n in nT])
        out[f"NDCG@{k}"] = (h * DISC[:k]).sum(1) / idcg
    return out


def v_grid():
    return [np.array(c) / V_STEP for c in itertools.product(range(V_STEP + 1), repeat=4) if sum(c) == V_STEP]


def tune(st, tax, mode, setting):
    if mode == "pop":
        return {}, float(evaluate(st, scores(st, tax, mode, {}), setting)["NDCG@10"].mean())
    grids = {}
    if mode == "svd":
        grids = {"k": [10, 20, 40], "beta": BETAS}
    else:
        grids = {"tau": TAUS, "beta": BETAS}
        if mode in ("lvl", "haos"):
            grids["v"] = v_grid()
        if mode in ("wp+cov", "lin+cov", "haos"):
            grids["lam"] = LAMS
        if mode in ("adapt_wp", "haos2"):
            grids["kappa"] = KAPPAS
        if mode == "haos2":
            grids["v"] = v_grid()
    cfg = {"tau": np.inf, "beta": 0.0, "lam": 0.5, "v": np.full(4, 0.25), "k": 20, "kappa": 10}
    cfg = {k: cfg[k] for k in grids}
    best = -1.0
    order = [k for k in ("v", "lam", "kappa", "tau", "k", "beta") if k in grids]
    for _ in range(2):
        for name in order:
            for val in grids[name]:
                trial = dict(cfg, **{name: val})
                sc = float(evaluate(st, scores(st, tax, mode, trial), setting)["NDCG@10"].mean())
                if sc > best + 1e-9:
                    best, cfg = sc, trial
    return cfg, best


def holm(ps):
    ps = np.asarray(ps)
    order, adj, run = np.argsort(ps), np.empty(len(ps)), 0.0
    for r, i in enumerate(order):
        run = max(run, (len(ps) - r) * ps[i])
        adj[i] = min(1.0, run)
    return adj


MODES = [("pop", "Popularity"), ("freq", "User frequency (recency-weighted)"), ("cos", "Item-kNN cosine (CF)"),
         ("svd", "SVD rank-k (CF)"), ("cov", "Co-visit NPMI only (behaviour)"), ("wp", "Wu-Palmer (taxonomy)"),
         ("lin", "Lin, intrinsic IC (taxonomy)"), ("lvl", "Learned level weights (taxonomy)"),
         ("wp+cov", "Wu-Palmer + co-visit"), ("lin+cov", "Lin + co-visit"), ("haos", "HAOS-1 fixed blend (proposed)"),
         ("adapt_wp", "Evidence-adaptive, Wu-Palmer prior"), ("haos2", "HAOS-2 evidence-adaptive (proposed)")]


def explain_analysis(st, tax, mode, cfg, rng, n_examples=4):
    """Faithfulness of 'because you visited X' reasons for the top-1 novel recommendation."""
    beh, pri = components(st, tax, mode, cfg)
    S = beh + pri
    P = st.P[cfg["tau"]]
    sc = P @ S + cfg["beta"] * st.popn
    sc[st.seen] = -np.inf
    users = np.where(st.valid["novel"])[0]
    cited_drop, rand_drop, lvl_same, tax_share, left_top10 = [], [], [], [], []
    examples = []
    for u in users:
        c = int(np.argmax(sc[u] + 1e-9 * st.popn))
        contrib = P[u] * S[:, c]
        h = int(np.argmax(contrib))
        base = contrib.sum() + cfg["beta"] * st.popn[c]

        def drop(hh):
            p = P[u].copy()
            p[hh] = 0
            p /= p.sum()
            return base - ((p @ S[:, c]) + cfg["beta"] * st.popn[c])

        hist = np.where(P[u] > 0)[0]
        cited_drop.append(drop(h))
        rand_drop.append(np.mean([drop(int(r)) for r in rng.choice(hist, size=min(5, len(hist)), replace=False)]))
        lvl_same.append(tax["paths"][h][1] == tax["paths"][c][1])
        tax_share.append(pri[h, c] >= beh[h, c])
        p = P[u].copy()
        p[h] = 0
        p /= p.sum()
        s2 = p @ S + cfg["beta"] * st.popn
        s2[st.seen[u]] = -np.inf
        left_top10.append(c not in np.argsort(-s2)[:10])
        if len(examples) < n_examples and st.Tnov[u, c] > 0 and pri[h, c] >= beh[h, c]:
            examples.append(f"user {u}: recommend '{tax['names'][c]}' because the user visits '{tax['names'][h]}' "
                            f"(taxonomy prior {pri[h, c]:.2f} vs behaviour {beh[h, c]:.2f}); this was a real new check-in")
    return dict(n=len(users), mean_drop_cited=float(np.mean(cited_drop)), mean_drop_random=float(np.mean(rand_drop)),
                frac_cited_bigger=float(np.mean(np.array(cited_drop) > np.array(rand_drop))),
                frac_reason_same_level1_branch=float(np.mean(lvl_same)),
                frac_reason_taxonomy_supported=float(np.mean(tax_share)),
                frac_top1_drops_out_of_top10_when_reason_removed=float(np.mean(left_top10)), examples=examples)


def paired(per_user, a, b, rng, key="NDCG@10"):
    d = per_user[a][key] - per_user[b][key]
    if not np.any(d != 0):
        return 0.0, [0.0, 0.0], 1.0
    boot = [rng.choice(d, len(d)).mean() for _ in range(1000)]
    return float(d.mean()), [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))], float(stats.wilcoxon(d).pvalue)


def jsonable(c):
    return {k: (v.tolist() if hasattr(v, "tolist") else (None if v == np.inf else v)) for k, v in c.items()}


def main(name, tag=None):
    t_start = time.time()
    nodes = load_hierarchy()
    users, cats, cover, n_rows = load_data(name, nodes, BRANCHES.get(tag))
    K = len(cats)
    tax = taxonomy_matrices(nodes, cats)
    print(f"[{name}/{tag or 'all'}] category coverage {cover:.1%}; users {len(users)}; check-ins {n_rows}; categories {K}", flush=True)
    st_v, st_t = Stage(users, K, 0.6, 0.8), Stage(users, K, 0.8, 1.0)
    rng = np.random.default_rng(0)
    results = {"dataset": name, "users": len(users), "categories": K, "checkins": n_rows, "coverage": cover}
    for setting in ("novel", "all"):
        print(f"\n=== setting: {setting}  (validation users {int(st_v.valid[setting].sum())}, "
              f"test users {int(st_t.valid[setting].sum())}) ===", flush=True)
        per_user, rows, cfgs = {}, [], {}
        for mode, label in MODES:
            cfg, vscore = tune(st_v, tax, mode, setting)
            res = evaluate(st_t, scores(st_t, tax, mode, cfg), setting)
            per_user[mode], cfgs[mode] = res, cfg
            rows.append((mode, label, {k: float(v.mean()) for k, v in res.items()}, vscore))
        print(f"  {'method':42s} {'HR@10':>7s} {'R@10':>7s} {'NDCG@10':>8s} {'HR@20':>7s} {'NDCG@20':>8s}")
        for mode, label, m, _ in rows:
            print(f"  {label:42s} {m['HR@10']:7.3f} {m['R@10']:7.3f} {m['NDCG@10']:8.3f} {m['HR@20']:7.3f} {m['NDCG@20']:8.3f}")
        best_cf = max(("cos", "svd", "cov"), key=lambda m: per_user[m]["NDCG@10"].mean())
        refs = list(dict.fromkeys(["wp", best_cf, "cov", "haos", "adapt_wp"]))
        out = [paired(per_user, "haos2", r, rng) for r in refs]
        adj = holm([o[2] for o in out])
        stats_out = {}
        print("  HAOS-2 vs reference (mean NDCG@10 difference, 95% bootstrap CI, Holm-adjusted Wilcoxon p):")
        for r, (d, ci, _), pa in zip(refs, out, adj):
            print(f"     vs {r:9s} {d:+.4f}  [{ci[0]:+.4f}, {ci[1]:+.4f}]   p = {pa:.2e}")
            stats_out[r] = dict(mean_diff=d, ci95=ci, p_holm=float(pa))
        c2 = cfgs["haos2"]
        v = c2.get("v")
        print(f"  HAOS-2 tuned: kappa={c2.get('kappa')}, tau={c2.get('tau')}, beta={c2.get('beta')}, "
              f"level weights (top, L1, L2, L3) = {None if v is None else np.round(v, 3).tolist()}")
        results[setting] = dict(table={r[0]: r[2] for r in rows}, stats=stats_out, best_cf=best_cf,
                                tuned={m: jsonable(c) for m, c in cfgs.items()})
        if setting == "novel":
            # exploratory subgroups (stated in advance): short histories, long-tail targets
            valid_idx = np.where(st_t.valid["novel"])[0]
            hl = st_t.hlen[valid_idx]
            cold = hl <= np.percentile(hl, 33)
            sub = {m: {k: v_[cold] for k, v_ in per_user[m].items()} for m in per_user}
            print(f"\n  Subgroup A - short histories (<= {np.percentile(hl, 33):.0f} history check-ins, {int(cold.sum())} users), NDCG@10:")
            line = {m: float(sub[m]["NDCG@10"].mean()) for m in ("pop", "cos", "svd", "cov", "wp", "haos", "haos2")}
            print("     " + "   ".join(f"{m} {v_:.3f}" for m, v_ in line.items()))
            sa = {r: paired(sub, "haos2", r, rng) for r in (best_cf, "cov")}
            for r, (d, ci, pv) in sa.items():
                print(f"     HAOS-2 vs {r}: {d:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}] raw p = {pv:.2e}")
            tail_res = {m: evaluate(st_t, scores(st_t, tax, m, cfgs[m]), "tail") for m in ("pop", "cos", "svd", "cov", "wp", "haos", "haos2")}
            print(f"\n  Subgroup B - long-tail targets only (rarer half of categories; {int(st_t.valid['tail'].sum())} users), NDCG@10:")
            print("     " + "   ".join(f"{m} {tail_res[m]['NDCG@10'].mean():.3f}" for m in tail_res))
            sb = {r: paired(tail_res, "haos2", r, rng) for r in (best_cf, "cov")}
            for r, (d, ci, pv) in sb.items():
                print(f"     HAOS-2 vs {r}: {d:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}] raw p = {pv:.2e}")
            results["subgroups"] = dict(short_history=dict(means=line, vs=sa), long_tail=dict(
                means={m: float(tail_res[m]["NDCG@10"].mean()) for m in tail_res}, vs=sb))
            ex = explain_analysis(st_t, tax, "haos2", cfgs["haos2"], rng)
            results["explanations"] = ex
            print("\n  Explanation faithfulness, HAOS-2 top-1 novel recommendation ('because you visit X'):")
            for k, vv in ex.items():
                if k != "examples":
                    print(f"     {k}: {vv:.3f}" if isinstance(vv, float) else f"     {k}: {vv}")
            for e in ex["examples"]:
                print("     e.g.", e)
    suffix = f"_{tag}" if tag else ""
    json.dump(results, open(f"results_{name}{suffix}.json", "w"), indent=1, default=float)
    print(f"\nsaved results_{name}{suffix}.json   total {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "nyc", sys.argv[2] if len(sys.argv) > 2 else None)
