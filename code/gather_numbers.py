"""Collects every number the paper's tables use into paper_numbers.json (read by build_paper.js).
All values come from the results_*.json files written by the experiment scripts."""
import json

import numpy as np

import haos_experiment as H

U6 = [("nyc", "", "NYC (all)"), ("tky", "", "Tokyo (all)"), ("nyc", "_food", "NYC (food)"),
      ("tky", "_food", "Tokyo (food)"), ("nyc", "_leisure", "NYC (leisure)"), ("tky", "_leisure", "Tokyo (leisure)")]
KEY = {"": "all", "_food": "food", "_leisure": "leisure"}


def holm(ps):
    return [float(x) for x in H.holm(np.asarray(ps))]


out = {}
main = {f"{c}{t}": json.load(open(f"results_{c}{t}.json")) for c, t, _ in U6}

# data sizes (Table 3) incl. attractions
sizes = []
for c, t, lab in U6:
    r = main[f"{c}{t}"]
    sizes.append([lab, r["users"], r["checkins"], r["categories"]])
for c, lab in (("nyc", "NYC (attractions)*"), ("tky", "Tokyo (attractions)*")):
    r = json.load(open(f"results_extra_{c}_attractions.json"))
    sizes.append([lab, r["users"], r["checkins"], r["categories"]])
out["sizes"] = sizes

# main NDCG@10 (Table 4)
M4 = ["pop", "cos", "svd", "cov", "wp", "lin", "lvl", "haos", "haos2"]
out["main"] = [[lab] + [main[f"{c}{t}"]["novel"]["table"][m]["NDCG@10"] for m in M4] for c, t, lab in U6]
out["main_cols"] = M4

# stats (Table 5)
st = []
for c, t, lab in U6:
    S = main[f"{c}{t}"]["novel"]["stats"]
    best = main[f"{c}{t}"]["novel"]["best_cf"]
    st.append(dict(label=lab, wp=S["wp"], best=best, bestcf=S.get(best, S["cov"]), cov=S["cov"], haos=S["haos"]))
out["stats"] = st

# confusion metrics (Table 6) + Holm over six universes for sensitivity
A = json.load(open("results_audit.json"))
conf = []
ps = []
for c, t, lab in U6:
    k = f"{c}/{KEY[t]}"
    conf.append(dict(label=lab, wp=A["A"][k]["wp"], haos2=A["A"][k]["haos2"], pop=A["A"][k]["pop"],
                     cov=A["A"][k]["cov"], svd=A["A"][k]["svd"]))
    ps.append(A["A"][k]["p_sensitivity_haos2_vs_wp_raw"])
for row, p in zip(conf, holm(ps)):
    row["p_sens_holm6"] = p
out["confusion"] = conf

# ablation + induced hierarchy (Table 7)
ab = []
for c, t, lab in U6:
    k = f"{c}/{KEY[t]}"
    b, e = A["B"][k], A["E"][k]
    ab.append(dict(label=lab, haos2=b["haos2"], notax=b["haos2_no_taxonomy"], d_notax=b["diff"], p_notax=b["p_holm6"],
                   p_notax_raw=b["p_raw"], induced=e["haos2_induced"], d_ind=e["diff_vs_foursquare"],
                   p_ind=e["p_vs_foursquare_holm12"], d_ind_cov=e["diff_vs_cov"], p_ind_cov=e["p_vs_cov_holm12"],
                   v_induced=e["cfg_induced"]["v"], groups=e["groups_per_level_induced"]))
out["ablation"] = ab

# new users with HAOS-2 (Table 8)
cold = []
for city, lab in (("nyc", "NYC"), ("tky", "Tokyo")):
    tuned = json.load(open(f"results_cold_{city}.json"))
    for m in (3, 5, 10, 20):
        d = A["D"][city][f"m={m}"]
        cold.append(dict(city=lab, m=m, ndcg=d["ndcg"], best_cf=d["best_cf"], vs=d["haos2_vs"],
                         v=tuned[f"m={m}"]["tuned"]["haos2"]["v"], n_test=None))
out["cold"] = cold

# explanation checks (Table 9)
rbo = json.load(open("results_rbo.json"))
ex = []
for c, t, lab in U6:
    k = f"{c}/{KEY[t]}"
    f = A["C"][k]
    r = rbo[k]
    ex.append(dict(label=lab, users=f["users"], cited=f["cited_bigger"], ratio=f["median_drop_ratio"],
                   leaves=f["leaves_top10"], tax=f["tax_supported"], rbo_users=r["users"],
                   faith=r["faith"]["mean"], rand=r["faith_rand"]["mean"], top1_faith=r["top1_faith"]["mean"],
                   cov=r["vs_cov"]["mean"], top1_cov=r["top1_cov"]["mean"], wp=r["vs_wp"]["mean"],
                   top1_wp=r["top1_wp"]["mean"]))
out["explain"] = ex

# Tax-SVD + attractions (Tables 10a/10b): Holm over the 24 comparisons
UX = ["nyc_all", "tky_all", "nyc_food", "tky_food", "nyc_leisure", "tky_leisure", "nyc_attractions", "tky_attractions"]
LX = ["NYC (all)", "Tokyo (all)", "NYC (food)", "Tokyo (food)", "NYC (leisure)", "Tokyo (leisure)",
      "NYC (attractions)*", "Tokyo (attractions)*"]
rows, raw = [], []
for u in UX:
    r = json.load(open(f"results_extra_{u}.json"))
    rows.append(r)
    raw += [r["tsvd_vs_svd"][2], r["haos2_vs_tsvd"][2], r["haos2_vs_cov"][2]]
adj = holm(raw)
tx = []
for i, (u, lab, r) in enumerate(zip(UX, LX, rows)):
    tx.append(dict(label=lab, users=r["users"], cats=r["categories"], ndcg=r["ndcg10"],
                   tsvd_svd=[r["tsvd_vs_svd"][0], adj[3 * i]], h2_tsvd=[r["haos2_vs_tsvd"][0], adj[3 * i + 1]],
                   h2_cov=[r["haos2_vs_cov"][0], adj[3 * i + 2]]))
out["taxsvd"] = tx

# capacity simulation (Table 11)
cap = json.load(open("results_capacity_sim.json"))
out["capacity"] = cap

# subgroup / all-setting numbers used in Section 5.7
sub = {}
for c, t, lab in U6:
    r = main[f"{c}{t}"]
    T = r["all"]["table"]
    sub[lab] = dict(freq=T["freq"]["NDCG@10"], haos=T["haos"]["NDCG@10"],
                    best_gain=max(T[m]["NDCG@10"] - T["freq"]["NDCG@10"] for m in T if m != "freq"),
                    short=r["subgroups"]["short_history"]["vs"]["cov"], tail=r["subgroups"]["long_tail"]["means"])
out["sub"] = sub

# Wu-Palmer drawback example (Table 2): Italian Restaurant vs others, NYC histories (first 80% of each timeline)
nodes = H.load_hierarchy()
users, cats, _, _ = H.load_data("nyc", nodes)
tax = H.taxonomy_matrices(nodes, cats)
stg = H.Stage(users, len(cats), 0.8, 1.0)
idx = {n: i for i, n in enumerate(tax["names"])}
it = idx["Italian Restaurant"]
ex2 = []
for name in ["French Restaurant", "American Restaurant", "Steakhouse", "Burger Joint", "Pizza Place",
             "Coffee Shop", "Fast Food Restaurant", "Japanese Restaurant", "Sushi Restaurant", "Bar", "Park"]:
    j = idx[name]
    path = " > ".join(dict.fromkeys(nodes[p]["name"] for p in tax["paths"][j]))
    ex2.append([name, path, float(tax["WP"][it, j]), float(stg.Sraw[it, j]), int(stg.C[it, j])])
out["italian"] = ex2

json.dump(out, open("paper_numbers.json", "w"), indent=1, default=float)
print("saved paper_numbers.json")
print("tail NYC-food wp/haos2:", sub["NYC (food)"]["tail"]["wp"], sub["NYC (food)"]["tail"]["haos2"])
print("sens Holm6:", [round(r["p_sens_holm6"], 8) for r in conf])
for r in ex2:
    print(r)
