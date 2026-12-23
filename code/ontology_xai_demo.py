"""
Feasibility demo - ontology-based preference inference + path explanations + SHAP, for Ooty tourism.

IMPORTANT: every place attribute below (distance, rating, popularity, monthly crowd index) is an
ILLUSTRATIVE PLACEHOLDER and every user is SIMULATED. The goal is only to test whether the MECHANISM
works (can an ontology infer preferences across related categories, and can its reasoning be explained
next to SHAP?). It is NOT evidence of real-world accuracy.

Run:    python ontology_xai_demo.py
Needs:  numpy pandas scikit-learn rdflib shap
Output: results printed to the console + ooty_tourism_ontology.ttl (open it in Protege)
"""
import random
import re

import numpy as np
import pandas as pd
import shap
from rdflib import RDF, RDFS, Graph, Literal, Namespace
from sklearn.ensemble import GradientBoostingClassifier

EX = Namespace("http://example.org/ooty#")

# ------------------------------------------------------------------ 1. ONTOLOGY (class hierarchy)
TAXONOMY = {  # child -> parent   (is-a / rdfs:subClassOf)
    "Nature": "TourismResource", "Heritage": "TourismResource",
    "LocalProduce": "TourismResource", "Dining": "TourismResource",
    "WaterBody": "Nature", "Viewpoint": "Nature", "GardenPark": "Nature",
    "Lake": "WaterBody", "Waterfall": "WaterBody",
    "Peak": "Viewpoint", "ScenicPoint": "Viewpoint",
    "BotanicalGarden": "GardenPark", "Park": "GardenPark",
    "Museum": "Heritage", "Church": "Heritage", "Railway": "Heritage",
    "TeaFactory": "LocalProduce", "ChocolateShop": "LocalProduce",
    "EuropeanDining": "Dining", "IndianDining": "Dining",
    "ItalianRestaurant": "EuropeanDining", "ContinentalRestaurant": "EuropeanDining",
    "SouthIndianRestaurant": "IndianDining", "NorthIndianRestaurant": "IndianDining",
}
MID_CLASSES = ["WaterBody", "Viewpoint", "GardenPark", "Heritage", "LocalProduce",
               "EuropeanDining", "IndianDining"]

# (name, class, distance_km_from_town, rating, popularity 0-1)  <- ALL PLACEHOLDER VALUES
PLACES = [
    ("Ooty Lake", "Lake", 2, 4.1, 0.9), ("Pykara Lake", "Lake", 20, 4.3, 0.5),
    ("Emerald Lake", "Lake", 25, 4.3, 0.4), ("Avalanche Lake", "Lake", 28, 4.5, 0.5),
    ("Pykara Falls", "Waterfall", 20, 4.2, 0.5), ("Catherine Falls", "Waterfall", 32, 4.4, 0.4),
    ("Doddabetta Peak", "Peak", 9, 4.4, 1.0), ("Dolphins Nose", "ScenicPoint", 26, 4.5, 0.5),
    ("Lambs Rock", "ScenicPoint", 25, 4.3, 0.4), ("Pine Forest", "ScenicPoint", 7, 4.2, 0.7),
    ("Govt Botanical Garden", "BotanicalGarden", 2, 4.4, 1.0), ("Rose Garden", "Park", 1.5, 4.3, 0.9),
    ("Thread Garden", "Park", 3, 4.2, 0.6), ("Sims Park", "Park", 20, 4.4, 0.6),
    ("Tea Museum", "Museum", 9, 4.1, 0.6), ("Tribal Research Museum", "Museum", 6, 3.9, 0.3),
    ("St Stephens Church", "Church", 1, 4.3, 0.5), ("Nilgiri Mountain Railway", "Railway", 1, 4.6, 0.9),
    ("Tea Factory A", "TeaFactory", 8, 4.0, 0.5), ("Tea Factory B", "TeaFactory", 12, 4.1, 0.4),
    ("Chocolate Shop A", "ChocolateShop", 1, 4.2, 0.6), ("Chocolate Shop B", "ChocolateShop", 2, 4.0, 0.5),
    ("Italian Bistro A", "ItalianRestaurant", 1, 4.4, 0.6), ("Italian Bistro B", "ItalianRestaurant", 3, 4.2, 0.5),
    ("Continental Grill A", "ContinentalRestaurant", 12, 4.5, 0.5),
    ("Continental Grill B", "ContinentalRestaurant", 2, 4.1, 0.5),
    ("South Indian Mess A", "SouthIndianRestaurant", 1, 4.3, 0.7),
    ("South Indian Mess B", "SouthIndianRestaurant", 2, 4.0, 0.6),
    ("North Indian Dhaba A", "NorthIndianRestaurant", 3, 4.0, 0.5),
]
NAMES = [p[0] for p in PLACES]
LEAF = [p[1] for p in PLACES]
DIST = [p[2] for p in PLACES]
RATING = [p[3] for p in PLACES]
POP = [p[4] for p in PLACES]
IDX = {n: i for i, n in enumerate(NAMES)}
# month -> demand index 0-1. PLACEHOLDER: in the real system this comes from the GBM demand forecast.
CROWD = {1: .4, 2: .45, 3: .6, 4: .9, 5: 1.0, 6: .7, 7: .3, 8: .3, 9: .35, 10: .6, 11: .4, 12: .85}


def uri(name):
    return EX[re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")]


def build_ontology(path="ooty_tourism_ontology.ttl"):
    g = Graph()
    g.bind("ex", EX)
    for child, parent in TAXONOMY.items():
        g.add((EX[child], RDFS.subClassOf, EX[parent]))
    for name, leaf, dist, rating, _ in PLACES:
        g.add((uri(name), RDF.type, EX[leaf]))
        g.add((uri(name), RDFS.label, Literal(name)))
        g.add((uri(name), EX.distanceKm, Literal(dist)))
        g.add((uri(name), EX.rating, Literal(rating)))
    g.serialize(path, format="turtle")
    return g


G = build_ontology()

# ------------------------------------------------------------------ 2. REASONING over the ontology
_chain_cache = {}


def chain(cls):
    """cls -> [cls, parent, grandparent, ..., TourismResource], read from the RDF graph."""
    if cls not in _chain_cache:
        out = [cls]
        while True:
            parents = list(G.objects(EX[out[-1]], RDFS.subClassOf))
            if not parents:
                break
            out.append(str(parents[0]).split("#")[-1])
        _chain_cache[cls] = out
    return _chain_cache[cls]


def lca(a, b):
    anc_b = set(chain(b))
    return next(x for x in chain(a) if x in anc_b)


def wu_palmer(a, b):
    """Semantic similarity of two classes in the taxonomy (Wu & Palmer, 1994). 1 = same class."""
    return 2 * len(chain(lca(a, b))) / (len(chain(a)) + len(chain(b)))


def why(history, cand, month=None):
    """Human-readable reasoning path: which past visit supports this recommendation and why."""
    lc = LEAF[cand]
    best = max(history, key=lambda h: wu_palmer(LEAF[h], lc))
    if LEAF[best] == lc:
        txt = f"you visited {NAMES[best]} - same type ({lc})"
    else:
        s = wu_palmer(LEAF[best], lc)
        txt = (f"you visited {NAMES[best]} ({LEAF[best]}); {LEAF[best]} and {lc} are both kinds of "
               f"{lca(LEAF[best], lc)} (similarity {s:.2f})")
    if DIST[cand] >= 10:
        txt += f"; note: {DIST[cand]:g} km away"
    if month and CROWD[month] * POP[cand] >= 0.7:
        txt += f"; expect crowds this month (demand index {CROWD[month] * POP[cand]:.2f})"
    return txt


def inferred_interests(history, top=3):
    sc = {c: np.mean([wu_palmer(LEAF[h], c) for h in history]) for c in MID_CLASSES}
    return sorted(sc.items(), key=lambda kv: -kv[1])[:top]


# ------------------------------------------------------------------ 3. SIMULATED USERS (latent taste)
PERSONAS = {  # hidden preference over mid-level classes - the system never sees this
    "NatureWater": {"WaterBody": .55, "Viewpoint": .30, "GardenPark": .15},
    "Heritage": {"Heritage": .65, "LocalProduce": .25, "GardenPark": .10},
    "EuropeanFoodie": {"EuropeanDining": .60, "GardenPark": .20, "Heritage": .20},
    "GardenRelax": {"GardenPark": .55, "LocalProduce": .20, "Viewpoint": .25},
    "Explorer": {"Viewpoint": .45, "WaterBody": .25, "Heritage": .30},
}


def members(mid):
    return [i for i in range(len(PLACES)) if mid in chain(LEAF[i])]


def sample_user(rng):
    persona = rng.choice(list(PERSONAS))
    w = PERSONAS[persona]
    visits = []
    while len(visits) < 12:
        if rng.random() < 0.12:                      # 12% random "noise" visits
            pool = list(range(len(PLACES)))
        else:
            pool = members(rng.choices(list(w), weights=list(w.values()))[0])
        pool = [i for i in pool if i not in visits]
        if not pool:
            continue
        # mild realism: nearer and better-rated places are somewhat more likely; crowd has NO effect
        wts = [np.exp(-DIST[i] / 30) * (RATING[i] / 4) ** 3 for i in pool]
        visits.append(rng.choices(pool, weights=wts)[0])
    return persona, visits[:8], visits[8:]           # 8 = known history, 4 = held-out future visits


def candidate_features(history, month):
    rows = []
    for c in range(len(PLACES)):
        if c in history:
            continue
        sims = [wu_palmer(LEAF[h], LEAF[c]) for h in history]
        rows.append(dict(
            cand=c,
            onto_mean=np.mean(sims),     # overall taste match
            onto_max=np.max(sims),       # "this is like the place you already liked" (what the explanation cites)
            leaf_match=sum(LEAF[h] == LEAF[c] for h in history),
            dist_km=DIST[c], rating=RATING[c], demand=CROWD[month], popularity=POP[c]))
    return rows


def make_dataset(seed, n_users=800):
    rng = random.Random(seed)
    rows, meta = [], {}
    for u in range(n_users):
        persona, hist, test = sample_user(rng)
        month = rng.randint(1, 12)
        meta[u] = (persona, hist, test, month)
        for r in candidate_features(hist, month):
            rows.append(dict(user=u, y=int(r["cand"] in test), **r))
    return pd.DataFrame(rows), meta


# ------------------------------------------------------------------ 4. EVALUATION
def eval_rank(te, score):
    """HitRate@3 (any held-out place in top 3) and Recall@5, averaged over users."""
    s = pd.Series(np.asarray(score), index=te.index)
    hit3, rec5 = [], []
    for _, g in te.groupby("user"):
        order = s[g.index].sort_values(ascending=False, kind="stable").index
        ys = te.loc[order, "y"].to_numpy()
        hit3.append(ys[:3].max())
        rec5.append(ys[:5].sum() / ys.sum())
    return np.mean(hit3), np.mean(rec5)


GBM_NO_ONTO = ["leaf_match", "dist_km", "rating", "demand"]
GBM_ONTO = ["onto_mean", "onto_max", "dist_km", "rating", "demand"]


def run(seed):
    df, meta = make_dataset(seed)
    tr, te = df[df.user < 600], df[df.user >= 600].copy()
    rng = np.random.default_rng(seed)
    res = {
        "Random": eval_rank(te, rng.random(len(te))),
        "Popularity": eval_rank(te, te.popularity + 0.01 * te.rating),
        "Leaf-match (no ontology)": eval_rank(te, te.leaf_match + 0.01 * te.rating),
        "Ontology sim (mean)": eval_rank(te, te.onto_mean + 1e-4 * te.rating),
        "Ontology sim (max)": eval_rank(te, te.onto_max + 1e-3 * te.rating),
    }
    models = {}
    for name, cols in [("GBM without ontology", GBM_NO_ONTO), ("GBM + ontology", GBM_ONTO)]:
        m = GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, max_depth=3,
                                       min_samples_leaf=30, subsample=0.8, random_state=seed)
        m.fit(tr[cols], tr.y)
        te[name] = m.predict_proba(te[cols])[:, 1]
        res[name] = eval_rank(te, te[name])
        models[name] = m
    return res, models, te, meta


def shap_values(model, X):
    sv = shap.TreeExplainer(model).shap_values(X)
    sv = np.asarray(sv[1] if isinstance(sv, list) else sv)
    return sv[:, :, 1] if sv.ndim == 3 else sv


def main():
    print("=" * 78)
    print("ONTOLOGY + SHAP FEASIBILITY DEMO  (simulated users, placeholder POI data)")
    print("=" * 78)
    print(f"Ontology: {len(TAXONOMY)} classes, {len(PLACES)} places -> saved to ooty_tourism_ontology.ttl\n")

    # ---- A. ranking quality over 5 simulation seeds
    all_res = []
    for seed in range(5):
        res, models, te, meta = run(seed)
        all_res.append(res)
        if seed == 0:
            m0, te0, meta0 = models["GBM + ontology"], te, meta
    print("A) Ranking quality on held-out visits (mean +- std over 5 simulation seeds)")
    print(f"   {'method':28s} {'HitRate@3':>14s} {'Recall@5':>14s}")
    for k in all_res[0]:
        h = np.array([r[k][0] for r in all_res])
        rc = np.array([r[k][1] for r in all_res])
        print(f"   {k:28s} {h.mean():8.3f}+-{h.std():.3f} {rc.mean():8.3f}+-{rc.std():.3f}")

    # ---- B. SHAP on the GBM that uses the ontology feature
    sv = shap_values(m0, te0[GBM_ONTO])
    imp = pd.Series(np.abs(sv).mean(axis=0), index=GBM_ONTO).sort_values(ascending=False)
    print("\nB) Global SHAP importance of the GBM + ontology model (mean |SHAP|, log-odds)")
    for f, v in imp.items():
        print(f"   {f:10s} {v:.3f}")
    print(f"   sanity check: simulated users ignore demand, so its SHAP should be ~0 -> it is "
          f"{imp['demand'] / imp.max():.0%} of the top feature's")

    # ---- C. do ontology reasoning and SHAP agree?
    te0 = te0.reset_index(drop=True)
    agree, n = 0, 0
    for u, g in te0.groupby("user"):
        top = g["GBM + ontology"].idxmax()
        top_feat = GBM_ONTO[int(np.argmax(sv[top]))]
        agree += top_feat in ("onto_mean", "onto_max")
        n += 1
    print(f"\nC) Consistency check: for the #1 recommendation, SHAP's strongest driver is an ontology")
    print(f"   similarity feature (i.e. agrees with the ontology reasoning path) for {agree}/{n} users = {agree / n:.0%}")
    print("   (when they disagree, the combined explanation surfaces the extra driver, e.g. distance)")

    # ---- D. one simulated user, full explanation
    u = next(u for u in te0.user.unique() if meta0[u][0] == "NatureWater")
    persona, hist, test, month = meta0[u]
    g = te0[te0.user == u].sort_values("GBM + ontology", ascending=False).head(3)
    print(f"\nD) Example user (hidden persona: {persona}; trip month: {month})")
    print("   History :", ", ".join(NAMES[h] for h in hist))
    print("   Inferred interests (ontology):", ", ".join(f"{c} {s:.2f}" for c, s in inferred_interests(hist)))
    for rank, (i, r) in enumerate(g.iterrows(), 1):
        c = int(r.cand)
        contrib = ", ".join(f"{f} {v:+.2f}" for f, v in zip(GBM_ONTO, sv[i]))
        hit = " [was actually visited]" if c in test else ""
        print(f"   #{rank} {NAMES[c]}{hit}\n       why (ontology): {why(hist, c, month)}\n       why (SHAP)    : {contrib}")

    # ---- E. maam's restaurant example, moved to Ooty
    hist = [IDX["Italian Bistro A"], IDX["Ooty Lake"], IDX["Rose Garden"]]
    month = 11
    cf = pd.DataFrame(candidate_features(hist, month))
    cf = cf[cf.cand.isin([IDX[n] for n in ["Italian Bistro B", "Continental Grill A", "Continental Grill B",
                                          "South Indian Mess A", "North Indian Dhaba A"]])].copy()
    cf["score"] = m0.predict_proba(cf[GBM_ONTO])[:, 1]
    print("\nE) Restaurant example: user keeps visiting Italian places, now looks for dinner")
    print("   History:", ", ".join(NAMES[h] for h in hist))
    for _, r in cf.sort_values("score", ascending=False).iterrows():
        c = int(r.cand)
        print(f"   {NAMES[c]:22s} GBM {r.score:.2f} | closest-visit sim {r.onto_max:.2f} | {DIST[c]:>4g} km | {why(hist, c, month)}")
    print("\nOntology saved: ooty_tourism_ontology.ttl")


if __name__ == "__main__":
    main()
