"""Figures for the HAOS paper (v3). Reads the results_*.json files; writes figures/fig*.png at 300 dpi."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams.update({"font.family": "Inter", "font.size": 8.5, "axes.edgecolor": "#666666", "axes.linewidth": 0.8,
                     "xtick.color": "#444444", "ytick.color": "#444444", "axes.labelcolor": "#222222",
                     "text.color": "#222222", "legend.frameon": False, "savefig.dpi": 300})
# one colour per method, used in every figure
COL = {"pop": "#9a9a9a", "wp": "#f47230", "haos2": "#257de0", "cov": "#00b894", "svd": "#f2a600"}
NAME = {"pop": "Popularity", "wp": "Wu-Palmer (original)", "haos2": "HAOS-2 (improved)", "cov": "Co-visit only",
        "svd": "SVD"}
UNI = [("nyc", ""), ("tky", ""), ("nyc", "_food"), ("tky", "_food"), ("nyc", "_leisure"), ("tky", "_leisure")]
ULAB = ["NYC\nall", "Tokyo\nall", "NYC\nfood", "Tokyo\nfood", "NYC\nleisure", "Tokyo\nleisure"]


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.grid(True, color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------- Fig 1: pipeline
def fig1():
    fig, ax = plt.subplots(figsize=(7.0, 2.35))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 34)
    ax.axis("off")
    boxes = [(1, "Ontology\n(category\nhierarchy)"), (21, "Knowledge base\n(check-ins,\nplaces)"),
             (41, "HAOS similarity\n(level weights\n+ co-visits)"),
             (61, "Ranked\ncategories\nor places"), (81, "Top item,\nits reason and\na deletion check")]
    w, h, y = 17, 14, 17
    for x, t in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.2", fc="#eef4fc",
                                    ec="#1b64be", lw=1.0))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=7.4, linespacing=1.3)
    for x, _ in boxes[:-1]:
        ax.add_patch(FancyArrowPatch((x + w + 0.6, y + h / 2), (x + w + 3.4, y + h / 2), arrowstyle="-|>",
                                     mutation_scale=9, color="#1b64be", lw=1.0))
    ax.add_patch(FancyBboxPatch((61, 0.6), 17, 11.2, boxstyle="round,pad=0.25,rounding_size=1.2", fc="#fff3e8",
                                ec="#c4561c", lw=1.0))
    ax.text(69.5, 6.2, "Demand forecast\n→ capacity penalty\n(Ooty case study)", ha="center", va="center",
            fontsize=7.0, linespacing=1.3)
    ax.add_patch(FancyArrowPatch((69.5, 12.1), (69.5, 16.7), arrowstyle="-|>", mutation_scale=9, color="#c4561c", lw=1.0))
    fig.savefig("figures/fig1_pipeline.png", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


# ---------------------------------------------------------------- Fig 2: main NDCG@10
def fig2():
    order = ["pop", "wp", "haos2", "cov", "svd"]
    vals = {m: [] for m in order}
    for c, t in UNI:
        T = json.load(open(f"results_{c}{t}.json"))["novel"]["table"]
        for m in order:
            vals[m].append(T[m]["NDCG@10"])
    plt.rcParams["hatch.color"] = "white"
    fig, ax = plt.subplots(figsize=(7.0, 2.7))
    bw = 0.16
    for i, m in enumerate(order):
        xs = [j + (i - 2) * bw for j in range(6)]
        ax.bar(xs, vals[m], bw, color=COL[m], edgecolor="white", linewidth=0.8, label=NAME[m],
               hatch="////" if m == "wp" else None)
    ax.set_xticks(range(6))
    ax.set_xticklabels(ULAB)
    ax.set_ylabel("NDCG@10, new categories")
    ax.set_ylim(0, 0.5)
    clean(ax)
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.13), fontsize=7.6, handlelength=1.4,
              columnspacing=1.2)
    fig.savefig("figures/fig2_main.png", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


# ---------------------------------------------------------------- Fig 3: learned level weights (corrected reading)
def fig3():
    rows = []
    for (c, t), lab in zip(UNI, ULAB):
        T = json.load(open(f"results_{c}{t}.json"))["novel"]["tuned"]
        nm = lab.replace("\n", " ")
        rows.append((f"{nm}, HAOS-2", T["haos2"]["v"], None))
        rows.append((f"{nm}, HAOS-1", T["haos"]["v"], T["haos"]["lam"]))
    rows = [r for r in rows if r[0].endswith("HAOS-2")] + [r for r in rows if r[0].endswith("HAOS-1")]
    seg = [("Top level (e.g. Food)", "#84b9f3"), ("Level 1 (e.g. Asian Restaurant)", "#338ced"),
           ("Level 2 (links only 2 pairs, e.g. Japanese\u2013Sushi)", "#1757ac"), ("Self only (cannot reach a new category)", "#d9d9d9")]
    plt.rcParams["hatch.color"] = "#a8a8a8"
    fig, ax = plt.subplots(figsize=(7.0, 3.3))
    for i, (lab, v, lam) in enumerate(rows):
        yy = len(rows) - 1 - i
        if lam == 0.0:
            ax.barh(yy, 1.0, 0.72, color="white", edgecolor="#b5b5b5", hatch="....", lw=0.6)
            ax.text(0.5, yy, "taxonomy switched off by tuning (λ = 0)", ha="center", va="center",
                    fontsize=7.2, color="#444444", bbox=dict(fc="white", ec="none", pad=1.0))
            continue
        left = 0.0
        for (sname, scol), w in zip(seg, v):
            if w > 0:
                ax.barh(yy, w, 0.72, left=left, color=scol, edgecolor="white", lw=0.8)
                if w >= 0.12:
                    ax.text(left + w / 2, yy, f"{w:.3g}".lstrip("0") if w < 1 else "1", ha="center", va="center",
                            fontsize=7, color="white" if scol != "#d9d9d9" else "#333333")
            left += w
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=7.6)
    ax.set_xlim(0, 1)
    ax.set_xlabel("learned weight v (the four weights sum to 1)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.axhline(5.5, color="#999999", lw=0.6, ls=(0, (3, 3)))
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, c in seg]
    ax.legend(handles, [s for s, _ in seg], ncol=2, loc="upper center", bbox_to_anchor=(0.4, 1.2), fontsize=7.2,
              handlelength=1.2, columnspacing=1.2)
    fig.savefig("figures/fig3_levels.png", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


# ---------------------------------------------------------------- Fig 4: new users (HAOS-2)
def fig4():
    a = json.load(open("results_audit.json"))["D"]
    ms = [3, 5, 10, 20]
    mk = {"pop": "o", "wp": "s", "haos2": "D", "cov": "^", "svd": "v"}
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.55))
    for ax, (city, title) in zip(axs, [("nyc", "New York"), ("tky", "Tokyo")]):
        for m in ["pop", "wp", "svd", "cov", "haos2"]:
            ys = [a[city][f"m={x}"]["ndcg"][m] for x in ms]
            ax.plot(ms, ys, marker=mk[m], ms=4.2, lw=1.4, color=COL[m], label=NAME[m],
                    zorder=3 if m == "haos2" else 2)
        ax.set_title(title, fontsize=8.8)
        ax.set_xticks(ms)
        ax.set_xlabel("check-ins known for the new user (m)")
        clean(ax)
    axs[0].set_ylabel("NDCG@10, new categories")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.07), fontsize=7.2, handlelength=1.6,
               columnspacing=1.2)
    fig.tight_layout(w_pad=2.0)
    fig.savefig("figures/fig4_cold.png", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


# ---------------------------------------------------------------- Fig 5: capacity simulation
def fig5():
    s = json.load(open("results_capacity_sim.json"))
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.7), sharey=True)
    for ax, (key, title) in zip(axs, [("month5_err+0%", "Simulated May (3,000 arrivals)"),
                                      ("month12_err+0%", "Simulated December (2,550 arrivals)")]):
        d = s[key]
        log = [p for p in d if p.startswith("Log")]
        ax.plot([d[p]["overflow"][0] for p in log], [d[p]["hit3"][0] for p in log], "-o", color="#257de0", ms=4,
                lw=1.4, label="Log-barrier, λ = 0.25 to 1")
        for p, lab in zip(log, ["0.25", "0.5", "0.75", "1"]):
            ax.annotate(lab, (d[p]["overflow"][0], d[p]["hit3"][0]), textcoords="offset points", xytext=(5, -2),
                        fontsize=6.6, color="#1757ac")
        for p, m, c in [("No capacity awareness", "s", "#9a9a9a"), ("Hard cut-off at 100%", "^", "#f47230"),
                        ("Hard cut-off at 85%", "v", "#00b894")]:
            hollow = p.endswith("85%")
            ax.plot(d[p]["overflow"][0], d[p]["hit3"][0], m, ms=7 if hollow else 6, label=p,
                    mfc="none" if hollow else c, mec=c, mew=1.4 if hollow else 1.0)
        ax.set_title(title, fontsize=8.6)
        ax.set_xlabel("overflow (share of visitors above capacity)")
        clean(ax)
        ax.xaxis.grid(True, color="#e6e6e6", lw=0.6)
    axs[0].set_ylabel("HR@3")
    axs[0].legend(fontsize=6.9, loc="lower right")
    fig.tight_layout(w_pad=1.5)
    fig.savefig("figures/fig5_capacity.png", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


if __name__ == "__main__":
    plt.rcParams["hatch.color"] = "white"
    plt.rcParams["hatch.linewidth"] = 0.6
    for f in (fig1, fig2, fig3, fig4, fig5):
        f()
    print("figures written")
