"""Figures for the ESE 6800 report, computed from the held-out test rows and the Modal timing files.
Usage: python plot_results.py <modal_out folder> <output folder>
"""
import json, math, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.metrics import roc_auc_score

SRC, OUT = sys.argv[1], sys.argv[2]
ROWSD = f"{SRC}/rows_dl/rows"
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------- style (reference palette, light mode)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
DENSE = "#4d4d4d"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 300,
    "pdf.fonttype": 42, "ps.fonttype": 42})

def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(f"{OUT}/{name}.{ext}", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

# ---------------------------------------------------------------- data
CFG = {"Full model": "dense", "FastJEV 6": "fastjev_6", "FastJEV 8": "fastjev_8", "FastJEV 11": "fastjev_11",
       "FastJEV-J 13": "fastjev_j_13_our_calib", "FastJEV 6 + comp": "fastjev_6_our_hooks_comp",
       "FastJEV 6 + prefix": "fastjev_6_prefix", "FastJEV 6 + prefix + comp": "fastjev_6_prefix_comp",
       "FastJEV 8 + prefix + comp": "fastjev_8_prefix_comp", "D": "tien_ranked_6_prefix_comp",
       "F": "tien_ranked_8_prefix_comp", "Ranked 8 + prefix": "tien_ranked_8_prefix"}
EXPL = {"Full model": "dense", "FastJEV 6": "FastJEV 6", "FastJEV 8": "FastJEV 8", "FastJEV 11": "FastJEV 11",
        "FastJEV-J 13": "FastJEV-J 13 [our calib]", "FastJEV 6 + comp": "FastJEV 6 [our hooks] +comp",
        "FastJEV 6 + prefix": "FastJEV 6 +prefix", "FastJEV 6 + prefix + comp": "FastJEV 6 +prefix +comp",
        "FastJEV 8 + prefix + comp": "FastJEV 8 +prefix +comp", "D": "Tien ranked 6 +prefix +comp",
        "F": "Tien ranked 8 +prefix +comp", "Ranked 8 + prefix": "Tien ranked 8 +prefix"}
PREFIX = {"FastJEV 6 + prefix", "FastJEV 6 + prefix + comp", "FastJEV 8 + prefix + comp", "D", "F", "Ranked 8 + prefix"}
COMP = {"FastJEV 6 + comp", "FastJEV 6 + prefix + comp", "FastJEV 8 + prefix + comp", "D", "F"}
color = lambda n: DENSE if n == "Full model" else (ORANGE if n in PREFIX else BLUE)

load = lambda s, t: {json.loads(l)["id"]: json.loads(l) for l in open(f"{ROWSD}/{s}__{t}.jsonl")}
ROWS = {(n, t): load(s, t) for n, s in CFG.items() for t in ("test_ai2d", "test_pope", "cal_ai2d", "cal_pope")}
EX = json.load(open(f"{SRC}/explore_test.json"))
CATS = json.load(open(f"{SRC}/pope_categories.json"))
pred = lambda p: max(p, key=p.get)
pyes = lambda r: r["p"]["yes"] / (r["p"]["yes"] + r["p"]["no"])

def offset_rows(rows, b):
    out = {}
    for i, r in rows.items():
        p = dict(r["p"]); s_ = p["yes"] + p["no"]; y = min(max(p["yes"] / max(s_, 1e-12), 1e-9), 1 - 1e-9)
        y2 = 1 / (1 + math.exp(-(math.log(y / (1 - y)) + b))); p["yes"], p["no"] = s_ * y2, s_ * (1 - y2)
        out[i] = {**r, "p": p}
    return out

def fit_offset(rows):
    grid = np.linspace(-3, 3, 121)
    nll = [np.mean([-math.log(max(r["p"].get(r["gold"], 0.0), 1e-12)) for r in offset_rows(rows, b).values()]) for b in grid]
    return float(grid[int(np.argmin(nll))])

def lf_offset(rows):
    m = np.mean([pyes(r) for r in rows.values()]); return float(-math.log(m / (1 - m)))

correct = lambda rows, ids: np.array([pred(rows[i]["p"]) == rows[i]["gold"] for i in ids], float)
acc = lambda rows: 100 * np.mean([pred(r["p"]) == r["gold"] for r in rows.values()])
auc = lambda rows: 100 * roc_auc_score([r["gold"] == "yes" for r in rows.values()], [pyes(r) for r in rows.values()])

OFF = {n: fit_offset(ROWS[(n, "cal_pope")]) for n in CFG}
POPE_BC = {n: offset_rows(ROWS[(n, "test_pope")], OFF[n]) for n in CFG}
POPE_LF = {n: offset_rows(ROWS[(n, "test_pope")], lf_offset(ROWS[(n, "cal_pope")])) for n in CFG}
POPE_LFT = {n: offset_rows(ROWS[(n, "test_pope")], lf_offset(ROWS[(n, "test_pope")])) for n in CFG}
SPEED = {n: EX["table"][EXPL[n]]["speed_mean"] for n in CFG}
KSPEED = {n: EX["table"][EXPL[n]]["kernel_speedup"] for n in CFG}

B, RNG = 5000, np.random.default_rng(0)
def boot(a, b):
    n = len(a); idx = RNG.integers(0, n, (B, n))
    d = 100 * (a[idx].mean(1) - b[idx].mean(1))
    return 100 * (a.mean() - b.mean()), np.percentile(d, 2.5), np.percentile(d, 97.5)
def d_acc(ra, rb):
    ids = [i for i in ra if i in rb]; return boot(correct(ra, ids), correct(rb, ids))
def d_auc(ra, rb, Bn=1000):
    ids = [i for i in ra if i in rb]; y = np.array([ra[i]["gold"] == "yes" for i in ids])
    sa = np.array([pyes(ra[i]) for i in ids]); sb = np.array([pyes(rb[i]) for i in ids])
    g = np.random.default_rng(1); ds = []
    for _ in range(Bn):
        ix = g.integers(0, len(ids), len(ids))
        ds.append(100 * (roc_auc_score(y[ix], sa[ix]) - roc_auc_score(y[ix], sb[ix])))
    return 100 * (roc_auc_score(y, sa) - roc_auc_score(y, sb)), np.percentile(ds, 2.5), np.percentile(ds, 97.5)

summary = {}

# ================================================================ Fig 1: speed vs accuracy (held-out, T4)
SHORT = {"Full model": "Full model", "FastJEV 6": "FastJEV 6", "FastJEV 8": "FastJEV 8", "FastJEV 11": "FastJEV 11",
         "FastJEV-J 13": "FastJEV-J 13", "FastJEV 6 + prefix": "FastJEV 6 +P", "FastJEV 8 + prefix + comp": "FastJEV 8 +P +C",
         "D": "D", "F": "F"}
# label offsets in points, per panel: (dx, dy, ha)
POS = [{"Full model": (5, -2, "left"), "FastJEV 6": (0, -10, "center"), "FastJEV 8": (-5, 3, "right"),
        "FastJEV 11": (0, 6, "center"), "FastJEV 6 + prefix": (0, -11, "center"), "D": (-6, 4, "right"),
        "FastJEV 8 + prefix + comp": (0, -11, "center"), "F": (-6, 2, "right")},
       {"Full model": (0, -11, "center"), "FastJEV 6": (-6, 0, "right"), "FastJEV 8": (-5, 3, "right"),
        "FastJEV 11": (-5, -9, "right"), "FastJEV-J 13": (4, -10, "left"), "FastJEV 6 + prefix": (5, 4, "left"),
        "D": (-6, 0, "right"), "FastJEV 8 + prefix + comp": (0, -12, "center"), "F": (0, 6, "center")}]
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7))
metrics = [("AI2D accuracy (%)", lambda n: acc(ROWS[(n, "test_ai2d")])),
           ("POPE AUC (%), threshold-free", lambda n: auc(ROWS[(n, "test_pope")]))]
arrows = [("FastJEV 6", "FastJEV 6 + prefix"), ("FastJEV 8", "FastJEV 8 + prefix + comp")]
show = list(SHORT)
for k, (ax, (lab, f)) in enumerate(zip(axes, metrics)):
    vals = {n: f(n) for n in show}
    summary[lab] = vals
    for a, b in arrows:
        ax.annotate("", xy=(SPEED[b], vals[b]), xytext=(SPEED[a], vals[a]),
                    arrowprops=dict(arrowstyle="-|>", color="#9c9c9c", lw=0.8, shrinkA=4, shrinkB=4, mutation_scale=7))
    for n in show:
        y = vals[n]
        if k == 0 and n == "FastJEV-J 13":   # 43.8: drawn at the floor
            ax.scatter(SPEED[n], 57.0, marker="v", s=26, color=color(n), edgecolor="white", lw=0.8, zorder=3)
            ax.annotate(f"FastJEV-J 13 ({y:.1f}, off scale)", (SPEED[n], 57.0), xytext=(0, 6), textcoords="offset points",
                        fontsize=6.3, color=INK2, ha="center")
            continue
        ax.scatter(SPEED[n], y, s=30 if n in ("D", "F") else 26, color=color(n), edgecolor="white", lw=0.8, zorder=3,
                   marker="D" if n in ("D", "F") else "o")
        dx, dy, ha = POS[k].get(n, (4, 3, "left"))
        ax.annotate(SHORT[n], (SPEED[n], y), xytext=(dx, dy), textcoords="offset points", fontsize=6.3,
                    color=INK if n in ("D", "F") else INK2, ha=ha, va="center" if dy == 0 or abs(dy) < 4 else "baseline")
    ax.set_title(lab, loc="left"); ax.set_xlim(0.97, 1.32)
axes[0].set_ylim(56.6, 62.2); axes[1].set_ylim(93.4, 94.3)
for ax in axes: ax.set_xlabel("Speedup over the full model (T4, wall-clock)")
handles = [Line2D([], [], marker="o", ls="", color=DENSE, mec="white", label="Full model"),
           Line2D([], [], marker="o", ls="", color=BLUE, mec="white", label="Branches only (FastJEV)"),
           Line2D([], [], marker="o", ls="", color=ORANGE, mec="white", label="Prefix + branches"),
           Line2D([], [], marker="D", ls="", color=ORANGE, mec="white", label="Pre-registered D, F"),
           Line2D([], [], color="#9c9c9c", lw=0.8, marker=">", markersize=3, label="same mask, add prefix skipping")]
fig.legend(handles=handles, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.07), handletextpad=0.3, columnspacing=1.0)
fig.tight_layout(w_pad=1.2)
save(fig, "fig_speed_accuracy_test")

# ================================================================ Fig 2: four GPUs
GPUS = [("T4", None), ("L4", "regime_l4.json"), ("A10", "regime_a10.json"), ("A100", "regime_a100sxm440gb.json")]
GCOL = [BLUE, ORANGE, AQUA, YELLOW]
G_CFG = ["FastJEV 6", "FastJEV 11", "FastJEV 6 + prefix", "FastJEV 8 + prefix + comp", "F"]
wall, kern = {}, {}
for g, f in GPUS:
    if f is None:
        wall[g] = {n: SPEED[n] for n in G_CFG}; kern[g] = {n: KSPEED[n] for n in G_CFG}
    else:
        r = json.load(open(f"{SRC}/{f}"))
        wall[g] = {n: float(np.mean(list(r["speed"][EXPL[n]].values()))) for n in G_CFG}
        kern[g] = {n: r["profile"]["dense"]["gpu_ms"] / r["profile"][EXPL[n]]["gpu_ms"] for n in G_CFG}
summary["gpus_wall"], summary["gpus_kernel"] = wall, kern
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.3), sharey=True)
x = np.arange(len(G_CFG)); w = 0.19
for ax, data, title in ((axes[0], wall, "Wall-clock speedup"), (axes[1], kern, "GPU kernel-time speedup")):
    for k, (g, _) in enumerate(GPUS):
        v = [data[g][n] - 1 for n in G_CFG]
        ax.bar(x + (k - 1.5) * w, v, w * 0.9, bottom=1, color=GCOL[k], label=g, edgecolor="white", lw=0.5)
    ax.axhline(1, color=INK2, lw=0.6)
    ax.set_xticks(x, [n.replace(" + prefix + comp", "\n+prefix\n+comp").replace(" + prefix", "\n+prefix") for n in G_CFG])
    ax.set_title(title, loc="left"); ax.grid(axis="x", visible=False)
    ax.axvspan(1.5, 4.5, color="#fbe3d6", alpha=0.45, lw=0, zorder=0)
axes[0].set_ylabel("× over the full model"); axes[0].set_ylim(0.95, 1.38)
axes[0].text(1.55, 1.355, "skipped in prefix + branches", fontsize=6.5, color=INK2)
axes[0].text(-0.45, 1.355, "branches only", fontsize=6.5, color=INK2)
axes[1].legend(loc="upper left", ncol=4, bbox_to_anchor=(0.0, 1.0), handlelength=1, columnspacing=0.8)
fig.tight_layout(w_pad=1.0)
save(fig, "fig_four_gpus")

# ================================================================ Fig 3: paired differences (forest plot)
rows_ai2d = lambda n: ROWS[(n, "test_ai2d")]
COMPS = [("Pre-registered", "D − FastJEV 11 (primary)", "D", "FastJEV 11"),
         ("Pre-registered", "D − FastJEV-J 13 (primary)", "D", "FastJEV-J 13"),
         ("Pre-registered", "F − FastJEV 6 (secondary)", "F", "FastJEV 6"),
         ("Exploratory", "FastJEV 6 +prefix − FastJEV 6", "FastJEV 6 + prefix", "FastJEV 6"),
         ("Exploratory", "FastJEV 8 +prefix +comp − FastJEV 6", "FastJEV 8 + prefix + comp", "FastJEV 6"),
         ("Exploratory", "D − FastJEV 6 +prefix +comp (ranking, 6)", "D", "FastJEV 6 + prefix + comp"),
         ("Exploratory", "F − FastJEV 8 +prefix +comp (ranking, 8)", "F", "FastJEV 8 + prefix + comp"),
         ("Exploratory", "F − ranked 8 +prefix (compensation)", "F", "Ranked 8 + prefix")]
res = {lab: {"AI2D": d_acc(rows_ai2d(a), rows_ai2d(b)), "POPE": d_acc(POPE_BC[a], POPE_BC[b])} for _, lab, a, b in COMPS}
summary["paired"] = res
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9), sharey=True)
ys = np.arange(len(COMPS))[::-1]
for ax, ds, lim in ((axes[0], "AI2D", (-3.2, 3.6)), (axes[1], "POPE", (-1.0, 3.3))):
    ax.axvline(0, color=INK2, lw=0.7)
    if ds == "POPE": ax.axvspan(-1.0, 0, color="#f2f2f2", zorder=0, lw=0)
    for y, (grp, lab, a, b) in zip(ys, COMPS):
        m, lo, hi = res[lab][ds]
        c = ORANGE if grp == "Pre-registered" else BLUE
        if hi > lim[1]:
            ax.annotate(f"{m:+.1f} [{lo:+.1f}, {hi:+.1f}] →", (lim[1] - 0.05, y), ha="right", va="center", fontsize=6.3, color=c)
            continue
        ax.plot([lo, hi], [y, y], color=c, lw=1.6, solid_capstyle="round")
        ax.scatter(m, y, s=22, color=c, edgecolor="white", lw=0.8, zorder=3)
    ax.set_xlim(*lim); ax.set_title(f"Δ {ds} accuracy (points)" + (", bias-corrected" if ds == "POPE" else ""), loc="left")
    ax.grid(axis="y", visible=False)
axes[0].set_yticks(ys, [lab for _, lab, _, _ in COMPS])
axes[0].axhline(4.5, color=GRID, lw=0.8); axes[1].axhline(4.5, color=GRID, lw=0.8)

handles = [Line2D([], [], color=ORANGE, lw=1.6, marker="o", mec="white", label="Pre-registered"),
           Line2D([], [], color=BLUE, lw=1.6, marker="o", mec="white", label="Exploratory (post hoc)")]
fig.legend(handles=handles, loc="upper center", ncol=2, bbox_to_anchor=(0.6, 1.04))
fig.tight_layout(w_pad=1.0)
save(fig, "fig_paired_differences")

# ================================================================ Fig 4: POPE robustness to the threshold
RC = [("D − FastJEV 11", "D", "FastJEV 11"), ("D − FastJEV-J 13", "D", "FastJEV-J 13"),
      ("F − FastJEV 6", "F", "FastJEV 6"), ("FastJEV 6 +prefix − FastJEV 6", "FastJEV 6 + prefix", "FastJEV 6")]
MODES = [("Gold-label offset (pre-registered)", POPE_BC, BLUE, "o"), ("Label-free offset, 64 cal. questions", POPE_LF, ORANGE, "s"),
         ("Label-free offset, test batch", POPE_LFT, AQUA, "^")]
rob = {lab: {m: d_acc(D_[a], D_[b]) for m, D_, _, _ in MODES} for lab, a, b in RC}
for lab, a, b in RC: rob[lab]["AUC"] = d_auc(ROWS[(a, "test_pope")], ROWS[(b, "test_pope")])
summary["pope_robustness"] = rob
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.0), sharey=True, gridspec_kw={"width_ratios": [2.2, 1]})
ys = np.arange(len(RC))[::-1]
for k, (m, _, c, mk) in enumerate(MODES):
    for y, (lab, _, _) in zip(ys, RC):
        v, lo, hi = rob[lab][m]; yy = y + (1 - k) * 0.22
        axes[0].plot([lo, hi], [yy, yy], color=c, lw=1.4); axes[0].scatter(v, yy, s=20, color=c, marker=mk, edgecolor="white", lw=0.6, zorder=3, label=m if y == ys[0] else None)
for y, (lab, _, _) in zip(ys, RC):
    v, lo, hi = rob[lab]["AUC"]
    axes[1].plot([lo, hi], [y, y], color=DENSE, lw=1.4); axes[1].scatter(v, y, s=20, color=DENSE, edgecolor="white", lw=0.6, zorder=3)
for ax in axes: ax.axvline(0, color=INK2, lw=0.7); ax.grid(axis="y", visible=False)
axes[0].set_yticks(ys, [lab for lab, _, _ in RC])
axes[0].set_title("Δ POPE accuracy (points) under three yes/no thresholds", loc="left")
axes[1].set_title("Δ POPE AUC (threshold-free)", loc="left")
axes[0].legend(loc="upper center", bbox_to_anchor=(0.75, -0.16), ncol=3, handlelength=1.2)
fig.subplots_adjust(left=0.2, right=0.98, wspace=0.08, bottom=0.25)
save(fig, "fig_pope_threshold_robustness")

# ================================================================ Fig 5: AI2D calibration (compensation -> overconfidence)
def ece(conf, corr, bins=15):
    b = np.clip(np.ceil(conf * bins).astype(int) - 1, 0, bins - 1); e = 0.0
    for k in range(bins):
        m = b == k
        if m.any(): e += m.mean() * abs(conf[m].mean() - corr[m].mean())
    return 100 * e
CAL = ["Full model", "FastJEV 6", "FastJEV 8", "FastJEV 11", "FastJEV 6 + prefix", "Ranked 8 + prefix",
       "FastJEV 6 + comp", "FastJEV 6 + prefix + comp", "FastJEV 8 + prefix + comp", "D", "F"]
cal = {}
for n in CAL:
    rr = list(ROWS[(n, "test_ai2d")].values())
    conf = np.array([max(r["p"].values()) for r in rr]); corr = np.array([pred(r["p"]) == r["gold"] for r in rr], float)
    cal[n] = {"ece": ece(conf, corr), "conf": 100 * conf.mean(), "acc": 100 * corr.mean()}
summary["calibration"] = cal
fig, ax = plt.subplots(figsize=(3.35, 2.45))
order = sorted(CAL, key=lambda n: cal[n]["ece"])
y = np.arange(len(order))
ax.barh(y, [cal[n]["ece"] for n in order], 0.7, color=[ORANGE if n in COMP else (DENSE if n == "Full model" else BLUE) for n in order],
        edgecolor="white", lw=0.5)
for yy, n in zip(y, order):
    ax.text(cal[n]["ece"] + 0.2, yy, f"{cal[n]['ece']:.1f}", va="center", fontsize=6.3, color=INK2)
ax.set_yticks(y, [n.replace(" + prefix + comp", " +prefix +comp").replace(" + prefix", " +prefix").replace(" + comp", " +comp") for n in order])
ax.set_xlabel("AI2D expected calibration error, before scaling (points)"); ax.grid(axis="y", visible=False)
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=ORANGE, label="with comp."),
                   plt.Rectangle((0, 0), 1, 1, color=BLUE, label="without comp."),
                   plt.Rectangle((0, 0), 1, 1, color=DENSE, label="full model")], loc="lower right", fontsize=6.5)
ax.set_xlim(0, 16.5)
fig.tight_layout()
save(fig, "fig_ai2d_calibration")

# ================================================================ Fig 6: POPE by category
PC = ["Full model", "FastJEV 6", "FastJEV 11", "FastJEV 6 + prefix", "D", "F"]
cats = ["random", "popular", "adversarial"]
pc = {n: {c: acc({i: r for i, r in POPE_BC[n].items() if CATS[i] == c}) for c in cats} for n in PC}
summary["pope_categories_bc"] = pc
fig, ax = plt.subplots(figsize=(3.35, 2.1))
x = np.arange(len(PC)); w = 0.26
for k, (c, col) in enumerate(zip(cats, [BLUE, ORANGE, AQUA])):
    ax.bar(x + (k - 1) * w, [pc[n][c] - 80 for n in PC], w * 0.92, bottom=80, color=col, label=c, edgecolor="white", lw=0.5)
ax.set_xticks(x, ["Full\nmodel", "FastJEV\n6", "FastJEV\n11", "FastJEV 6\n+prefix", "D", "F"]); ax.set_ylim(80, 92)
ax.set_ylabel("POPE bias-corrected acc. (%)"); ax.grid(axis="x", visible=False)
ax.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.16), handlelength=1)
fig.tight_layout()
save(fig, "fig_pope_categories")

json.dump(summary, open(f"{OUT}/figure_data.json", "w"), indent=1, default=float)
print("saved", sorted(os.listdir(OUT)))
