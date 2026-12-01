"""Report and slide figures for the layer-count curve and the C1 packing benchmark.

Reads curve_results.csv, final_results.csv and the per-question predictions in
Sivangi_Layer_Curve_Results.zip (all in this folder). Writes PNG (300 dpi) and
PDF figures plus two tables with neutral setting names to figures/.
Also reads ../c1_packing/c1_summary.csv and writes the C1 figure, in the same
colors, to ../c1_packing/figures/.

Run from the repository root:
    python experiments/layer_curve/make_figures.py
Needs pandas and matplotlib.
"""
import json
import re
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "figures"
C1_CSV = HERE.parent / "c1_packing" / "c1_summary.csv"
C1_OUT = HERE.parent / "c1_packing" / "figures"

# Two series colors (validated for colorblind separation and contrast), neutral inks.
BOTH, SCORING = "#2a78d6", "#eb6834"
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"

LIST_NAME = {"Tien Dee": "Ranked layers", "FastJEV": "FastJEV layers"}
MODE_NAME = {"both stages": "Both stages (ours)", "stage 2 only": "Answer scoring only (FastJEV)"}
SERIES = [  # legend order
    ("FastJEV layers", "both stages"),
    ("Ranked layers", "both stages"),
    ("FastJEV layers", "stage 2 only"),
    ("Ranked layers", "stage 2 only"),
]
STYLE = {
    ("FastJEV layers", "both stages"): dict(color=BOTH, ls="-", marker="s", mfc=BOTH),
    ("Ranked layers", "both stages"): dict(color=BOTH, ls="--", marker="o", mfc=BOTH),
    ("FastJEV layers", "stage 2 only"): dict(color=SCORING, ls="-", marker="s", mfc=SURFACE),
    ("Ranked layers", "stage 2 only"): dict(color=SCORING, ls="--", marker="o", mfc=SURFACE),
}


def parse(setting):
    if setting == "Full model":
        return "Full model", 0, "none"
    m = re.fullmatch(r"(Tien Dee|FastJEV) (\d+), (stage 2 only|both stages)", setting)
    if m is None:
        raise ValueError(f"Unexpected setting name: {setting!r}")
    return LIST_NAME[m[1]], int(m[2]), m[3]


def style_axes(ax, title, xlabel, ylabel):
    ax.set_title(title, color=INK, loc="left", fontweight="bold")
    ax.set_xlabel(xlabel, color=INK2)
    ax.set_ylabel(ylabel, color=INK2)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK2)
    ax.tick_params(colors=INK2)


def series_label(key):
    lst, mode = key
    return f"{MODE_NAME[mode]} · {lst}"


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=300, facecolor=SURFACE, bbox_inches="tight")
    fig.savefig(OUT / f"{name}.pdf", facecolor=SURFACE, bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)


def curve_lines(ax, data, ds, x, y, full_x=None, ranges=None, series=SERIES):
    d = data[data.dataset == ds]
    full = d[d.layer_list == "Full model"].iloc[0]
    for key in series:
        part = d[(d.layer_list == key[0]) & (d.skip_mode == key[1])].sort_values("layers")
        xs, ys = list(part[x]), list(part[y])
        if full_x is not None:  # every series starts at the full model
            xs, ys = [full[full_x]] + xs, [full[y]] + ys
        st = STYLE[key]
        ax.plot(xs, ys, color=st["color"], ls=st["ls"], lw=1.6, marker=st["marker"], ms=5.5,
                mfc=st["mfc"], mec=st["color"], mew=1.4, label=series_label(key), zorder=3)
        if ranges:
            lo, hi = ranges
            ax.vlines(part[x], part[lo], part[hi], color=st["color"], lw=0.9, alpha=0.6, zorder=2)
    ax.plot([full[full_x if full_x else x]], [full[y]], marker="D", ms=6, color=INK, ls="none",
            label="Full model", zorder=4)


def c1_figure():
    """Answering several questions about the same photo in one pass (C1), same colors as above."""
    if not C1_CSV.exists():
        print("Skipping the C1 figure:", C1_CSV, "not found")
        return
    C1_OUT.mkdir(exist_ok=True)
    c1 = pd.read_csv(C1_CSV)
    ks = sorted(c1.questions_per_pass.unique())
    styles = {  # legend order
        "FastJEV 6, both stages": ("Both stages (ours) · FastJEV 6 layers",
                                   dict(color=BOTH, ls="-", marker="s", mfc=BOTH)),
        "FastJEV 6, stage 2 only": ("Answer scoring only (FastJEV) · FastJEV 6 layers",
                                    dict(color=SCORING, ls="-", marker="s", mfc=SURFACE)),
        "Full model": ("Full model", dict(color=INK, ls="-", marker="D", mfc=INK)),
    }
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for setting, (label, st) in styles.items():
        d = c1[c1.setting == setting].sort_values("questions_per_pass")
        for ax, col in zip(axes, ("ms_per_question", "speedup_vs_full_model_one_at_a_time")):
            ax.plot(d.questions_per_pass, d[col], lw=1.6, ms=5.5, mec=st["color"], mew=1.4,
                    label=label, zorder=3, **st)
        last = d.iloc[-1]
        axes[1].annotate(f"{last.speedup_vs_full_model_one_at_a_time:.2f}×",
                         (last.questions_per_pass, last.speedup_vs_full_model_one_at_a_time),
                         textcoords="offset points", xytext=(7, 0), va="center", fontsize=7, color=INK)
        if setting == "FastJEV 6, both stages":
            axes[0].annotate(f"{last.ms_per_question:.1f} ms", (last.questions_per_pass, last.ms_per_question),
                             textcoords="offset points", xytext=(0, -12), ha="center", fontsize=7, color=INK)
    for ax, title, ylabel in zip(axes, ("Time per question", "Speedup vs full model, one question at a time"),
                                 ("Milliseconds", "Speedup (×)")):
        ax.set_xscale("log", base=2)
        ax.set_xticks(ks)
        ax.set_xticklabels([str(k) for k in ks])
        ax.set_xlim(ks[0] / 1.3, ks[-1] * 1.6)
        style_axes(ax, title, "Questions about the same photo per pass", ylabel)
    axes[0].set_ylim(0, None)
    axes[0].text(0.98, 0.97, f"{int(c1.photos.max())} POPE photos, 16 questions each, {c1.gpu.iloc[0]}",
                 transform=axes[0].transAxes, ha="right", va="top", fontsize=6.5, color=INK2)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    fig.savefig(C1_OUT / "fig_c1_packing.png", dpi=300, facecolor=SURFACE, bbox_inches="tight")
    fig.savefig(C1_OUT / "fig_c1_packing.pdf", facecolor=SURFACE, bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)
    print("Wrote", sorted(p.name for p in C1_OUT.iterdir()))


def main():
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9, "legend.fontsize": 7.5,
                         "axes.facecolor": SURFACE, "figure.facecolor": SURFACE})

    curve = pd.read_csv(HERE / "curve_results.csv")
    curve[["layer_list", "layers", "skip_mode"]] = curve.setting.apply(lambda s: pd.Series(parse(s)))
    final = pd.read_csv(HERE / "final_results.csv")
    with zipfile.ZipFile(HERE / "Sivangi_Layer_Curve_Results.zip") as z:
        rows = [json.loads(line) for line in z.read("held_out_full_model_none_pope.jsonl").splitlines()]
    true_yes = 100 * sum(r["gold"] == "yes" for r in rows) / len(rows)

    # 1. Accuracy as more layers are skipped
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for ax, ds, name in zip(axes, ("ai2d", "pope"), ("AI2D", "POPE")):
        curve_lines(ax, curve, ds, "layers", "accuracy", full_x="layers")
        style_axes(ax, f"{name} accuracy", "Layers skipped", "Accuracy (%)")
        ax.set_xticks([0, 2, 4, 6, 8, 11, 14])
    axes[0].axhline(25, color=INK2, lw=0.8, ls=":")
    axes[0].text(0, 26.5, "chance (4 options)", ha="left", color=INK2, fontsize=7)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    save(fig, "fig_accuracy_vs_layers")

    # 2. Speedup as more layers are skipped (bars = 95% ranges)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    for ax, ds, name in zip(axes, ("ai2d", "pope"), ("AI2D", "POPE")):
        curve_lines(ax, curve, ds, "layers", "speedup", full_x="layers", ranges=("speedup_low", "speedup_high"))
        style_axes(ax, f"{name} speedup", "Layers skipped", "Speedup vs full model (×)" if ds == "ai2d" else "")
        ax.set_xticks([0, 2, 4, 6, 8, 11, 14])
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    save(fig, "fig_speedup_vs_layers")

    # 3. Speed-accuracy trade-off for FastJEV's layer lists (number next to each point = layers skipped)
    fastjev_only = [("FastJEV layers", "both stages"), ("FastJEV layers", "stage 2 only")]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for ax, ds, name in zip(axes, ("ai2d", "pope"), ("AI2D", "POPE")):
        curve_lines(ax, curve, ds, "speedup", "accuracy", series=fastjev_only)
        d = curve[(curve.dataset == ds) & (curve.layer_list == "FastJEV layers")]
        offsets = {"both stages": {6: (-4, -12), 8: (4, 4)}, "stage 2 only": {6: (-11, -10), 8: (5, -2), 14: (6, 0)}}
        for _, r in d.iterrows():
            default = (5, 5) if r["skip_mode"] == "both stages" else (5, -10)
            ax.annotate(str(r.layers), (r.speedup, r.accuracy), textcoords="offset points",
                        xytext=offsets[r["skip_mode"]].get(r.layers, default), fontsize=6.5, color=INK2)
        style_axes(ax, f"{name}: accuracy vs speed", "Speedup vs full model (×)", "Accuracy (%)")
        ax.text(0.98, 0.97, "labels = layers skipped", transform=ax.transAxes, ha="right", va="top",
                fontsize=6.5, color=INK2)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    save(fig, "fig_speed_vs_accuracy")

    # 4. POPE: the model says "yes" less often, but still separates yes from no
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    curve_lines(axes[0], curve, "pope", "layers", "says_yes", full_x="layers")
    axes[0].axhline(true_yes, color=INK2, lw=0.8, ls=":")
    axes[0].text(14, true_yes + 1.5, f"correct answer is yes: {true_yes:.1f}%", ha="right", color=INK2, fontsize=7)
    style_axes(axes[0], 'POPE: share of "yes" answers', "Layers skipped", 'Answers "yes" (%)')
    curve_lines(axes[1], curve, "pope", "layers", "auc", full_x="layers")
    style_axes(axes[1], "POPE: AUC (ignores the yes/no cutoff)", "Layers skipped", "AUC (%)")
    for ax in axes:
        ax.set_xticks([0, 2, 4, 6, 8, 11, 14])
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    save(fig, "fig_pope_yes_rate_and_auc")

    # 5. Final test set: our method vs FastJEV, same six layers
    pick = {"FastJEV 6, stage 2 only": ("FastJEV (answer scoring only)", SCORING),
            "FastJEV 6, both stages": ("Ours (both stages)", BOTH)}
    counts = final[final.setting == "Full model"].set_index("dataset")["questions"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    width = 0.34
    for ax, (col, lo, hi, title, ylabel) in zip(axes, (
            ("speedup", "speedup_low", "speedup_high", "Speedup vs full model", "Speedup (×)"),
            ("vs_full", "vs_full_low", "vs_full_high", "Accuracy change vs full model", "Change (percentage points)"))):
        for j, (setting, (label, color)) in enumerate(pick.items()):
            d = final[final.setting == setting].set_index("dataset").loc[["ai2d", "pope"]]
            xs = [i + (j - 0.5) * width for i in range(2)]
            base = 1.0 if col == "speedup" else 0.0  # bars start at "no change"
            ax.bar(xs, d[col] - base, width * 0.92, bottom=base, color=color, label=label, zorder=3)
            ax.errorbar(xs, d[col], yerr=[d[col] - d[lo], d[hi] - d[col]], fmt="none",
                        ecolor=INK, elinewidth=0.9, capsize=3, zorder=4)
            for x, v, h, l in zip(xs, d[col], d[hi], d[lo]):
                text = f"{v:.2f}×" if col == "speedup" else f"{v:+.2f}".replace("-", "\u2212")
                y = h if v >= 0 else l
                ax.annotate(text, (x, y), textcoords="offset points", xytext=(0, 3 if v >= 0 else -10),
                            ha="center", fontsize=7, color=INK)
        ax.set_xticks([0, 1])
        ax.set_xticklabels([f"AI2D\n({counts['ai2d']:,} questions)", f"POPE\n({counts['pope']:,} questions)"])
        style_axes(ax, title, "", ylabel)
        ax.axhline(1.0 if col == "speedup" else 0.0, color=INK2, lw=0.8)
    axes[0].set_ylim(0.9, 1.5)
    axes[1].set_ylim(-2.4, 1.6)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout()
    save(fig, "fig_final_test")

    # Tables with neutral names
    table = []
    for setting, d in curve.groupby("setting", sort=False):
        a, p = d[d.dataset == "ai2d"].iloc[0], d[d.dataset == "pope"].iloc[0]
        lst, k, mode = parse(setting)
        table.append({"layer_list": lst, "layers_skipped": k,
                      "skipped_in": "-" if mode == "none" else MODE_NAME[mode],
                      "ai2d_accuracy": round(a.accuracy, 1), "ai2d_vs_full": round(a.vs_full, 1),
                      "ai2d_vs_full_range": f"[{a.vs_full_low:+.1f}, {a.vs_full_high:+.1f}]",
                      "pope_accuracy": round(p.accuracy, 1), "pope_vs_full": round(p.vs_full, 1),
                      "pope_vs_full_range": f"[{p.vs_full_low:+.1f}, {p.vs_full_high:+.1f}]",
                      "pope_says_yes": round(p.says_yes, 1), "pope_auc": round(p.auc, 1),
                      "speedup_ai2d": round(a.speedup, 2), "speedup_pope": round(p.speedup, 2)})
    pd.DataFrame(table).to_csv(OUT / "curve_table.csv", index=False)
    names = {"Full model": "Full model", "FastJEV 6, stage 2 only": "FastJEV 6 layers, answer scoring only",
             "FastJEV 6, both stages": "FastJEV 6 layers, both stages (ours)"}
    f = final.assign(setting=final.setting.map(names))
    f.drop(columns=["gpu"]).to_csv(OUT / "final_table.csv", index=False)
    print("Wrote", sorted(p.name for p in OUT.iterdir()))
    c1_figure()


if __name__ == "__main__":
    main()
