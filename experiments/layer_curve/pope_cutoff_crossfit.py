"""POPE accuracy with a re-picked yes/no cutoff, estimated by 5-fold cross-fitting.

For each setting, the cutoff on p(yes) is chosen to maximize accuracy on four
folds and applied to the fifth, so no question is scored with a cutoff fitted on
itself. Differences against the full model are paired by question, with a 95%
bootstrap range (2,000 resamples, seed 0).

Reads the per-question predictions in Sivangi_Layer_Curve_Results.zip and writes
figures/pope_cutoff_crossfit.csv.

Run from the repository root:
    python experiments/layer_curve/pope_cutoff_crossfit.py
Needs numpy, pandas and scikit-learn.
"""
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
LIST_NAME = {"tien_dee": "Ranked layers", "fastjev": "FastJEV layers"}
MODE_NAME = {"both_stages": "both stages", "stage_2_only": "answer scoring only"}


def name(stem):
    if stem.startswith("full_model"):
        return "Full model"
    m = re.match(r"(tien_dee|fastjev)_(\d+)_(both_stages|stage_2_only)_", stem)
    return f"{LIST_NAME[m[1]]}, {m[2]} skipped, {MODE_NAME[m[3]]}"


def crossfit_correct(rows, folds=5, seed=0):
    ids = sorted(rows)
    np.random.default_rng(seed).shuffle(ids)
    p = {i: rows[i]["p"]["yes"] for i in ids}
    gold = {i: rows[i]["gold"] == "yes" for i in ids}
    right = {}
    for f in range(folds):
        test = set(ids[f::folds])
        train = [i for i in ids if i not in test]
        pt = np.array([p[i] for i in train])
        gt = np.array([gold[i] for i in train])
        cands = np.unique(np.concatenate([pt, [0.5]]))
        cutoff = cands[int(np.argmax([((pt >= c) == gt).mean() for c in cands]))]
        for i in test:
            right[i] = (p[i] >= cutoff) == gold[i]
    return right


def paired(a, b, reps=2000):
    ids = sorted(set(a) & set(b))
    d = np.array([int(b[i]) - int(a[i]) for i in ids])
    g = np.random.default_rng(0)
    boots = [100 * d[g.integers(0, len(d), len(d))].mean() for _ in range(reps)]
    return 100 * d.mean(), np.percentile(boots, 2.5), np.percentile(boots, 97.5)


def main():
    out = []
    with zipfile.ZipFile(HERE / "Sivangi_Layer_Curve_Results.zip") as z:
        files = sorted(n for n in z.namelist() if n.endswith("_pope.jsonl"))
        for split in ("final", "held_out"):
            sets = {}
            for n in files:
                if n.startswith(split + "_"):
                    rows = {}
                    for line in z.read(n).splitlines():
                        r = json.loads(line)
                        rows[r["id"]] = r
                    sets[name(n[len(split) + 1:])] = rows
            full_plain = {i: (r["p"]["yes"] >= 0.5) == (r["gold"] == "yes") for i, r in sets["Full model"].items()}
            full_fixed = crossfit_correct(sets["Full model"])
            for label, rows in sets.items():
                plain = {i: (r["p"]["yes"] >= 0.5) == (r["gold"] == "yes") for i, r in rows.items()}
                fixed = crossfit_correct(rows)
                d0, d1 = paired(full_plain, plain), paired(full_fixed, fixed)
                out.append({
                    "split": "final test" if split == "final" else "500-question curve",
                    "setting": label, "questions": len(rows),
                    "accuracy_cutoff_0.5": round(100 * np.mean(list(plain.values())), 2),
                    "accuracy_cutoff_refit": round(100 * np.mean(list(fixed.values())), 2),
                    "vs_full_cutoff_0.5": round(d0[0], 2),
                    "vs_full_refit": round(d1[0], 2), "vs_full_refit_low": round(d1[1], 2),
                    "vs_full_refit_high": round(d1[2], 2),
                    "auc": round(100 * roc_auc_score([r["gold"] == "yes" for r in rows.values()],
                                                     [r["p"]["yes"] for r in rows.values()]), 2),
                })
    table = pd.DataFrame(out)
    (HERE / "figures").mkdir(exist_ok=True)
    table.to_csv(HERE / "figures" / "pope_cutoff_crossfit.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
