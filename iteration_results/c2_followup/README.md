# C2 follow-up: a fair FastJEV baseline under image-state reuse (run 1 Dec 2026)

Runner: `runner/c2_modal.py`. It executes the committed fused `iter9_c2_colab.ipynb` (§0–§16 and the §C2 spec cell)
on Modal, then adds one reuse mode.

**Why.** The earlier C2 run (`../C2_RESULTS.md`) moved the question tokens into the branch rows ("single-pass" or
"fused" reuse). FastJEV's masks then skip layers on the question too, which they were not built for. This run adds
**exact reuse**, which works like this:
- the photo's state is saved once per photo;
- each question then runs as a continuation of the prefix, at the configuration's own prefix depth (full depth for
  FastJEV's published masks);
- the branches run as usual.

This is the fair "FastJEV with reuse".

## 1. Exact reuse is exact (`check.json`, `check.log`, T4)
- **Configurations checked:** dense, FastJEV 6, FastJEV 11, FastJEV 6 +prefix +comp, D (Tien ranked 6 +prefix +comp)
  and F (Tien ranked 8 +prefix +comp).
- **Questions:** 100 AI2D and 100 POPE development questions, ordered by photo so that later questions hit the store.
- **Result:** 0 decisions differ from the same configuration without reuse, and 0 differ from the iteration 9 rows.
  Max |Δp| is 0.004 (float16 rounding).
- **Size:** one saved photo state is 13.9 MB.

**So every held-out accuracy number in `../iter9_test/` holds unchanged under exact reuse.**

## 2. Timing (`timing_*.json/.log`; T4 FP16, L4 and A100 BF16)
**Protocol.**
- Interleaved, on 40 + 40 test questions after 3 warm-up questions, 2 repetitions each.
- Speedups are against dense without reuse, on the plain engine.
- "Effective" weights the first and later questions about a photo by the real share of later questions:
  h = 0.74 for AI2D (3.8 questions per diagram) and 0.94 for POPE (18 per photo).

Effective speedup, AI2D ; POPE:

| Configuration | No reuse (T4) | Exact: T4 | Exact: A100 | Single-pass: T4 | Single-pass: A100 |
|---|---|---|---|---|---|
| dense | 1.00 | 1.04 ; 1.20 | 0.94 ; 1.05 | 1.53 ; 1.96 | 1.43 ; 1.70 |
| FastJEV 6 | 1.06 | 1.09 ; 1.31 | 1.02 ; 1.15 | 1.69 ; 2.26 | 1.68 ; 2.04 |
| FastJEV 11 | 1.12 | 1.17 ; 1.41 | 1.09 ; 1.25 | 1.94 ; 2.59 | 1.99 ; 2.52 |
| FastJEV-J 13 | 1.16 | 1.20 ; 1.46 | 1.14 ; 1.30 | 2.04 ; 2.80 | 2.21 ; 2.86 |
| FastJEV 6 +prefix | 1.18 | 1.26 ; 1.47 | 1.16 ; 1.31 | 1.79 ; 2.29 | 1.75 ; 2.06 |
| FastJEV 8 +prefix +comp | 1.27 | 1.35 ; 1.58 | 1.30 ; 1.45 | 1.89 ; 2.45 | 1.95 ; 2.27 |
| D | 1.18 | 1.25 ; 1.46 | 1.16 ; 1.30 | 1.76 ; 2.29 | 1.75 ; 2.06 |
| F | 1.24 | 1.33 ; 1.58 | 1.29 ; 1.44 | 1.88 ; 2.43 | 1.90 ; 2.23 |

L4 follows the A100 pattern; see its log.

### Findings
1. **Exact reuse on its own buys little.** It gives dense 0.94–1.20×.
   - A first question costs 0.70–0.78×, because the photo, the question and the branches are three passes.
   - A later question is only 1.06–1.24× faster.
   - The profiler shows why. On the T4, GPU time per later question halves (153 → 75 ms), but kernel launches only
     drop from about 3,900 to 3,400. This is more evidence that the workload is bound by launch overhead.
2. **Under exact reuse, prefix skipping still adds speed, and the ordering from the held-out test holds.**
   - FastJEV 6 goes from 1.09/1.31× to 1.26/1.47× on the T4.
   - The eight-layer configurations (1.33–1.35 / 1.58×) beat FastJEV 11 (1.17/1.41×).
3. **Under single-pass reuse, prefix skipping adds almost nothing, and FastJEV 11 and FastJEV-J 13 are fastest.**
   - A later request never runs the photo, so a prefix mask only speeds up first requests. FastJEV 6 reaches 2.16× on
     later questions with or without prefix skipping (A100).
   - Whether FastJEV 11's single-pass speed costs accuracy is what the held-out rows in `rows/` answer (section 3).
4. **The earlier C2 AI2D figure does not replicate.**
   - Single-pass dense on AI2D is 1.43–1.53× here; the earlier run reported 1.97×.
   - That run's T4 clock varied by 26%; this one interleaves configurations on three GPU types.
   - POPE (1.70–1.96×) is close to the earlier 1.95×.

## 3. Held-out accuracy of single-pass reuse (`rows/`, `fused_jobs/`)
- **Configurations:** FastJEV 6, FastJEV 11, FastJEV 6 +prefix +comp, FastJEV 8 +prefix +comp, D and F, each with
  single-pass reuse.
- **Data:** calibration rows and all 1,884 AI2D and 7,756 POPE test questions.
- **Gate:** before running, each configuration reproduced the Colab C2 run's development rows exactly (0/80 differ,
  max |Δp| 0).
- **Scoring:** against the no-reuse test rows in `../iter9_test/rows/`. Results to be added here.
