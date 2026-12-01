# C2: reusing a picture's saved state, results (run 2026-11-30)

Source: `iter9_c2_colab.ipynb` as run on a T4 (`iteration_results/iter9_c2_run_outputs.ipynb`). The fused design puts the
question tokens in the branch rows, so a reused request needs one forward. Development split only; the test split was not read.

## Exactness (all PASS)
- A30 dense fused vs one pass: 0/80 decisions differ (max |Δp| 2.7e-3, float16 rounding).
- A31 reused vs first request: max |Δp| 0. A33 state saved by a different question about the same picture: max |Δp| 0 over 30 pairs.
- A32 plain engine vs Iteration 9 rows: 0/80 differ. A34 nested-use and pixel guards: pass.
- One saved picture state is 25.4 MB.

## Speed
Effective speedup at the benchmarks' real questions per picture (AI2D 3.8, POPE 18):
- Reuse alone, no layer skipped: 1.97x AI2D, 1.95x POPE (more than all layer skipping, 1.17x). Established serving technique, not a new method.
- A single first request is only 1.30x (AI2D) and 1.06x (POPE) for dense.
- With layer skipping on top: 2.2 to 2.5x effective. FastJEV 6 with reuse: 2.27x.

## Accuracy under reuse (dev, POPE bias-corrected)
- Tien ranked 6 +prefix +comp: 62.6 / 88.6 (own_img and dense_img identical). Ranked 8: 63.6 / 88.8.
- FastJEV 6 +prefix +comp (FastJEV's mask given our prefix skipping and compensation): 62.0 / 88.8 at 2.31x, the same speed
  and accuracy as ranked 6 (2.33x). Differences are inside the intervals.
- FastJEV masks with no additions lose accuracy when the question tokens run under the skip mask: FastJEV 11 AI2D 60.2 -> 51.0,
  FastJEV-J 8 56.6 -> 44.2.

## Reading
1. Reuse is exact and large, but it is prior-art engineering (Marconi, SGLang, vLLM), not a contribution.
2. Our margins over FastJEV's published and FastJEV-J masks survive reuse (worst +5.6), but those comparators get neither
   prefix skipping nor compensation. Given both, FastJEV 6 matches ours: the gain comes from prefix skipping plus
   compensation, not from the layer ranking (same conclusion as the teammate verification).
3. Fairness caveat: in the fused design FastJEV's masks also skip the question tokens, which they were not built for. A
   FastJEV-with-reuse that keeps the question at full depth was not built.
4. Timing noise: the same run logged a 26% GPU clock spread (A4b FAIL), so effective speeds closer than about 0.1x are not resolved.
