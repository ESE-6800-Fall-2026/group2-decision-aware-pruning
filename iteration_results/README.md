# Results: iterations 6–9 (status as of 2026-11-29)

OmniJev-0.8B (Qwen3.5-0.8B hybrid: 18 Gated DeltaNet + 6 full-attention layers) on a Colab T4, float16, batch 1.
A request runs a shared **prefix** (image + question) once, then one short **branch** pass per answer option; a typed
head picks an option (AI2D), yes/no (POPE) or abstains. **FastJEV** (the baseline) skips layers in the branches only.

## Bottom line

One configuration beats FastJEV at matched speed on the development set, and it is **pre-registered for a held-out
test that has not been run yet** (`iter9_t4_float16/preregistration.json` on Drive). Everything else we tried either
failed or only matched FastJEV.

## Lead candidate (development set, 500 questions per dataset)

POPE is scored after removing each configuration's yes/no bias with an offset fitted on 64 calibration questions
(FastJEV gets the same correction; see "Key findings").

| config | speedup vs full model | AI2D | POPE (bias-corrected) |
|---|---|---|---|
| **Ours (D): Tien's 6-layer mask, skipped in prefix + branches, + linear compensation** | **1.17×** | **62.6** | **88.8** |
| FastJEV 11 (fastest published FastJEV at our speed) | 1.15× | 60.2 | 86.4 |
| FastJEV-J 13 (FastJEV's criterion, our calibration) | 1.16× | 44.6 | 87.2 |
| FastJEV 6 (FastJEV's best mask, slower) | 1.07× | 62.4 | 88.8 |

* At the same speed, ours keeps FastJEV 6's accuracy; FastJEV's own masks at that speed lose 2–18 points on AI2D and
  1.6–2.4 on POPE. Smallest margin: +1.6 (POPE vs FastJEV-J 13).
* Holds on ScienceQA (not tuned on): 67.8 vs 65.4 for FastJEV 11.
* Real GPU work saved, not just launch overhead: kernel time 1.19× faster than dense, vs 1.10× for FastJEV 11.
* Where the gain comes from: prefix skipping adds the speed (1.08× → 1.14×); compensation adds +0.6 on POPE (→ 1.17×).
* Faster variant (F): Tien's 8-layer mask, same treatment: 1.23×, +1.2 AI2D and +0.0 POPE vs FastJEV 6. No working
  FastJEV mask is that fast (FastJEV 14 collapses: AI2D 25.6).
* **Risks:** our speed edge over FastJEV 11 is only 0.02× and the T4's clock varied 26% while timing; D was the best of
  about 20 candidates, so the true margins are probably smaller than shown.

## What was tried and did not work

* **Wanda weight pruning (iter 5):** no speedup at batch size 1 (sparse kernels are slower); AI2D −10 to −34 points.
* **Adaptive depth (iter 5):** a probe that decides per input how many layers to run sent nearly every input down the same
  path, so it equalled a static mask.
* **Choosing layers by predicted damage (iter 6–8):** we measured how much skipping each layer changes the model's answers on
  a small calibration set, then picked the cheapest combination for each speed target. At matched speed it never beat
  FastJEV's own layers on both datasets. (Iteration 6's pairwise version had a bug that made it pick the same layers at
  every speed; fixed in iteration 7.)
* **E1, correcting the answer head (iter 9):** the hope was that skipping layers mostly pushes every answer the same way
  (say, towards "no"), which a free correction could undo. Only about 1% of the damage is that kind of shared push; the
  other 99% differs from question to question, so the correction barely helped, and choosing layers with it in mind picked
  almost the same layers.
* **E2, answering from the prefix and skipping the branches (iter 9):** works mechanically on POPE (1.18× → 1.76×; agrees
  with the full model's yes/no answers 99% of the time), but loses 5.6 bias-corrected POPE points because the probe copies
  the decisions, not the confidence scores (AUC 93 → 87). Cannot work for multiple choice: the options only appear in the
  branches. Possible fix: train the probe on the model's yes/no scores instead of its decisions.
* **E3, skipping only the FFN in the prefix (iter 9):** no real speed gain; the timing gate passed on noise.

## Key findings

* **POPE mostly measures yes/no bias.** Across 45 configurations, POPE accuracy tracks how often a model says "yes"
  (r = 0.99); one offset moves FastJEV 6 by +9.6 points. Hence the bias-corrected metric, applied to every configuration.
* **T4 timing is noisy.** Per-layer savings (~2 ms) are close to the noise, so speeds are only compared within one
  interleaved timing run.
* **Skipping in the prefix is where extra speed comes from.** FastJEV only skips in the branches; the prefix (~40% of a
  request) is untouched by it.

## Not run yet

* **Held-out test of D and F** (`iter9_framework_colab.ipynb` with `RUN_TEST = True`, ~1.5 h on a T4). Decide before any test
  data is read whether to use all ~7,700 POPE test questions instead of 2,000 (more power, ~+1.5 h).
* **C2 (reusing a picture's saved state) has been run** (development split only); see `C2_RESULTS.md`. Reuse is exact and gives about 1.95x on its
  own, but it is established serving engineering (Marconi, MLSys 2025; SGLang; vLLM), not a contribution. Given prefix skipping
  and compensation, FastJEV 6 matches our ranked mask under reuse.
* **Disclosure:** iteration 6 generated test-split rows for dense, FastJEV 6 and FastJEV 6 + prefix + compensation. None of
  them is D or one of D's comparators.

## Files

| file | what it is |
|---|---|
| `iter6_framework_colab.ipynb` … `iter9_framework_colab.ipynb` (repo root) | the notebooks, without outputs |
| `iter8_framework_colab.ipynb` | built but never run; superseded by iteration 9 |
| `iter9_c2_colab.ipynb` | C2 experiment (fused design: one forward per reused request) |
| `modal_c2.py` (repo root) | optional launcher to run the C2 notebook on a Modal T4 |
| `iteration_results/iter6_run_outputs.ipynb` | iteration 6 as run on the T4, with outputs |
| `iteration_results/iter7_run_outputs.ipynb` | iteration 7 as run, with outputs |
| `iteration_results/iter9_dev_run_outputs.ipynb` | iteration 9 development stage as run, with outputs (source of every number above) |
| `iteration_results/iter9_c2_run_outputs.ipynb` | C2 as run on a T4, with outputs (source of `C2_RESULTS.md`) |
| `iteration_results/C2_RESULTS.md` | C2 results summary |

Raw rows, timings, probes and the pre-registration are on the shared Drive under `ese6800_omnijev/results/`.
