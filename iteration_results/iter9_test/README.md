# Iteration 9: pre-registered held-out test (E0), run 1 Dec 2026

**Yes, it was run.** It ran on Modal T4s instead of Colab. `runner/omnijev_modal.py` executes the committed
`iter9_framework_colab.ipynb` cell by cell; it is not a re-implementation. It rebuilt Iteration 9 from the
`iter9_t4_float16` Drive folder (§0–§16), then ran §18 with `RUN_TEST = True`. Only three things differ from Colab:
- the Drive folder is a Modal Volume;
- `RUN_SQA` is off;
- §18 also accepts `test_cap_amendment.json` (see the POPE section below).

There is no executed `.ipynb`: the cells ran in one Python process, and their full printed output is `finalize.log`.

- **Gate before the test.** On a fresh T4 host the rebuild matched the pre-registration (`prereg_matches: true`; test hash
  `a52ee031fdf1a7cf`; sha256 of `preregistration.json` = `d9c45a1c…aeb`). It also recomputed 80 development answers for
  D and FastJEV 11: 0/80 decisions differed and max |Δp| = 0.
- **Coverage.** Every pre-registered configuration answered every test question (`finalize.log`, `[COVERAGE]` lines).

## How many POPE questions: all 7,756, and the registered 2,000 as well
`preregistration.json` capped POPE at the first 2,000 test questions. **Before any test row existed**, we amended it to the
full split (1,884 AI2D, 7,756 POPE); see `test_cap_amendment.json`. The amendment records the pre-registration's sha256 and
changes nothing else. The 2,000-question cap is a prefix of the same ordered list, so §18 was run twice on the same rows and
the same timing:
- `results_test_full.json`: all 7,756 POPE questions (the headline);
- `results_test_registered.json`: the registered 2,000.

**The verdicts are the same under both caps.**

## Endpoints (T4, FP16; POPE after each configuration's pre-registered yes/no offset)
| | Speedup | AI2D | POPE bc | AUC |
|---|---|---|---|---|
| dense | 1.00 | 60.2 | 89.2 | 94.2 |
| FastJEV 6 | 1.08 | 59.6 | 89.1 | 93.6 |
| FastJEV 11 | 1.15 | 61.1 | 86.6 | 93.6 |
| FastJEV-J 13 [our calib] | 1.18 | 43.8 | 88.7 | 93.5 |
| **D** = Tien ranked 6 +prefix +comp | 1.18 | 60.4 | 89.1 | 94.1 |
| **F** = Tien ranked 8 +prefix +comp | 1.26 | 61.4 | 88.9 | 94.0 |

- **Primary claim: FAILS.** D minus FastJEV 11:
  - AI2D −0.74 [−2.28, +0.74] (a tie);
  - POPE +2.42 [+1.86, +2.99].

  D minus FastJEV-J 13:
  - AI2D +16.61;
  - POPE +0.39 [+0.09, +0.70], Holm p 0.034.

  The calibration non-inferiority condition also fails: AI2D ΔECE is +3.76 against FastJEV 11 and +4.93 against FastJEV-J 13.
  - With the registered 2,000 POPE questions: D minus FastJEV 11 on POPE is +2.05 [+0.95, +3.20]. Still a fail, because of AI2D.
- **Secondary claim: HOLDS.** F is 1.26× against FastJEV 6's 1.08×:
  - AI2D +1.80 [+0.74, +2.81];
  - POPE −0.22 [−0.45, 0.00] (registered 2,000: −0.45 [−0.90, −0.05]);
  - non-inferior at the 1-point margin.

## Files
- `finalize.log`: full output of the rebuild, §17 and §18 (both caps), plus the §20 summary and the §21 dashboard.
- `results_test_full.json`, `results_test_registered.json`: the endpoints.
- `preregistration.json`, `test_cap_amendment.json`.
- `rows/*__test_{ai2d,pope}.jsonl`: per-question test rows, covering:
  - the six pre-registered configurations;
  - six post-hoc ones from `explore.log`.
- `explore.log`, `explore_test.json`: **exploratory, chosen after the test** (no multiplicity correction).
  - The intermediate steps: FastJEV 6 +prefix, maps alone, FastJEV 8 +prefix +comp, Tien ranked 8 +prefix.
  - GPU kernel time and kernel launches per configuration.
- `regime_*.json/.log`: timing only, on L4, A10 and A100 (native BF16, chunked kernel). The same 12 configurations and
  test items.
- `pope_categories.json`: random / popular / adversarial label for each POPE question.
- `runner/`: the Modal runner, the FastJEV patch applied in its image, and the C2 follow-up runner.

## Earlier use of the test questions (disclosure)
- Sivangi's layer-curve final test scored dense, FastJEV 6 and FastJEV 6 (both stages) on all 1,884 AI2D and 5,152 of
  the 7,756 POPE test questions.
- Iteration 6 generated test rows for dense, FastJEV 6 and FastJEV 6 +prefix +comp.
- **D, F, FastJEV 11 and FastJEV-J 13 were never scored on the test split before this run.**
