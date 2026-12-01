# Iteration 9 test on Modal

Runs the committed `iter9_framework_colab.ipynb` on Modal T4s (same GPU, float16 and kernel as the pre-registration) and
evaluates the pre-registered configurations on the **whole** test split (1,884 AI2D + 7,756 POPE), as amended in
`test_cap_amendment.json`. The originally registered endpoints (POPE capped at the first 2,000) are reported from the same rows.

## One-time setup
```sh
pip install modal
modal token new
```
Unzip the Drive folder here so that `iter9_t4_float16/preregistration.json` sits next to `omnijev_modal.py`.

## Run, in order
| step | command | GPU | time | cost |
|---|---|---|---|---|
| 1 | `modal run omnijev_modal.py --step upload` | none | 1 min | ~$0 |
| 2 | `modal run omnijev_modal.py --step prepare` | none | 5–10 min | ~$0.05 |
| 3 | `modal run omnijev_modal.py --step gate` | 1 T4 | 20–30 min | ~$0.30 |
| 4 | `modal run omnijev_modal.py --step test` | 12 T4s, then 1 | ≈ 1–1.5 h wall | ≈ $5–7 |

**Step 3 decides whether to go on.** It prints `prereg_matches` (iteration 9's choices rebuilt from its files match the
pre-registration) and, for D and FastJEV 11, how many of 80 development answers differ from the Colab rows. Expect 0 and a
max |Δp| near 0. A few differences of ~1e-3 are float16 noise on a different T4 host; send the output before step 4 if
`decisions_differ` is above 2 or `prereg_matches` is false.

Step 4 runs each configuration in 2 parallel parts (`--parts 3` for more parallelism, at more setup cost), then one container
merges the rows, times all configurations interleaved (3 rounds × 100 items per dataset), and computes the endpoints. If it
stops after the shards finished, run `--step finalize` (finished shards are kept on the Volume).

Results land in `modal_out/` (the log and both endpoint sets) and on the Volume under
`ese6800_omnijev/results/iter9_t4_float16_test/`. Send `modal_out/finalize.log` and the two JSON files back for the report.

Set a spending limit in Modal's settings before step 4.
