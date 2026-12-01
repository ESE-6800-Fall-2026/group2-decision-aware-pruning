# Decision-aware pruning for OmniJev

Sivangi Chatterjee, Amit Ramasubramanian, Tien Dee Lin

## C1: Answer several questions about one photo

We measured 16 POPE questions per photo on 40 photos (640 questions) using a Tesla T4. We grouped 1, 2, 4, 8 or 16 questions about the same photo into each request. With six layers skipped in both stages, going from 1 to 16 questions per request reduced median time per question from 126.8 to 20.8 ms. The median speedup across paired photos was 6.41X against the same model answering one question at a time, and 7.77X against the full model answering one at a time. All 640 yes/no answers matched the same model’s one-at-a-time answers at 16 per request. Each request started with a cold model cache.

The [executed C1 notebook](Tien_Dee_C1_Colab.ipynb) includes the setup and benchmark. The [results table](experiments/c1_packing/c1_summary.csv) and [plot](experiments/c1_packing/c1_plot.png) cover all three model settings. The [full run archive](experiments/c1_packing/C1_Packing_Results.zip) includes 3,720 request timings, 9,600 predictions and the exact photo and question IDs.

A report version of the plot, in the same colors as the layer-count figures, is in [figures](experiments/c1_packing/figures) as PNG and PDF. Rebuild it with `python experiments/layer_curve/make_figures.py`.

## Which layers can we skip?

Section 14 of [Tien Dee’s executed notebook](Tien_Dee_Layer_Selection_Colab.ipynb) builds on [Amit’s iteration 5](iter5_probe_wanda_colab%282%29.ipynb). We skipped one layer at a time, counted how many practice answers changed from the full model, then tried the top 2, 4, 6 and 8 layers together. Each practice set contains 600 questions.

For the six-layer comparison, the ranking replaced layer 16 with layer 22. When skipping those layers in both stages, AI2D accuracy went from 62.2% to 63.2% and POPE accuracy went from 78.6% to 78.0%. Median time per question went from 152.5 to 149.3 ms on AI2D and from 142.4 to 138.9 ms on POPE. Accuracy used 500 held-out questions per dataset. Timing used 40 questions per dataset on the same T4.

- Find the layer IDs for each count in [chosen_layers.json](experiments/layer_selection/chosen_layers.json).
- Compare [individual layers](experiments/layer_selection/practice_layer_ranking.csv), [group accuracy on practice questions](experiments/layer_selection/practice_layer_groups.csv), and [all five settings on held-out questions](experiments/layer_selection/held_out_results.csv).
- The [full run archive](experiments/layer_selection/Tien_Dee_Layer_Selection_Results.zip) contains the 29,000 per-question predictions, 400 individual timings, original split IDs, model revisions, and verification summary. Both splits came from the public test files. For a larger held-out evaluation, exclude the practice questions and the POPE photos used for practice.

### Reproduce the run in Colab

1. Open the [notebook in Google Colab](https://colab.research.google.com/github/sivangichatterjee/Decision-Aware-Pruning-for-Efficient-Typed-Decision-Models/blob/tien-dee-layer-selection/Tien_Dee_Layer_Selection_Colab.ipynb) and choose a T4 GPU. If Colab cannot open the GitHub link, download the notebook from this branch and use **File → Upload notebook** in Colab. Leave `QUICK = False`. Set `SAVE_TO_DRIVE = True` in §0 if you want checkpoints to survive a VM reset.
2. Run §§0–3 and the **first code cell of §4**. If Colab needs a kernel restart after installing packages, rerun §0, then resume at the imports cell in §1.
3. Jump to **§14** and run its cells in order. The first code cell sets the candidate layers and group sizes. The recorded T4 run took about 94 minutes from the first practice prediction through final timing, plus setup time.

The notebook prints the output directory in §14. The archive’s `run_identity.json` records the exact question IDs for comparison if the upstream datasets change.

## How many layers can we skip?

Section 15 of [Sivangi’s notebook](Sivangi_Layer_Curve_Colab.ipynb) compares 17 settings on one Colab T4 (FP16): the full model, Tien Dee’s 2, 4, 6 and 8-layer lists, and FastJEV’s 6, 8, 11 and 14-layer lists. Each list skips its layers either only while scoring the answer options (stage 2, as in FastJEV) or also while reading the image and question (both stages). Accuracy uses the same 500 AI2D and 500 POPE held-out questions as above. Timing interleaves all settings on 40 questions per dataset after three warm-up questions.

**Final test set.** Every remaining test question not used for practice, calibration or the 500-question curve: 1,924 AI2D and 5,152 POPE questions (POPE also excludes every practice photo). Differences are in percentage points with 95% paired bootstrap ranges.

| Setting | AI2D vs full model | POPE vs full model | Speedup AI2D / POPE |
| --- | ---: | ---: | ---: |
| Full model | 60.24% | 83.75% | 1.00 / 1.00 |
| FastJEV 6, stage 2 only | −0.68 [−1.72, +0.31] | −1.16 [−1.49, −0.85] | 1.13 / 1.09 |
| FastJEV 6, both stages | +0.00 [−0.99, +1.04] | −1.44 [−1.81, −1.11] | 1.24 / 1.24 |

Against FastJEV’s stage-2-only run, skipping the same six layers in both stages changes AI2D by +0.68 [−0.05, +1.46] and POPE by −0.27 [−0.45, −0.12].

**The 500-question curve.** Skipping in both stages was faster than stage 2 only for every layer list. AI2D stayed within the bootstrap range of the full model up to eight skipped layers. FastJEV’s 11-layer list in both stages lost 10.2 points on AI2D, and its 14-layer lists fell to chance (25.6–26.4% on AI2D, “no” to every POPE question). On POPE, AUC stayed between 92.3 and 93.2 up to 11 skipped layers (full model 93.2) while the share of “yes” answers fell from 35.6% to 24.6%. Most of the POPE accuracy loss comes from the yes/no balance, not from losing the ability to separate the two.

- [Curve results](experiments/layer_curve/curve_results.csv), [curve accuracy](experiments/layer_curve/curve_accuracy.csv), [individual timings](experiments/layer_curve/curve_timing_requests.csv) and [final results](experiments/layer_curve/final_results.csv).
- Report figures (PNG and PDF) and tables with neutral setting names are in [figures](experiments/layer_curve/figures). Rebuild them with `python experiments/layer_curve/make_figures.py`.
- The [run archive](experiments/layer_curve/Sivangi_Layer_Curve_Results.zip) contains every per-question prediction from the curve and the final test set.
- §15.7 (re-picking the yes cutoff for each setting on the practice questions) is in the notebook but has not been run yet.

### Reproduce the run in Colab

1. Open the [notebook in Google Colab](https://colab.research.google.com/github/sivangichatterjee/Decision-Aware-Pruning-for-Efficient-Typed-Decision-Models/blob/sivangi-layer-curve/Sivangi_Layer_Curve_Colab.ipynb) and choose a GPU (the recorded run used a T4). §0 saves weights and predictions to Google Drive, so a disconnected run resumes where it stopped.
2. Run §0, both cells of §1, §2, §3 and the **first code cell of §4**. Skip §§5–14.
3. Run §15 from top to bottom. §15.2 and §15.5b are the long cells and take hours on a T4.

## Local OmniJev baseline

This earlier notebook runs the downloaded OmniJev-0.8B model in VS Code.

1. Open `OmniJev_Baseline.ipynb` in VS Code.
2. Use the project **.venv (Python 3.13.0)** kernel at the top right.
3. Click **Run All**. To try your own input, edit `TEXT` in the last cell and run that cell again.

If updating from the earlier notebook, reopen it and restart the kernel once.
The three code cells load the model, classify sample messages, and classify your
own text. The weights and Python packages are already installed on the prepared
Mac. Output uses ordinary tables; no widgets or separate JupyterLab server are
needed.

### Supporting files

- `omnijev_demo.py`: loads the local model and runs classification.
- `download_models.py`: downloads the pinned model files for a new checkout.
- `requirements.txt`: Python dependencies.
- `model_manifest.json`: exact source/model revisions and file checksums.

For a fresh checkout, run these once from the project folder, then select its
`.venv` kernel in VS Code:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python download_models.py
```

The actual [OmniJev adapter and decision heads](https://huggingface.co/tinnel123/OmniJev-0.8B)
and [Qwen3.5-0.8B backbone](https://huggingface.co/Qwen/Qwen3.5-0.8B) live in `models/`
(about 1.89 GB). [Upstream source](https://github.com/tinnel123666888/OmniJev) lives
in `vendor/`. Loading and inference use those local files. Large assets and the
Python environment are ignored by Git; the download helper reproduces them.

The helper disables widget progress bars and uses a small loader adjustment for
device/precision selection. Text is supplied in the model's question instructions
with a blank image, as required by the upstream interface. The original downloaded
weights are unchanged. This baseline runs on CPU on the prepared Mac; it is an
inference demo, not an accuracy evaluation or pruning benchmark.
