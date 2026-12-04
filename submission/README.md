# Decision-aware pruning for efficient typed decision models

Sivangi Chatterjee, Amit Ramasubramanian, Tien Dee Lin · ESE 6800

[**Open in Google Colab**](https://colab.research.google.com/github/sivangichatterjee/Decision-Aware-Pruning-for-Efficient-Typed-Decision-Models/blob/reproducible-submission/submission/reproduce.ipynb) and choose **Runtime → Run all**. The default run uses a CPU. It reads the included predictions and timings, rebuilds the presentation tables and figure, and checks the headline results. Colab downloads the small submission folder automatically. No model download or access token is needed for this analysis.

## What you will reproduce

| Experiment | Result to look for |
| --- | --- |
| Skip layers for one question | On the held-out T4 test, the ranked eight with compensation achieved **1.26X** speedup over the full model. Against FastJEV 6, accuracy changed by **+1.80 points on AI2D** and **−0.22 points on calibrated POPE**. The ranked-six primary comparison fell short on AI2D. |
| Pack questions about one photo | From 1 to 16 questions per request, the median paired speedup was **6.92X** for the full model and **6.41X** with six layers skipped in both stages. Each configuration matched all **640** of its own single-question answers. |
| Reuse an image across requests | The T4 follow-up measured **1.04X / 1.20X** for exact reuse and **1.53X / 1.96X** for single-pass reuse on AI2D / POPE, weighting first and repeat requests by their frequency in each dataset. |

## Run locally

Use Python **3.10–3.13**. Download and unzip this branch or clone it with the commands below. Work inside `submission/`. You can copy this folder to another computer. After installation, the default notebook runs offline.

```sh
git clone --depth 1 --single-branch --branch reproducible-submission https://github.com/sivangichatterjee/Decision-Aware-Pruning-for-Efficient-Typed-Decision-Models.git omnijev-repro
cd omnijev-repro/submission
```

**macOS or Linux**

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m jupyterlab reproduce.ipynb
```

**Windows PowerShell**

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyterlab reproduce.ipynb
```

In JupyterLab choose **Run → Run All Cells**. For an HTML report, use the same environment’s Python with `-m nbconvert --to html --execute reproduce.ipynb --ExecutePreprocessor.timeout=-1 --output results.html`.

## Run new predictions on a GPU

Use an NVIDIA GPU runtime in Colab or Linux x86-64 with a CUDA 12.6-compatible driver and Python 3.11 or 3.12. The recorded runs used a **16 GB Tesla T4**. Change one setting in the notebook’s first code cell and choose **Run All**.

| Setting | `"smoke"` | `"full"` |
| --- | --- | --- |
| `PRUNING_RUN` | Fit the two compensation maps on the original 64 training questions per task. Evaluate eight held-out questions per task and model. | Evaluate dense OmniJev, FastJEV 6 and ranked eight on 1,884 AI2D and 7,756 POPE questions. Allow hours on one GPU. |
| `PACKING_RUN` | Warm up on one photo, then time two questions on each of two photos. | Repeat the question-packing experiment with three warm-up photos, 40 measured photos, five pack sizes and three model settings. |

The first GPU run downloads public model weights (about 1.9 GB), the required datasets and an isolated CUDA Python environment. Allow additional disk space for PyTorch and its CUDA libraries. Each run writes predictions, timings and environment information under `runs/`. Set `ESE6800_CACHE` to choose the cache directory or `ESE6800_GPU_PYTHON` to select another installed Python interpreter.

The pruning rerun uses the original test split, frozen POPE offsets and timing questions. It interleaves the three headline configurations. The archived timing run interleaved six. Hardware, precision and the timing schedule can change measured speedups. Fresh predictions are compared with the archived answers by question ID. Cross-request image reuse uses the saved measurements. The CPU workflow was tested on macOS with Python 3.10 and 3.13. The GPU dependencies were resolved for Linux. A fresh end-to-end CUDA run of this packaged notebook remains unverified.

## Where the data came from

The [integrated source commit is 3b368a2](https://github.com/sivangichatterjee/Decision-Aware-Pruning-for-Efficient-Typed-Decision-Models/tree/3b368a2729cc5671414bef2bc04ba05a44dbdd9c). The bundled files preserve the question IDs and measurements used for each comparison.

| Included files | Original experiments and logs |
| --- | --- |
| `data/pruning/` | [Layer selection](https://github.com/sivangichatterjee/Decision-Aware-Pruning-for-Efficient-Typed-Decision-Models/tree/3b368a2/experiments/layer_selection), [layer-count sweep and original-six test](https://github.com/sivangichatterjee/Decision-Aware-Pruning-for-Efficient-Typed-Decision-Models/tree/3b368a2/experiments/layer_curve), [held-out compensation test](https://github.com/sivangichatterjee/Decision-Aware-Pruning-for-Efficient-Typed-Decision-Models/tree/3b368a2/iteration_results/iter9_test) |
| `data/requests/` | [Question packing](https://github.com/sivangichatterjee/Decision-Aware-Pruning-for-Efficient-Typed-Decision-Models/tree/3b368a2/experiments/c1_packing), [image reuse across requests](https://github.com/sivangichatterjee/Decision-Aware-Pruning-for-Efficient-Typed-Decision-Models/tree/3b368a2/iteration_results/c2_followup) |

The model is the [OmniJev-0.8B adapter](https://huggingface.co/tinnel123/OmniJev-0.8B) with the [Qwen3.5-0.8B backbone](https://huggingface.co/Qwen/Qwen3.5-0.8B), served through [FastJEV](https://github.com/JieMaMagic/FastJEV/tree/638f4eb09eb8f44a7f1e8fcadc666e2ab945c205). The tasks are multiple-choice questions about [AI2D diagrams](https://huggingface.co/datasets/lmms-lab/ai2d) and yes/no questions about [POPE photos](https://huggingface.co/datasets/lmms-lab/POPE).
