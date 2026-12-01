"""ESE 6800 · Iteration 9 pre-registered test (E0) on Modal T4s.

Runs the committed iter9_framework_colab.ipynb itself (cells executed in order), not a re-implementation, so the test uses
exactly the pre-registered code, configurations, offsets and temperatures. Only three things change from Colab:
  * Drive is replaced by a Modal Volume (each container works on a private local copy of the results folder);
  * RUN_SQA is off (development-only benchmark, not part of the test);
  * §18 accepts test_cap_amendment.json (full test set) next to the original 2,000-question POPE cap. Both are reported.

Steps (run from the folder holding this file, the notebook, the amendment and the unzipped iter9_t4_float16/):
  modal run omnijev_modal.py --step upload      # put iter9_t4_float16/ + amendment on the Volume (no GPU)
  modal run omnijev_modal.py --step prepare     # download weights + AI2D/POPE into the Volume once (CPU only)
  modal run omnijev_modal.py --step gate        # one T4: rebuild iteration 9 from its files, recompute 80 dev answers
  modal run omnijev_modal.py --step test        # 2 shards per configuration in parallel, then the timing + endpoints
  modal run omnijev_modal.py --step finalize    # only the last part of "test" (merge, timing, endpoints), if it stopped
"""
import glob
import hashlib
import json
import os
import re
import shutil
import sys
import time

import modal

APP = modal.App("ese6800-iter9-test")
VOL = modal.Volume.from_name("ese6800-omnijev", create_if_missing=True)
V = "/vol"
ROOT_V = f"{V}/ese6800_omnijev"          # weights/  results/iter9_t4_float16/  shards/  results/iter9_t4_float16_test/
RUN = "iter9_t4_float16"
LOCAL_ROOT = "/work/ese6800_omnijev"      # private per-container copy (DRIVE_ROOT inside the notebook)
NB = "/root/iter9_framework_colab.ipynb"
HERE = os.path.dirname(os.path.abspath(__file__))

FASTJEV_COMMIT = "638f4eb09eb8f44a7f1e8fcadc666e2ab945c205"
TEAM_COMMIT = "2d8e47da58edb5b4e009742d526d9d6cb9ba57b8"
REGISTERED_CAP = {"ai2d": None, "pope": 2000}

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install("torch==2.7.1", "torchvision==0.22.1", "triton==3.3.1",
                 index_url="https://download.pytorch.org/whl/cu126")
    .pip_install("transformers==5.17.0", "peft==0.21.0", "accelerate==1.15.0", "safetensors==0.8.0", "fla-core==0.5.2",
                 "numpy>=2.1,<2.5", "pillow>=11", "datasets", "huggingface_hub[hf_xet]", "matplotlib",
                 "scikit-learn", "scipy", "pandas", "ipython")
    .run_commands(
        # torchao is REMOVED, not upgraded: peft 0.21.0 rejects old torchao, and new torchao needs a newer torch.
        "pip uninstall -y torchaudio torchao || true",
        f"git clone -q https://github.com/JieMaMagic/FastJEV /content/FastJEV && "
        f"git -C /content/FastJEV checkout -q {FASTJEV_COMMIT}",
        "pip install -q --no-deps -e /content/FastJEV",
        "(git clone -q -b tien-dee-layer-selection "
        "https://github.com/sivangichatterjee/Decision-Aware-Pruning-for-Efficient-Typed-Decision-Models "
        f"/content/team_repo && git -C /content/team_repo checkout -q {TEAM_COMMIT}) "
        "|| echo 'team repo unavailable: decision register D15/D16 will read MISSING (not used by the test)'",
    )
    .add_local_file(os.path.join(HERE, "patch_fastjev.py"), "/root/patch_fastjev.py", copy=True)
    .run_commands("python /root/patch_fastjev.py", "pip uninstall -y torchao || true")
    .env({"HF_HUB_DISABLE_PROGRESS_BARS": "1", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_file(os.path.join(HERE, "iter9_framework_colab.ipynb"), NB)
)

GPU_KW = dict(image=image, gpu="T4", volumes={V: VOL}, cpu=4.0, memory=16384)


# ----------------------------------------------------------------------------------------------- notebook execution
class Tee:
    def __init__(self, path):
        self.f, self.o = open(path, "a"), sys.__stdout__
    def write(self, x):
        self.o.write(x); self.f.write(x)
    def flush(self):
        self.o.flush(); self.f.flush()


def _display(obj, *a, **k):
    data = getattr(obj, "data", None)
    print(data if isinstance(data, str) else repr(obj))


def load_cells():
    nb = json.load(open(NB))
    return {i: "".join(c["source"]) for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code"}


def patch_cell1(src, other_gpu=False):
    out = src.replace('DRIVE_ROOT = "/content/drive/MyDrive/ese6800_omnijev"', f'DRIVE_ROOT = "{LOCAL_ROOT}"')
    if other_gpu:   # timing-only run on another GPU: native dtype and kernel, but read/write the T4 run's (copied) files
        assert "RUN_NAME = RUN_NAME + _sfx" in out
        out = out.replace("RUN_NAME = RUN_NAME + _sfx", f'RUN_NAME = "{RUN}"')
    out = out.replace("from google.colab import drive\n", "").replace('drive.mount("/content/drive")\n', "")
    out = out.replace("RUN_SQA    = True", "RUN_SQA    = False")
    assert "google.colab" not in out and "drive.mount" not in out and LOCAL_ROOT in out and "RUN_SQA    = False" in out, \
        "§0 of the notebook changed: re-check patch_cell1"
    return out


AMEND_OLD = ('    assert plan.get("test_cap") == TEST_MAX_PER_DS, '
             'f"TEST_MAX_PER_DS changed since pre-registration ({plan.get(\'test_cap\')} then)"')
AMEND_NEW = ('    _amend = json.load(open(f"{OUT}/test_cap_amendment.json")) if os.path.exists(f"{OUT}/test_cap_amendment.json") else None\n'
             '    assert TEST_MAX_PER_DS == plan.get("test_cap") or (_amend is not None and TEST_MAX_PER_DS == _amend["test_cap"] and '
             '_amend["preregistration_sha256"] == hashlib.sha256(open(PREREG, "rb").read()).hexdigest()), '
             '"TEST_MAX_PER_DS is neither the pre-registered cap nor the amended one"')


def patch_cell58(src):
    assert AMEND_OLD in src, "§18 of the notebook changed: re-check patch_cell58"
    return src.replace(AMEND_OLD, AMEND_NEW)


def run_cells(G, cells, idxs):
    for i in idxs:
        t = time.time()
        print(f"\n===== cell {i} =====", flush=True)
        exec(compile(cells[i], f"<notebook cell {i}>", "exec"), G)
        if i == 4:
            G["display"] = _display
        print(f"===== cell {i} done in {time.time() - t:.0f} s", flush=True)


def stage_local(merge=False):
    """Private copy of the results folder, weights and dataset cache; optionally merge the test shards into it."""
    t = time.time()
    os.makedirs(f"{LOCAL_ROOT}/results", exist_ok=True); os.makedirs("/content", exist_ok=True)
    VOL.reload()
    src = f"{ROOT_V}/results/{RUN}"
    assert os.path.exists(f"{src}/preregistration.json"), f"{src} missing: run --step upload first"
    shutil.copytree(src, f"{LOCAL_ROOT}/results/{RUN}", dirs_exist_ok=True)
    assert os.path.isdir(f"{ROOT_V}/weights"), "weights missing: run --step prepare first"
    shutil.copytree(f"{ROOT_V}/weights", f"{LOCAL_ROOT}/weights", dirs_exist_ok=True)
    if os.path.isdir(f"{V}/hf"):
        shutil.copytree(f"{V}/hf", "/root/hf", dirs_exist_ok=True)
    os.environ["HF_HOME"] = "/root/hf"
    if merge:
        merge_shards(f"{LOCAL_ROOT}/results/{RUN}")
    print(f"staged in {time.time() - t:.0f} s", flush=True)


def setup(merge=False, other_gpu=False):
    """Rebuild iteration 9 from its saved files: every code cell up to and including §16 (pre-registration check)."""
    stage_local(merge)
    cells = load_cells()
    cells[1] = patch_cell1(cells[1], other_gpu)
    G = {"__name__": "__main__"}
    run_cells(G, cells, [i for i in sorted(cells) if 1 <= i <= 54 and i != 3])   # cell 3 = Colab install (in the image)
    plan = json.load(open(G["PREREG"]))
    assert plan["test_hash"] == G["TEST_HASH"], "test split differs from the pre-registered one"
    for n, s in {**plan.get("components", {}), **plan["configs"]}.items():
        if n not in G["SPECS"]:
            G["SPECS"][n] = s
    return G, cells, plan


def rows_rel(G, config, tag):
    return f"rows/{G['slug'](G['ALIAS'].get(config, config))}__{tag}.jsonl"


def gate_check(G, config, n=40):
    """Recompute n + n development answers for one configuration and compare with the rows saved on Colab."""
    out = {"config": config}
    flips, maxdp, tot = 0, 0.0, 0
    for ds in ("ai2d", "pope"):
        items = G["SETS"][ds][:n]
        saved = G["run_eval"](config, items, f"dev_{ds}")             # cached rows from the Colab T4 run
        fresh = G["run_eval"](config, items, f"modalgate_{ds}")       # new file: computed here
        for it in items:
            a, b = saved[it["id"]]["p"], fresh[it["id"]]["p"]
            maxdp = max(maxdp, max(abs(a[k] - b[k]) for k in a))
            flips += max(a, key=a.get) != max(b, key=b.get); tot += 1
    out.update({"questions": tot, "decisions_differ": int(flips), "max_abs_dp": float(maxdp)})
    print(f"[GATE] {config}: {flips}/{tot} decisions differ from the Colab rows, max |Δp| {maxdp:.2e}", flush=True)
    return out


def test_items(G, part, nparts):
    """Contiguous slice `part` of the concatenated test list (all AI2D, then all POPE), as notebook items per dataset."""
    full = [("ai2d", i) for i in G["TEST_IDX"]["ai2d"]] + [("pope", i) for i in G["TEST_IDX"]["pope"]]
    lo, hi = part * len(full) // nparts, (part + 1) * len(full) // nparts
    out = {"ai2d": [], "pope": []}
    for ds, i in full[lo:hi]:
        out[ds].append(G["ai2d_item"](i) if ds == "ai2d" else G["pope_item"](i))
    return {ds: v for ds, v in out.items() if v}


def merge_shards(out_dir):
    files = sorted(glob.glob(f"{ROOT_V}/shards/*__part*of*.jsonl"))
    groups = {}
    for f in files:
        groups.setdefault(os.path.basename(f).split("__part")[0], []).append(f)
    for key, fs in groups.items():
        rows = {}
        for f in fs:
            for line in open(f):
                if line.strip():
                    r = json.loads(line); rows[r["id"]] = line if line.endswith("\n") else line + "\n"
        dst = f"{out_dir}/rows/{key}.jsonl"
        with open(dst, "w") as fh:
            fh.writelines(rows.values())
        print(f"merged {len(fs)} shard file(s) -> {key}.jsonl ({len(rows)} rows)", flush=True)
    return {k: len(v) for k, v in groups.items()}


# ----------------------------------------------------------------------------------------------------- Modal functions
@APP.function(image=image, volumes={V: VOL}, cpu=4.0, memory=16384, timeout=3600)
def prepare():
    os.environ["HF_HOME"] = f"{V}/hf"
    from huggingface_hub import snapshot_download
    from datasets import load_dataset
    cfg = json.load(open("/content/FastJEV/fastjev/configs/0.8B.json"))
    for art, name in (("adapter", "OmniJev-0.8B"), ("base", "Qwen3.5-0.8B")):
        a = cfg["artifacts"][art]
        snapshot_download(a["repo"], revision=a["revision"], local_dir=f"{ROOT_V}/weights/{name}")
    for repo in ("lmms-lab/ai2d", "lmms-lab/POPE"):
        print(repo, len(load_dataset(repo, split="test")))
    rows = os.listdir(f"{ROOT_V}/results/{RUN}/rows")
    assert not [f for f in rows if "__test_" in f], "the uploaded folder already holds test rows"
    VOL.commit()
    return {"rows_files": len(rows), "weights": sorted(os.listdir(f"{ROOT_V}/weights"))}


@APP.function(**GPU_KW, timeout=2 * 3600)
def gate(configs: list):
    sys.stdout = Tee("/tmp/gate.log")
    G, _, plan = setup()
    res = {"prereg_matches": bool(G.get("same")), "gates": [gate_check(G, c) for c in configs],
           "gpu": G.get("gpu"), "reused_files": len(G.get("REUSED", []))}
    sys.stdout.flush()
    os.makedirs(f"{ROOT_V}/logs", exist_ok=True); shutil.copy("/tmp/gate.log", f"{ROOT_V}/logs/gate.log"); VOL.commit()
    return res


@APP.function(**GPU_KW, timeout=4 * 3600)
def shard(config: str, part: int, nparts: int, strict: bool = True, explore: bool = False):
    sys.stdout = Tee(f"/tmp/shard_{part}.log")
    G, _, plan = setup()
    if explore:   # post-hoc configurations: must be one of iteration 9's development configurations
        assert G["ALIAS"].get(config, config) in G["SPECS"], f"{config} is not an iteration 9 development configuration"
    else:
        assert config in plan["configs"], f"{config} is not a pre-registered configuration"
    g = gate_check(G, config)
    if strict and (g["decisions_differ"] > 2 or g["max_abs_dp"] > 5e-2):
        raise RuntimeError(f"gate failed for {config}: {g}. Rerun with --no-strict only after deciding this is acceptable.")
    t = time.time()
    written = {}
    os.makedirs(f"{ROOT_V}/shards", exist_ok=True)
    for ds, items in test_items(G, part, nparts).items():
        G["run_eval"](config, items, f"test_{ds}")
        rel = rows_rel(G, config, f"test_{ds}")
        name = os.path.basename(rel)[:-len(".jsonl")]
        dst = f"{ROOT_V}/shards/{name}__part{part}of{nparts}.jsonl"
        shutil.copy(f"{G['OUT']}/{rel}", dst); written[ds] = len(items)
        VOL.commit()
    print(f"[SHARD] {config} part {part}/{nparts}: {written} questions in {time.time() - t:.0f} s", flush=True)
    return {"config": config, "part": part, "questions": written, "gate": g}


@APP.function(**GPU_KW, timeout=3 * 3600)
def finalize():
    sys.stdout = Tee("/tmp/finalize.log")
    G, cells, plan = setup(merge=True)
    OUT = G["OUT"]
    # coverage: every pre-registered configuration should have every test question (else §18 computes the rest here)
    for c in plan["configs"]:
        for ds in ("ai2d", "pope"):
            p = f"{OUT}/{rows_rel(G, c, f'test_{ds}')}"
            have = {json.loads(l)["id"] for l in open(p)} if os.path.exists(p) else set()
            print(f"[COVERAGE] {c} {ds}: {len(have)}/{len(G['TEST_IDX'][ds])}", flush=True)
    G["RUN_TEST"] = True
    try:
        run_cells(G, cells, [56])          # §17 kernel-time check on the chosen configurations
    except Exception as e:  # informative only
        print("§17 failed (not an endpoint):", repr(e))
    amend = json.load(open(f"{OUT}/test_cap_amendment.json"))
    c58 = patch_cell58(cells[58])
    results = {}
    for label, cap in (("full", amend["test_cap"]), ("registered", REGISTERED_CAP)):
        print(f"\n\n########## §18 TEST: {label} test set, cap {cap} ##########", flush=True)
        G["TEST_MAX_PER_DS"] = dict(cap)
        exec(compile(c58, "<notebook cell 58 (amended)>", "exec"), G)
        shutil.copy(f"{OUT}/results.json", f"{OUT}/results_test_{label}.json")
        results[label] = G["RESULTS"]["test"]
    for i in (62, 64):                    # §20 summary, §21 dashboard
        try:
            run_cells(G, cells, [i])
        except Exception as e:
            print(f"cell {i} failed (report only):", repr(e))
    sys.stdout.flush()
    shutil.copy("/tmp/finalize.log", f"{OUT}/finalize.log")
    dst = f"{ROOT_V}/results/{RUN}_test"
    shutil.copytree(OUT, dst, dirs_exist_ok=True); VOL.commit()
    return {"log": open("/tmp/finalize.log").read(),
            "results_full": json.dumps(results["full"], default=float),
            "results_registered": json.dumps(results["registered"], default=float)}


EXPLORE = ["FastJEV 6 [our hooks] +comp", "FastJEV 6 +prefix", "FastJEV 6 +prefix +comp", "FastJEV 8",
           "FastJEV 8 +prefix +comp", "Tien ranked 8 +prefix",
           "FastJEV 8 +prefix", "FastJEV 11 +prefix"]          # added 1 Dec: simplest method (no maps) and where it breaks
# (A, B): A − B on the test split. Exploratory: chosen after the pre-registered test, so no multiplicity claim.
EXPLORE_PAIRS = [
    ("FastJEV 6 [our hooks] +comp", "FastJEV 6"),        # maps alone (branches only)
    ("FastJEV 6 +prefix", "FastJEV 6"),                  # prefix skipping alone
    ("FastJEV 6 +prefix +comp", "FastJEV 6 +prefix"),    # maps on top of prefix skipping
    ("FastJEV 6 +prefix +comp", "FastJEV 6"),            # both, on FastJEV's own mask
    ("FastJEV 6 +prefix +comp", "FastJEV 11"),           # both, at FastJEV 11's speed
    ("FastJEV 8 +prefix +comp", "FastJEV 8"),
    ("FastJEV 8 +prefix +comp", "FastJEV 6"),
    ("FastJEV 8 +prefix +comp", "FastJEV 11"),
    ("Tien ranked 6 +prefix +comp", "FastJEV 6 +prefix +comp"),   # does the ranking matter? (6 layers)
    ("Tien ranked 8 +prefix +comp", "FastJEV 8 +prefix +comp"),   # does the ranking matter? (8 layers)
    ("Tien ranked 8 +prefix +comp", "Tien ranked 8 +prefix"),     # maps on F's mask
    ("FastJEV 8 +prefix", "FastJEV 6"),                  # simplest method: FastJEV's 8-layer mask, also in the prefix, no maps
    ("FastJEV 8 +prefix", "FastJEV 11"),
    ("FastJEV 8 +prefix +comp", "FastJEV 8 +prefix"),    # maps on FastJEV 8 +prefix
    ("FastJEV 11 +prefix", "FastJEV 11"),                # where prefix skipping breaks
]


@APP.function(**GPU_KW, timeout=3 * 3600)
def explore_finalize():
    """Post-hoc held-out ladder: every pre-registered + exploratory configuration, one interleaved timing block, kernel time."""
    import numpy as np
    import torch
    from torch.profiler import profile as tprof, ProfilerActivity
    sys.stdout = Tee("/tmp/explore.log")
    G, cells, plan = setup(merge=True)
    OUT = G["OUT"]
    names = list(plan["configs"]) + [n for n in EXPLORE if n not in plan["configs"]]
    TEST = {"ai2d": [G["ai2d_item"](i) for i in G["TEST_IDX"]["ai2d"]], "pope": [G["pope_item"](i) for i in G["TEST_IDX"]["pope"]]}
    for n in names:
        for ds in TEST:
            p = f"{OUT}/{rows_rel(G, n, f'test_{ds}')}"
            have = sum(1 for _ in open(p)) if os.path.exists(p) else 0
            print(f"[COVERAGE] {n} {ds}: {have}/{len(TEST[ds])}", flush=True)
    TR = {(n, ds): G["run_eval"](n, TEST[ds], f"test_{ds}") for n in names for ds in TEST}

    # one interleaved timing block for all configurations (same protocol as §18: 3 rounds x 100 items per dataset)
    nT, med = 100, []
    for rnd in range(3):
        m, _ = G["time_block"](names, {ds: TEST[ds][rnd * (nT + 3):] for ds in TEST}, nT, f"{OUT}/latency_explore_r{rnd}.json")
        med.append(m)
    SP = {n: {ds: float(np.median([mm["dense"][ds] / mm[n][ds] for mm in med])) for ds in TEST} for n in names}
    sp = lambda n: float(np.mean([SP[n][ds] for ds in TEST]))

    # GPU kernel time and kernel launches per request (as §17, for every configuration)
    dev_t = lambda e: getattr(e, "self_device_time_total", getattr(e, "self_cuda_time_total", 0))
    its = G["SETS"]["ai2d"][-10:] + G["SETS"]["pope"][-10:]; PROF = {}
    for n in names:
        spec = G["SPECS"][G["ALIAS"].get(n, n)]
        with G["use"](spec):
            for it in its[:2]: G["ask"](spec, it)
            with tprof(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                for it in its: G["ask"](spec, it)
                torch.cuda.synchronize()
        ka = prof.key_averages()
        PROF[n] = {"gpu_ms": sum(dev_t(e) for e in ka) / 1000 / len(its),
                   "launches": sum(e.count for e in ka if e.key in ("cudaLaunchKernel", "cuLaunchKernel", "cudaLaunchKernelExC")) / len(its)}

    prim = lambda n, ds: G["offset_rows"](TR[(n, ds)], G["bc_offset"](n)) if ds == "pope" else TR[(n, ds)]
    print("\n########## EXPLORATORY (post-hoc) held-out table ##########")
    print("| config | speedup AI2D / POPE | mean | GPU-kernel speedup | real-work share | launches | AI2D | POPE raw | POPE bias-corr. | POPE AUC | yes % |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    table = {}
    for n in sorted(names, key=sp):
        kt = PROF["dense"]["gpu_ms"] / PROF[n]["gpu_ms"]
        share = (kt - 1) / max(sp(n) - 1, 1e-6) if n != "dense" else float("nan")
        yn = G["yes_no"](TR[(n, "pope")]) or {}
        row = {"speed": SP[n], "speed_mean": sp(n), "kernel_speedup": kt, "real_share": share, "launches": PROF[n]["launches"],
               "ai2d": G["summarize"](TR[(n, "ai2d")])["acc"], "pope_raw": G["summarize"](TR[(n, "pope")])["acc"],
               "pope_bc": G["summarize"](prim(n, "pope"))["acc"], "auc": G["pope_auc"](TR[(n, "pope")]),
               "yes": yn.get("yes_rate", float("nan")), "offset": G["bc_offset"](n)}
        table[n] = row
        print(f"| {n} | {SP[n]['ai2d']:.2f} / {SP[n]['pope']:.2f} | {sp(n):.2f} | {kt:.2f} | {100 * share:.0f}% | {PROF[n]['launches']:.0f} | "
              f"{row['ai2d']:.1f} | {row['pope_raw']:.1f} | {row['pope_bc']:.1f} | {row['auc']:.1f} | {row['yes']:.1f} |")
    print("\n########## EXPLORATORY paired differences (test split, 95% bootstrap, no multiplicity correction) ##########")
    pairs = {}
    for a, b in EXPLORE_PAIRS:
        if a not in names or b not in names: continue
        res = {ds: G["paired"](prim(a, ds), prim(b, ds), B=5000) for ds in TEST}
        pairs[f"{a} − {b}"] = res
        print(f"EXPLORE: {a} − {b} | " + " | ".join(
            f"{ds.upper()} Δ {r['d_acc']:+.2f} [{r['d_acc_ci'][0]:+.2f}, {r['d_acc_ci'][1]:+.2f}] p {r['p']:.3g}" for ds, r in res.items())
            + f" | speedup {sp(a):.2f} vs {sp(b):.2f}", flush=True)
    out = {"table": table, "pairs": pairs, "profile": PROF, "speed": SP}
    json.dump(out, open(f"{OUT}/explore_test.json", "w"), indent=1, default=float)
    sys.stdout.flush(); shutil.copy("/tmp/explore.log", f"{OUT}/explore.log")
    shutil.copytree(OUT, f"{ROOT_V}/results/{RUN}_test", dirs_exist_ok=True); VOL.commit()
    return {"log": open("/tmp/explore.log").read(), "json": json.dumps(out, default=float)}


@APP.function(image=image, volumes={V: VOL}, cpu=2.0, memory=8192, timeout=1800)
def pope_categories():
    """POPE question index -> category (random / popular / adversarial), from the dataset cached on the Volume. CPU only."""
    os.environ["HF_HOME"] = f"{V}/hf"
    from datasets import load_dataset
    ds = load_dataset("lmms-lab/POPE", split="test").select_columns(["category"])
    return {f"pope-{i}": c for i, c in enumerate(ds["category"])}


REGIME_GPUS = ["L4"]


@APP.function(**{**GPU_KW, "gpu": "L4"}, timeout=3 * 3600)
def regime():
    """Timing only, on another GPU type (set with .with_options(gpu=...)): native dtype and Gated DeltaNet kernel.
    Same 12 configurations, same test items and protocol as explore_finalize's T4 block; plus GPU kernel time and launches.
    Accuracy is not measured here (it comes from the T4 rows)."""
    import numpy as np
    import platform
    import torch
    from torch.profiler import profile as tprof, ProfilerActivity
    sys.stdout = Tee("/tmp/regime.log")
    G, cells, plan = setup(merge=False, other_gpu=True)
    gpu_name = torch.cuda.get_device_name()
    cpu = subprocess_out(["bash", "-c", "lscpu | grep 'Model name' | head -1"]).split(":")[-1].strip()
    print(f"[REGIME] GPU {gpu_name} | dtype {G['DTYPE']} | fla {G['FLA']} | CPU {cpu}", flush=True)
    names = list(plan["configs"]) + [n for n in EXPLORE if n not in plan["configs"]]
    TEST = {"ai2d": [G["ai2d_item"](i) for i in G["TEST_IDX"]["ai2d"][:320]],
            "pope": [G["pope_item"](i) for i in G["TEST_IDX"]["pope"][:320]]}
    tag = re.sub(r"[^a-z0-9]+", "", gpu_name.lower().replace("nvidia", ""))[:16] + "_" + os.environ.get("MODAL_TASK_ID", "x")[-6:]
    nT, med = 100, []
    for rnd in range(3):
        m, _ = G["time_block"](names, {ds: TEST[ds][rnd * (nT + 3):] for ds in TEST}, nT, f"/tmp/latency_regime_{tag}_r{rnd}.json")
        med.append(m)
    SP = {n: {ds: float(np.median([mm["dense"][ds] / mm[n][ds] for mm in med])) for ds in TEST} for n in names}
    MS = {n: {ds: float(np.median([mm[n][ds] for mm in med])) for ds in TEST} for n in names}
    dev_t = lambda e: getattr(e, "self_device_time_total", getattr(e, "self_cuda_time_total", 0))
    its = G["SETS"]["ai2d"][-10:] + G["SETS"]["pope"][-10:]; PROF = {}
    for n in names:
        spec = G["SPECS"][G["ALIAS"].get(n, n)]
        with G["use"](spec):
            for it in its[:2]: G["ask"](spec, it)
            with tprof(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                for it in its: G["ask"](spec, it)
                torch.cuda.synchronize()
        ka = prof.key_averages()
        PROF[n] = {"gpu_ms": sum(dev_t(e) for e in ka) / 1000 / len(its),
                   "launches": sum(e.count for e in ka if e.key in ("cudaLaunchKernel", "cuLaunchKernel", "cudaLaunchKernelExC")) / len(its)}
    print(f"\n########## REGIME {gpu_name} ({G['DTYPE']}, {G['FLA']}) ##########")
    print("| config | wall ms AI2D / POPE | wall speedup (mean) | GPU kernel ms | kernel speedup | GPU busy % | launches |")
    print("|---|---|---|---|---|---|---|")
    sp = lambda n: float(np.mean([SP[n][ds] for ds in TEST]))
    for n in sorted(names, key=sp):
        busy = 100 * PROF[n]["gpu_ms"] / float(np.mean([MS[n][ds] for ds in TEST]))
        print(f"| {n} | {MS[n]['ai2d']:.1f} / {MS[n]['pope']:.1f} | {sp(n):.2f} | {PROF[n]['gpu_ms']:.1f} | "
              f"{PROF['dense']['gpu_ms'] / PROF[n]['gpu_ms']:.2f} | {busy:.0f} | {PROF[n]['launches']:.0f} |")
    out = {"gpu": gpu_name, "cpu": cpu, "dtype": G["DTYPE"], "fla": G["FLA"], "speed": SP, "ms": MS, "profile": PROF}
    os.makedirs(f"{ROOT_V}/regime", exist_ok=True)
    json.dump(out, open(f"{ROOT_V}/regime/regime_{tag}.json", "w"), indent=1, default=float)
    sys.stdout.flush(); shutil.copy("/tmp/regime.log", f"{ROOT_V}/regime/regime_{tag}.log"); VOL.commit()
    return {"tag": tag, "log": open("/tmp/regime.log").read(), "json": json.dumps(out, default=float)}


def subprocess_out(cmd):
    import subprocess
    try:
        return subprocess.run(cmd, capture_output=True, text=True).stdout
    except Exception:
        return ""


# --------------------------------------------------------------------------------------------------------- entrypoint
CONFIGS = ["dense", "FastJEV 6", "Tien ranked 6 +prefix +comp", "FastJEV 11", "FastJEV-J 13 [our calib]",
           "Tien ranked 8 +prefix +comp"]


def _save_final(r):
    os.makedirs("modal_out", exist_ok=True)
    open("modal_out/finalize.log", "w").write(r["log"])
    open("modal_out/results_test_full.json", "w").write(r["results_full"])
    open("modal_out/results_test_registered.json", "w").write(r["results_registered"])
    print("saved modal_out/finalize.log, results_test_full.json, results_test_registered.json")
    print("\n".join(l for l in r["log"].splitlines() if any(k in l for k in ("PRIMARY", "SECONDARY", "CLAIM", "| ", "######"))))


@APP.local_entrypoint()
def main(step: str = "gate", parts: int = 2, strict: bool = True, gpus: str = ""):
    if step == "upload":
        local = os.path.join(HERE, RUN)
        assert os.path.exists(os.path.join(local, "preregistration.json")), f"unzip the Drive folder so that {local}/ exists"
        with VOL.batch_upload(force=True) as b:
            b.put_directory(local, f"/ese6800_omnijev/results/{RUN}")
            b.put_file(os.path.join(HERE, "test_cap_amendment.json"), f"/ese6800_omnijev/results/{RUN}/test_cap_amendment.json")
        print("uploaded", local, "and test_cap_amendment.json")
    elif step == "prepare":
        print(prepare.remote())
    elif step == "gate":
        print(json.dumps(gate.remote(["Tien ranked 6 +prefix +comp", "FastJEV 11"]), indent=1))
    elif step == "test":
        jobs = [(c, p, parts, strict) for c in CONFIGS for p in range(parts)]
        print(f"{len(jobs)} shards: {len(CONFIGS)} configurations x {parts} parts")
        for r in shard.starmap(jobs, return_exceptions=True):
            print(r)
        _save_final(finalize.remote())
    elif step == "finalize":
        _save_final(finalize.remote())
    elif step in ("explore", "explore_finalize"):
        if step == "explore":
            done = set()
            try:
                done = {e.path.split("/")[-1].split("__test_")[0] for e in VOL.listdir("/ese6800_omnijev/shards")}
            except Exception:
                pass
            slug_ = lambda n: re.sub(r"[^a-z0-9]+", "_", n.lower()).strip("_")
            todo = [c for c in EXPLORE if slug_(c) not in done]
            print("already on the Volume (skipped):", [c for c in EXPLORE if c not in todo])
            jobs = [(c, 0, 1, strict, True) for c in todo]
            print(f"{len(jobs)} exploratory shards (one GPU each)")
            for r in shard.starmap(jobs, return_exceptions=True):
                print(r)
        r = explore_finalize.remote()
        os.makedirs("modal_out", exist_ok=True)
        open("modal_out/explore.log", "w", encoding="utf-8").write(r["log"])
        open("modal_out/explore_test.json", "w", encoding="utf-8").write(r["json"])
        print("saved modal_out/explore.log, explore_test.json")
        print("\n".join(l for l in r["log"].splitlines() if l.startswith(("|", "EXPLORE", "#####"))))
    elif step == "pope_categories":
        os.makedirs("modal_out", exist_ok=True)
        cats = pope_categories.remote()
        json.dump(cats, open("modal_out/pope_categories.json", "w"))
        print(f"saved modal_out/pope_categories.json ({len(cats)} questions)")
    elif step == "regime":
        os.makedirs("modal_out", exist_ok=True)
        gl = [g.strip() for g in gpus.split(",") if g.strip()] or REGIME_GPUS
        calls = [regime.with_options(gpu=g).spawn() for g in gl]
        for k, (g, c) in enumerate(zip(gl, calls)):
            try:
                r = c.get()
            except Exception as e:
                print(f"{g}: failed: {e!r}"); continue
            sfx = f"{r['tag']}_{k}" if len(gl) > 1 else r["tag"]
            open(f"modal_out/regime_{sfx}.log", "w", encoding="utf-8").write(r["log"])
            open(f"modal_out/regime_{sfx}.json", "w", encoding="utf-8").write(r["json"])
            print("\n".join(l for l in r["log"].splitlines() if l.startswith(("|", "#####", "[REGIME]"))))
    else:
        raise SystemExit("step must be upload, prepare, gate, test, finalize, explore or explore_finalize")
