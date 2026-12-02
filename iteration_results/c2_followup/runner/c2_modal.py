"""ESE 6800 · C2 follow-up: a fair FastJEV baseline under image-state reuse, and what prefix skipping is worth under reuse.

Runs the committed (fused) iter9_c2_colab.ipynb from the c2-photo-state-reuse branch: cells §0-§16 rebuild Iteration 9 from
its saved files, cell §C2 (67) defines the reuse specs. On top of that this file adds ONE new reuse mode, "exact":

  exact    the prefix is cut at the end of the picture. The picture's state is saved once per picture; the QUESTION tokens are
           then run as a continuation of the prefix (phase P, with the configuration's own prefix mask, i.e. full depth for
           FastJEV's published masks), and the branches run as usual (phase B). A reused request = question pass + branch pass.
           Results equal the configuration without reuse (up to float16 rounding), so every held-out accuracy number we
           already have holds under this kind of reuse. This is the fair "FastJEV with reuse" that keeps the question at full
           depth, which the earlier C2 run did not build.
  own_img  (existing, "fused") the question tokens move into the branch rows, so a reused request is ONE forward, but the
           question then runs under the BRANCH mask. Faster, changes accuracy.

Steps (from the folder holding this file, omnijev_modal.py, patch_fastjev.py, iter9_framework_colab.ipynb and the fused
iter9_c2_colab.ipynb; the Volume must already hold weights + iter9_t4_float16 from omnijev_modal.py --step upload/prepare):
  modal run c2_modal.py --step check                       # 1 T4: is "exact" exact? (6 configurations, 100+100 dev questions)
  modal run c2_modal.py --step timing --gpus T4,L4,A100    # interleaved timing: plain / exact / fused, first and later requests
  modal run c2_modal.py --step fused                       # 6 T4s: held-out (test) rows for the fused design
  modal run c2_modal.py --step all --gpus T4,L4,A100       # everything at once: 1 + 3 + 6 = 10 GPUs
"""
import hashlib
import json
import os
import shutil
import sys
import time

import modal

import omnijev_modal as om

APP = modal.App("ese6800-c2-followup")
HERE = os.path.dirname(os.path.abspath(__file__))
NB2 = "/root/iter9_c2_colab.ipynb"
image = (om.image
         .add_local_file(os.path.join(HERE, "iter9_c2_colab.ipynb"), NB2)
         .add_local_python_source("omnijev_modal"))
GPU_KW = dict(image=image, gpu="T4", volumes={om.V: om.VOL}, cpu=4.0, memory=16384)
OUTV = f"{om.ROOT_V}/c2followup"

# bases: no reuse ("plain"), exact reuse, fused reuse
BASES = ["dense", "FastJEV 6", "FastJEV 8", "FastJEV 11", "FastJEV-J 13 [our calib]",
         "FastJEV 6 +prefix", "FastJEV 6 +prefix +comp", "FastJEV 8 +prefix", "FastJEV 8 +prefix +comp",
         "Tien ranked 6 +prefix +comp", "Tien ranked 8 +prefix +comp"]
CHECK = ["dense", "FastJEV 6", "FastJEV 11", "FastJEV 6 +prefix +comp", "Tien ranked 6 +prefix +comp",
         "Tien ranked 8 +prefix +comp"]
PROFILE = ["dense", "FastJEV 6", "FastJEV 11", "FastJEV 6 +prefix", "Tien ranked 8 +prefix +comp"]
FUSED = ["FastJEV 6", "FastJEV 11", "FastJEV 6 +prefix +comp", "FastJEV 8 +prefix +comp",
         "Tien ranked 6 +prefix +comp", "Tien ranked 8 +prefix +comp"]

# ------------------------------------------------------------------------------------------- the new "exact" reuse mode
EXACT_SRC = r'''
import hashlib, json, torch
from mso import branch as BR
if not getattr(BR.branch_forward, "_exact", False):
    _c2_enter_fused = c2_enter
    def c2_enter(spec):
        if spec.get("c2") != "exact":
            return _c2_enter_fused(spec)
        saved = {k: C2[k] for k in ("on", "mode", "mask", "img", "last")}
        assert spec["eng"] == "dense", "reuse runs on the plain engine"
        assert spec.get("mode", "static") == "static" and not any(spec.get(k) for k in ("probe", "exit", "capture", "xP", "xB"))
        C2["on"], C2["last"], C2["mode"] = True, None, "exact"
        # the picture's state is computed with the configuration's own prefix mask (as without reuse)
        C2["mask"] = "full depth" if not spec.get("P") else json.dumps([sorted(spec["P"]), bool(spec.get("comp"))])
        return saved

    class _C2Exact:
        """prefix call -> [saved picture state] + question continuation (phase P); every later call -> branches (phase B)"""
        def __init__(self, bb): self._bb = bb
        def __getattr__(self, n): return getattr(self._bb, n)
        def __call__(self, *a, **kw):
            if not a and "pixel_values" in kw and kw.get("past_key_values") is None:
                return self._prefix(kw)
            CUR["force_ph"] = "B"
            try: return self._bb(*a, **kw)
            finally: CUR["force_ph"] = None
        def _prefix(self, kw):
            ids = kw["input_ids"]; L = int(ids.shape[1])
            ve = (ids[0] == VISION_END).nonzero()
            assert len(ve) and int(ve[-1]) + 1 < L, "exact reuse: no question tokens after the picture"
            Lb = int(ve[-1]) + 1
            pos = kw.get("position_ids")
            assert pos is not None, "exact reuse needs explicit rope positions from branch_forward"
            key = (C2["img"], C2["mask"], hashlib.md5(ids[:, :Lb].cpu().numpy().tobytes()).hexdigest())
            snap = C2["store"].get(key); hit = snap is not None
            if hit:
                C2["hits"] += 1; C2["store"].move_to_end(key)
            else:
                C2["miss"] += 1
                kw_img = {"input_ids": ids[:, :Lb], "attention_mask": torch.ones_like(ids[:, :Lb]), "use_cache": True,
                          "position_ids": pos[..., :Lb], "logits_to_keep": 1}
                for k_ in BR._PIX_KEYS:
                    if k_ in kw: kw_img[k_] = kw[k_][:, :Lb] if k_ == "mm_token_type_ids" else kw[k_]
                CUR["force_ph"] = "P"
                try: snap = self._bb(**kw_img).past_key_values
                finally: CUR["force_ph"] = None
                if C2["keep"]:
                    C2["store"][key] = snap
                    while len(C2["store"]) > C2["max"]: C2["store"].popitem(last=False)
            cache = BR.expand_cache(snap, 1)          # continue a copy; the saved state is never modified
            kw_q = {"input_ids": ids[:, Lb:], "attention_mask": torch.ones_like(ids), "past_key_values": cache,
                    "use_cache": True, "cache_position": torch.arange(Lb, L, device=ids.device),
                    "position_ids": pos[..., Lb:], "logits_to_keep": kw.get("logits_to_keep", 1)}
            CUR["force_ph"] = "P"                     # the question is prefix, exactly as without reuse
            try: out = self._bb(**kw_q)
            finally: CUR["force_ph"] = None
            C2["last"] = {"hit": hit, "Lb": Lb, "L": L}
            return out

    _BF_FUSED = BR.branch_forward
    def _branch_forward_exact(backbone, penc, rows, *a, **k):
        if C2["on"] and C2["mode"] == "exact":
            C2["last"] = None
            out = _BF0(_C2Exact(backbone), penc, rows, *a, **k)
            assert C2["last"] is not None, "exact reuse: the prefix was never requested"
            return out
        return _BF_FUSED(backbone, penc, rows, *a, **k)
    _branch_forward_exact._c2 = True; _branch_forward_exact._exact = True
    BR.branch_forward = _branch_forward_exact

def mk(b, mode):
    """reuse spec for base configuration b: mode plain (no reuse, plain engine) / exact / own_img (fused) / dense_img"""
    n = f"{b} [C2 {mode}]"
    SPECS[n] = c2_spec(b, None if mode == "plain" else mode); FAMILY[n] = f"C2 {mode}"
    return n
'''


def setup_c2(other_gpu=False):
    om.stage_local(False)
    nb = json.load(open(NB2))
    cells = {i: "".join(c["source"]) for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code"}
    assert "§C2" in "".join(nb["cells"][66]["source"]) and "def c2_spec" in cells[67], "not the fused C2 notebook"
    cells[2] = om.patch_cell1(cells[2], other_gpu)
    G = {"__name__": "__main__"}
    for i in [i for i in sorted(cells) if 2 <= i <= 55 and i != 4] + [67]:   # §0-§16 (4 = Colab install), §C2 specs
        t = time.time(); print(f"\n===== c2 notebook cell {i} =====", flush=True)
        exec(compile(cells[i], f"<c2 notebook cell {i}>", "exec"), G)
        if i == 5: G["display"] = om._display
        print(f"===== cell {i} done in {time.time() - t:.0f} s", flush=True)
    exec(compile(EXACT_SRC, "<exact reuse mode>", "exec"), G)
    missing = [b for b in set(BASES) | set(CHECK) | set(FUSED) if G["ALIAS"].get(b, b) not in G["SPECS"]]
    print("bases missing from iteration 9 (skipped):", missing, flush=True)
    return G


def _save(name, obj, log=None):
    os.makedirs(OUTV, exist_ok=True)
    json.dump(obj, open(f"{OUTV}/{name}.json", "w"), indent=1, default=float)
    if log: shutil.copy(log, f"{OUTV}/{name}.log")
    om.VOL.commit()


# --------------------------------------------------------------------------------------------------------- exactness
@APP.function(**GPU_KW, timeout=3 * 3600)
def check(n_per_ds: int = 100):
    import torch
    sys.stdout = om.Tee("/tmp/c2check.log")
    G = setup_c2()
    S, C2, use, ask, op = G["SPECS"], G["C2"], G["use"], G["ask"], G["option_probs"]
    key = lambda it: G["image_key"](it["request"]["images"][0])
    out = {}
    for b in [b for b in CHECK if G["ALIAS"].get(b, b) in S]:
        pl, ex = G["mk"](b, "plain"), G["mk"](b, "exact")
        res = {}
        for ds in ("ai2d", "pope"):
            items = sorted(G["SETS"][ds][:n_per_ds], key=key)     # same picture back to back: later requests hit the store
            P0, P1, hits = {}, {}, 0
            with use(S[pl]):
                for it in items: P0[it["id"]] = op(ask(S[pl], it), it["type"])[0]
            with use(S[ex]):
                C2["store"].clear()
                for it in items:
                    P1[it["id"]] = op(ask(S[ex], it), it["type"])[0]; hits += bool(C2["last"]["hit"])
            ref = G["ROWS"].get((G["ALIAS"].get(b, b), "dev", ds), {})
            pr = G["pred"]
            res[ds] = {"n": len(items), "hits": hits,
                       "max_dp_exact_vs_plain": max(max(abs(P0[i][k] - P1[i][k]) for k in P0[i]) for i in P0),
                       "flips_exact_vs_plain": sum(pr(P0[i]) != pr(P1[i]) for i in P0),
                       "flips_exact_vs_iter9_rows": sum(pr(P1[i]) != pr(ref[i]["p"]) for i in P1 if i in ref),
                       "flips_plain_vs_iter9_rows": sum(pr(P0[i]) != pr(ref[i]["p"]) for i in P0 if i in ref),
                       "iter9_rows_found": sum(i in ref for i in P1)}
            print(f"[CHECK] {b} {ds}: {res[ds]}", flush=True)
        out[b] = res
    snap = next(iter(C2["store"].values()))
    out["_state_mb"] = G["tensor_bytes"](snap) / 2 ** 20
    out["_gpu"] = torch.cuda.get_device_name()
    sys.stdout.flush(); _save("check", out, "/tmp/c2check.log")
    return {"log": open("/tmp/c2check.log").read(), "json": json.dumps(out, default=float)}


# ------------------------------------------------------------------------------------------------------------ timing
@APP.function(**GPU_KW, timeout=4 * 3600)
def timing(n_items: int = 40, reps: int = 2, warm: int = 3):
    import numpy as np
    import torch
    from torch.profiler import profile as tprof, ProfilerActivity
    gpu = torch.cuda.get_device_name()
    other = "T4" not in gpu
    sys.stdout = om.Tee("/tmp/c2timing.log")
    G = setup_c2(other_gpu=other)
    S, C2, use, ask = G["SPECS"], G["C2"], G["use"], G["ask"]
    bases = [b for b in BASES if G["ALIAS"].get(b, b) in S]
    N = {(b, m): G["mk"](b, m) for b in bases for m in ("plain", "exact", "own_img")}
    print(f"[TIMING] {gpu} | {G['DTYPE']} | {G['FLA']} | bases {bases}", flush=True)

    def once(n, it, clear):
        spec = S[n]
        with use(spec):
            if clear: C2["store"].clear()
            torch.cuda.synchronize(); t = time.perf_counter(); ask(spec, it); torch.cuda.synchronize()
            hit = (C2["last"] or {}).get("hit")
        return 1000 * (time.perf_counter() - t), hit

    TEST = {"ai2d": [G["ai2d_item"](i) for i in G["TEST_IDX"]["ai2d"][:n_items + warm]],
            "pope": [G["pope_item"](i) for i in G["TEST_IDX"]["pope"][:n_items + warm]]}
    T = {}
    t0 = time.time()
    for ds, items in TEST.items():
        for k, it in enumerate(items):
            order = bases[k % len(bases):] + bases[:k % len(bases)]
            for b in order:
                vals = {"plain": [], "exact|first": [], "exact|later": [], "own_img|first": [], "own_img|later": []}
                for _ in range(reps):
                    vals["plain"].append(once(N[(b, "plain")], it, False)[0])
                    for m in ("exact", "own_img"):
                        f, h1 = once(N[(b, m)], it, True); l, h2 = once(N[(b, m)], it, False)
                        assert h1 is False and h2 is True, (b, m, h1, h2)
                        vals[f"{m}|first"].append(f); vals[f"{m}|later"].append(l)
                if k >= warm:
                    for st, v in vals.items(): T.setdefault(f"{b}|{st}", {})[it["id"]] = float(np.median(v))
            if k % 10 == 9: print(f"  {ds} item {k + 1}/{len(items)} {(time.time() - t0) / 60:.0f} min", flush=True)
    MS = {j: {ds: float(np.median([v for i, v in T[j].items() if i.startswith(ds)])) for ds in TEST} for j in T}

    # questions per picture on the real benchmarks (as §C2d): share of requests whose picture is already saved
    from datasets import Image as HFImage
    a_raw = G["AI2D"].cast_column("image", HFImage(decode=False))
    a_hash = [hashlib.md5(r["bytes"]).hexdigest() for r in a_raw.select_columns(["image"])["image"]]
    H = {"ai2d": 1 - len(set(a_hash)) / len(a_hash), "pope": 1 - len(set(G["POPE_SRC"])) / len(G["POPE_SRC"])}
    ref = MS["dense|plain"]
    eff = lambda b, m, ds: ref[ds] / ((1 - H[ds]) * MS[f"{b}|{m}|first"][ds] + H[ds] * MS[f"{b}|{m}|later"][ds])
    table = {}
    for b in bases:
        table[b] = {ds: {"plain": ref[ds] / MS[f"{b}|plain"][ds],
                         "exact_first": ref[ds] / MS[f"{b}|exact|first"][ds], "exact_later": ref[ds] / MS[f"{b}|exact|later"][ds],
                         "fused_first": ref[ds] / MS[f"{b}|own_img|first"][ds], "fused_later": ref[ds] / MS[f"{b}|own_img|later"][ds],
                         "exact_eff": eff(b, "exact", ds), "fused_eff": eff(b, "own_img", ds)} for ds in TEST}

    # GPU kernel time and launches per LATER request (store filled beforehand, outside the profiler)
    dev_t = lambda e: getattr(e, "self_device_time_total", getattr(e, "self_cuda_time_total", 0))
    its = G["SETS"]["ai2d"][-10:] + G["SETS"]["pope"][-10:]
    PROF = {}
    for b in [b for b in PROFILE if b in bases]:
        for m in ("plain", "exact", "own_img"):
            n = N[(b, m)]; spec = S[n]
            with use(spec):
                C2["store"].clear()
                for it in its: ask(spec, it)          # fills the store (reuse modes) and warms up
                with tprof(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                    for it in its: ask(spec, it)
                    torch.cuda.synchronize()
            ka = prof.key_averages()
            PROF[f"{b}|{m}"] = {"gpu_ms": sum(dev_t(e) for e in ka) / 1000 / len(its),
                                "launches": sum(e.count for e in ka if e.key in ("cudaLaunchKernel", "cuLaunchKernel", "cudaLaunchKernelExC")) / len(its)}

    print(f"\n########## C2 TIMING {gpu} ({G['DTYPE']}, {G['FLA']}): speedup vs dense without reuse; "
          f"h AI2D {H['ai2d']:.2f}, POPE {H['pope']:.2f} ##########")
    print("| config | no reuse | exact: first / later / effective | fused: first / later / effective |  (AI2D ; POPE)")
    print("|---|---|---|---|")
    for b in bases:
        r = table[b]
        f = lambda ds: (f"{r[ds]['plain']:.2f}", f"{r[ds]['exact_first']:.2f} / {r[ds]['exact_later']:.2f} / **{r[ds]['exact_eff']:.2f}**",
                        f"{r[ds]['fused_first']:.2f} / {r[ds]['fused_later']:.2f} / **{r[ds]['fused_eff']:.2f}**")
        a, p = f("ai2d"), f("pope")
        print(f"| {b} | {a[0]} ; {p[0]} | {a[1]} ; {p[1]} | {a[2]} ; {p[2]} |")
    print("\n| config | mode | GPU kernel ms per later request | launches |")
    for k, v in PROF.items():
        print(f"| {k.split('|')[0]} | {k.split('|')[1]} | {v['gpu_ms']:.1f} | {v['launches']:.0f} |")
    out = {"gpu": gpu, "dtype": G["DTYPE"], "fla": G["FLA"], "h": H, "ms": MS, "table": table, "profile": PROF,
           "n_items": n_items, "reps": reps}
    tag = "".join(ch for ch in gpu.lower().replace("nvidia", "") if ch.isalnum())[:16] + "_" + os.environ.get("MODAL_TASK_ID", "x")[-6:]
    sys.stdout.flush(); _save(f"timing_{tag}", out, "/tmp/c2timing.log")
    return {"tag": tag, "log": open("/tmp/c2timing.log").read(), "json": json.dumps(out, default=float)}


# ------------------------------------------------------------------------------- held-out rows for the fused design
@APP.function(**GPU_KW, timeout=5 * 3600)
def fused_shard(base: str, mode: str = "own_img"):
    sys.stdout = om.Tee(f"/tmp/fused_{abs(hash(base)) % 10 ** 6}.log")
    G = setup_c2()
    n = G["mk"](base, mode); spec = G["SPECS"][n]; slug = G["slug"]; OUT = G["OUT"]
    key = lambda it: G["image_key"](it["request"]["images"][0])
    # gate: 40 + 40 development answers against the rows the Colab C2 run saved for this configuration (if it has them)
    gate = {}
    for ds in ("ai2d", "pope"):
        saved = f"{OUT}/c2/rows/{slug(n)}__dev_{ds}.jsonl"
        if not os.path.exists(saved):
            gate[ds] = "no saved rows"; continue
        old = {json.loads(l)["id"]: json.loads(l) for l in open(saved)}
        items = [it for it in G["SETS"][ds][:40] if it["id"] in old]
        new = G["_run"](spec, items, f"/tmp/gate_{slug(n)}_{ds}.jsonl")
        pr = G["pred"]
        gate[ds] = {"n": len(items), "flips": sum(pr(new[i]["p"]) != pr(old[i]["p"]) for i in new),
                    "max_dp": max(max(abs(new[i]["p"][k] - old[i]["p"][k]) for k in new[i]["p"]) for i in new)}
    print(f"[GATE] {n}: {gate}", flush=True)
    os.makedirs(f"{OUTV}/rows", exist_ok=True)
    TEST = {"ai2d": sorted([G["ai2d_item"](i) for i in G["TEST_IDX"]["ai2d"]], key=key),
            "pope": sorted([G["pope_item"](i) for i in G["TEST_IDX"]["pope"]], key=key)}
    t = time.time(); counts = {}
    for split, sets in (("cal", G["CALIB"]), ("test", TEST)):
        for ds, items in sets.items():
            loc = f"/tmp/{slug(n)}__{split}_{ds}.jsonl"
            vol = f"{OUTV}/rows/{slug(n)}__{split}_{ds}.jsonl"
            if os.path.exists(vol): shutil.copy(vol, loc)          # resume
            G["C2"]["store"].clear()
            rows = G["_run"](spec, items, loc)
            shutil.copy(loc, vol); om.VOL.commit(); counts[f"{split}_{ds}"] = len(rows)
            print(f"[FUSED] {n} {split} {ds}: {len(rows)} rows, {(time.time() - t) / 60:.0f} min", flush=True)
    return {"config": n, "gate": gate, "rows": counts}


# ------------------------------------------------------------------------------------------------------- entrypoint
def _write(name, txt):
    os.makedirs("modal_out/c2", exist_ok=True)
    open(f"modal_out/c2/{name}", "w", encoding="utf-8").write(txt)


@APP.local_entrypoint()
def main(step: str = "check", gpus: str = "T4"):
    gl = [g.strip() for g in gpus.split(",") if g.strip()]
    calls = {}
    if step in ("check", "all"):
        calls["check"] = check.spawn()
    if step in ("timing", "all"):
        for k, g in enumerate(gl):
            calls[f"timing_{k}_{g}"] = timing.with_options(gpu=g).spawn()
    if step in ("fused", "all"):
        for b in FUSED:
            calls[f"fused::{b}"] = fused_shard.spawn(b)
    if not calls:
        raise SystemExit("step must be check, timing, fused or all")
    print(f"started {len(calls)} GPU job(s): {list(calls)}", flush=True)
    for name, c in calls.items():
        try:
            r = c.get()
        except Exception as e:
            print(f"{name}: FAILED {e!r}", flush=True); continue
        if name == "check":
            _write("check.log", r["log"]); _write("check.json", r["json"])
            print("\n".join(l for l in r["log"].splitlines() if l.startswith("[CHECK]")), flush=True)
        elif name.startswith("timing"):
            _write(f"timing_{r['tag']}.log", r["log"]); _write(f"timing_{r['tag']}.json", r["json"])
            print("\n".join(l for l in r["log"].splitlines() if l.startswith(("|", "#####", "[TIMING]"))), flush=True)
        else:
            _write(f"{name.split('::')[1].replace(' ', '_').replace('+', 'p')}.json", json.dumps(r))
            print(f"{name}: {r}", flush=True)
    print("saved in modal_out/c2/. Fused rows are on the Volume under ese6800_omnijev/c2followup/rows/:")
    print("  modal volume get ese6800-omnijev /ese6800_omnijev/c2followup modal_out/c2/vol")
