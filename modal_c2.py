"""Run iter9_c2_colab.ipynb on a Modal T4.

    modal run --detach modal_c2.py            # the full run (about 2 to 2.5 hours)
    modal run modal_c2.py::smoke              # 2-minute check: GPU, imports, uploaded files

Files live on the Modal volume "ese6800", mounted where the notebook expects the Drive folder, so the notebook runs unchanged
except that its Google Drive mount line is replaced by a no-op. The notebook resumes from files already on the volume, so a
re-run after an interruption continues where it stopped.
"""
import os, time
import modal

ROOT = "/content/drive/MyDrive/ese6800_omnijev"            # the notebook's DRIVE_ROOT
vol = modal.Volume.from_name("ese6800", create_if_missing=True)
app = modal.App("ese6800-c2")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "build-essential")
    # same pins as the notebook's install cell; torchao is never installed
    .pip_install("torch==2.7.1", "torchvision==0.22.1", "triton==3.3.1", index_url="https://download.pytorch.org/whl/cu126")
    .pip_install("transformers==5.17.0", "peft==0.21.0", "accelerate==1.15.0", "safetensors==0.8.0", "fla-core==0.5.2",
                 "numpy>=2.1,<2.5", "pillow>=11", "datasets", "huggingface_hub[hf_xet]", "matplotlib", "scikit-learn",
                 "scipy", "pandas", "ipykernel", "nbclient", "nbformat")
    .env({"HF_HOME": f"{ROOT}/hf_cache", "PYTHONUNBUFFERED": "1"})
    .add_local_file(os.path.join(os.path.dirname(os.path.abspath(__file__)), "iter9_c2_colab.ipynb"), "/root/iter9_c2_colab.ipynb")
)

def _needed():
    need = [f"{ROOT}/results/iter9_t4_float16", f"{ROOT}/results/iter7_t4_float16"]
    return [p for p in need if not os.path.isdir(p)]


@app.function(image=image, gpu="T4", volumes={ROOT: vol}, timeout=1800)
def smoke():
    import subprocess, torch, importlib.util
    print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version,compute_cap", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout)
    print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.get_device_name())
    assert importlib.util.find_spec("torchao") is None, "torchao is installed"
    print("torchao absent: ok")
    miss = _needed()
    print("results on the volume:", sorted(os.listdir(f"{ROOT}/results")) if os.path.isdir(f"{ROOT}/results") else "NONE")
    print("MISSING (upload these first):" if miss else "iteration 9 and iteration 7 files: found", miss or "")


@app.function(image=image, gpu="T4", volumes={ROOT: vol}, timeout=6 * 3600)
def run():
    import nbformat
    from nbclient import NotebookClient
    miss = _needed()
    assert not miss, f"upload these Drive folders to the volume first: {miss}"
    os.makedirs("/content", exist_ok=True)
    out_dir = f"{ROOT}/c2_run"; os.makedirs(out_dir, exist_ok=True)
    nb = nbformat.read("/root/iter9_c2_colab.ipynb", as_version=4)
    patched = 0
    for c in nb.cells:
        if c.cell_type == "code" and "from google.colab import drive" in c.source:
            c.source = c.source.replace("from google.colab import drive\n", "").replace(
                'drive.mount("/content/drive")', "pass   # Modal: the volume is mounted at DRIVE_ROOT"); patched += 1
    assert patched == 1, patched
    t0 = time.time(); state = {"n": 0}

    def save():
        nbformat.write(nb, f"{out_dir}/iter9_c2_executed.ipynb"); vol.commit()

    async def on_start(cell=None, cell_index=None, **kw):
        first = (cell.source.strip().splitlines() or [""])[0][:90] if cell.cell_type == "code" else ""
        print(f"[{(time.time()-t0)/60:6.1f} min] cell {cell_index}/{len(nb.cells)-1}: {first}", flush=True)

    async def on_done(cell=None, cell_index=None, **kw):
        txt = "".join(o.get("text", "") for o in cell.get("outputs", []) if o.get("output_type") == "stream")
        for line in txt.splitlines():
            if line.startswith(("[PASS]", "[FAIL]", "[WARN]", "Best of ours", "Reuse alone", "accuracy rows")): print("   ", line[:240], flush=True)
        state["n"] += 1
        if state["n"] % 4 == 0: save()

    client = NotebookClient(nb, timeout=None, kernel_name="python3", allow_errors=False, resources={"metadata": {"path": "/content"}},
                            on_cell_start=on_start, on_cell_executed=on_done)
    try:
        client.execute()
    finally:
        save()
        print("saved:", f"{out_dir}/iter9_c2_executed.ipynb", "| c2 files:", f"{ROOT}/results/iter9_t4_float16/c2", flush=True)


@app.local_entrypoint()
def main():
    run.remote()
