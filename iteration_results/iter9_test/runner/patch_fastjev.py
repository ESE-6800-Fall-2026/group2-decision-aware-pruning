# The two opt-in patches from §1 of iter9_framework_colab.ipynb, applied once at image build time.
# With MSO_DTYPE / MSO_FLA_OVERRIDE unset, FastJEV behaves exactly as upstream (commit 638f4eb).
import pathlib

PATCHES = (
    ("/content/FastJEV/mso/infer.py",
     'self.dtype = torch.float32 if self.dev.type == "cpu" else torch.bfloat16',
     'self.dtype = torch.float32 if self.dev.type == "cpu" else getattr(torch, os.environ.get("MSO_DTYPE", "bfloat16"))'),
    ("/content/FastJEV/fastjev/runtime.py",
     'os.environ["MSO_FLA"] = "1"',
     'os.environ["MSO_FLA"] = os.environ.get("MSO_FLA_OVERRIDE", "1")'),
)

for path, old, new in PATCHES:
    p = pathlib.Path(path)
    s = p.read_text()
    if old in s:
        p.write_text(s.replace(old, new))
        print("patched", path)
    else:
        assert new in s, f"{path} changed upstream: re-check this patch"
print("FastJEV patches OK")
