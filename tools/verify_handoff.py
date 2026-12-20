"""Offline model integrity check. Does not import torch or open devices."""
from pathlib import Path
import hashlib
import json
import os

os.chdir(Path(__file__).resolve().parents[1])


def verify(path, expected):
    with Path(path).open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest()!=expected:
            raise ValueError(f"File changed: {path}")


if Path("SHA256SUMS").exists():
    for line in Path("SHA256SUMS").read_text(encoding="utf8").splitlines():
        digest, name=line.split("  ",1)
        verify(name,digest)
    print("Snapshot verified")
for filename in ("models/so101_sort/vision.pt","models/so101_sort/actions.pt",
                 "models/so101_pi05_snacks_v3/adapter.safetensors","models/so101_pi05_snacks_v3/stats.json",
                 "models/so101_pi05_snacks_v4/visual_adapter.npz"):
    if not Path(filename).is_file():
        raise FileNotFoundError(filename)
smol=Path("models/so101_smolvla")
if not (smol/"model.safetensors").is_file():
    if not (smol/"updated.bin").is_file() or not json.loads((smol/"updated.json").read_bytes()):
        raise ValueError("SmolVLA model files missing")
print("Verified SmolVLA and PI05 V4 project files")
base=Path("models/pi05_base")
files=["config.json","model.safetensors","tokenizer/tokenizer.json",
       "tokenizer/tokenizer.model","tokenizer/tokenizer_config.json"]
missing=[f for f in files if not (base/f).is_file()]
print("Optional base files missing" if missing else "Base files present",missing)
