"""Stage only the study-10 inputs. The historical 09 optimizer is never loaded."""
import argparse
import hashlib
from pathlib import Path
import shutil
import tempfile
import urllib.request
import zipfile

from prepare_models import check, install

RELEASE = "https://github.com/MerelyFun/so101-grasp/releases/download"
ZIP = Path("SO101-training.zip")
ARCHIVE_SHA = "71993c3e56cee3043e0be6b54b2af37adb0a8b34e78f037d658fd2aece58f0b7"
REFERENCE = Path("models/study-reference-09")
EXTRA = {
    1024: "237b4434573ac4a1c939d35c7d6777bb82c6342c4f2d7356a3cfa7b52b2f6750",
    2048: "c3964dd6a1bb6db435c434ce63e6154c7037167a1469d086f2fa7ff3fbf2be0d",
}


def download(target, tag, name, digest):
    def write(out):
        print("Downloading", name, flush=True)
        request = urllib.request.Request(f"{RELEASE}/{tag}/{name}", headers={"User-Agent": "so101-study10"})
        with urllib.request.urlopen(request, timeout=120) as stream:
            shutil.copyfileobj(stream, out)
    target.parent.mkdir(parents=True, exist_ok=True)
    install(target, write, digest)


def prepare():
    # The same immutable data archive was first published with v1.1.2.
    download(ZIP, "v1.1.2", ZIP.name, ARCHIVE_SHA)
    with zipfile.ZipFile(ZIP) as archive:
        members = {}
        for name in archive.namelist():
            if name.startswith("models/study-dual-09/"):
                if name.split("/")[-1] not in ("step-256.safetensors", "step-512.safetensors"):
                    continue
                target = REFERENCE / Path(name).name
            else:
                target = Path(name)
            if (target.is_absolute() or ".." in target.parts or target.parts[0] not in ("models", "outputs")
                    or target in members or target.suffix not in (".json", ".npz", ".safetensors")):
                raise ValueError(name)
            members[target] = name
        if len(members) != 56:
            raise ValueError("Unexpected archive layout")
        # Preflight the whole import before writing. Reuse identical files on a retry.
        missing = []
        for target, name in members.items():
            if target.exists():
                with archive.open(name) as stream:
                    check(target, hashlib.file_digest(stream, "sha256").hexdigest())
            else:
                missing.append(target)
        for target in missing:
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
                stage = Path(tmp) / target.name
                with archive.open(members[target]) as src, stage.open("xb") as out:
                    shutil.copyfileobj(src, out)
                stage.replace(target)
    print("Verified training archive. Imported", len(missing), "missing files.")


def reference(step):
    if step in EXTRA:
        path = REFERENCE / f"step-{step}.safetensors"
        name = f"study09-step-{step}.safetensors"
        if Path(name).is_file() and not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            install(path, lambda out: out.write(Path(name).read_bytes()), EXTRA[step])
        download(path, "v1.2.0", name, EXTRA[step])
    elif not (REFERENCE / f"step-{step}.safetensors").is_file():
        raise FileNotFoundError("Run bash tools/study10.sh prepare first")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=int, choices=(256, 512, 1024, 2048))
    args = parser.parse_args()
    if args.reference:
        reference(args.reference)
    else:
        prepare()
