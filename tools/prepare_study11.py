"""校验或下载第 11 轮示范与起始权重。只使用 Python 3.12 标准库。"""
import argparse
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import shutil
import stat
import tempfile
import urllib.request
import zipfile


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = "SO101-study11-data.zip"
URL = f"https://github.com/MerelyFun/so101-grasp/releases/download/v1.3.0/{ARCHIVE}"
ARCHIVE_SHA = "7d78c9be5983458cb49fae89dbd4721acdfdfc7f274f6afd3cb92adc61ef738c"
INDEX = "outputs/study-data-11b/index.json"
INDEX_SHA = "c93cf79a01b623c6738b0917b244ca70265c472ff555cd99a90f1a4790e10ed4"
NUM_DEMOS = 110
REFERENCE = "models/study-reference-09/step-2048.safetensors"
LOCAL_REFERENCE = "models/study-dual-09/step-2048.safetensors"
FIXED = {
    INDEX: INDEX_SHA,
    "outputs/native-replay-01/index.json": "4fca781c8427a8ffb07faffa6a232896d4ea6da2bd5267d15d4fcaa87a096fc5",
    "outputs/native-bowl-03/index.json": "6c6934f4a56a2e6fab63fc3fed43210f90ac7c7faf09fa19b984d860232cb598",
    "models/study-dual-08/step-2048.safetensors": "377ee9a9b1c6768c605dcafd3a4da3240f57e64730da26744a4e3bfed8159c51",
    REFERENCE: "c3964dd6a1bb6db435c434ce63e6154c7037167a1469d086f2fa7ff3fbf2be0d",
    "outputs/study-relative-fruits-05/report.json": "9107a74831e19812a619770a810ffc8b3e0761c5c89c62c05a581e7d40c30902",
}
COUNT = len(FIXED) + NUM_DEMOS
DEMO = re.compile(r"outputs/(?:study-data-11b?|study-fruits-05|native-replay-01|native-bowl-03)/[\w-]+\.npz", re.ASCII)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def expected_files(index_bytes):
    if hashlib.sha256(index_bytes).hexdigest() != FIXED[INDEX]:
        raise ValueError(f"{INDEX} 校验失败，请使用第 11 轮原始数据。")
    result = FIXED.copy()
    for row in json.loads(index_bytes)["episodes"]:
        name = row["file"]
        if not DEMO.fullmatch(name) or name in result:
            raise ValueError(f"示范路径重复或不正确 {name}")
        result[name] = row["sha256"]
    if len(result) != COUNT:
        raise ValueError(f"第 11 轮应有 {NUM_DEMOS} 条示范。")
    return result


def target(root, name):
    # Only pinned names reach this function. Reject existing links and junctions,
    # including dangling links where Path.exists() would otherwise return False.
    path = root
    for part in Path(name).parts:
        path /= part
        if path.is_symlink() or path.is_junction():
            raise ValueError(f"无法通过链接写入或校验 {path}，请使用完整的普通目录。")
        if path != root / name and path.exists() and not path.is_dir():
            raise ValueError(f"已有文件占用目录位置 {path}。请使用新的项目目录。")
    return path


def missing_files(root, expected):
    missing = []
    for name, sha in expected.items():
        path = target(root, name)
        if not path.exists():
            missing.append(name)
        elif not path.is_file() or digest(path) != sha:
            raise ValueError(f"已有文件与第 11 轮不符，未覆盖 {name}。请在新的项目目录中准备数据。")
    return missing


def download(path):
    print(f"正在从 GitHub 下载 {ARCHIVE}，请保持联网。", flush=True)
    request = urllib.request.Request(URL, headers={"User-Agent": "so101-study11"})
    try:
        with urllib.request.urlopen(request, timeout=120) as src, path.open("xb") as dst:
            shutil.copyfileobj(src, dst)
    except (OSError, http.client.HTTPException) as exc:
        raise ValueError(f"下载失败。若 v1.3.0 尚未上线，请使用一体包，或将 {ARCHIVE} 放到项目根目录后重试。\n{URL}\n{exc}") from exc


def stage(root, archive, temp):
    # Verify every member, including those already present. No dataset directory
    # is created until the whole archive and all existing destinations pass.
    with zipfile.ZipFile(archive) as z:
        entries = z.infolist()
        names = {entry.filename for entry in entries}
        if (len(entries) != COUNT or len(names) != COUNT or INDEX not in names
                or any(e.filename != e.orig_filename or e.is_dir()
                       or stat.S_IFMT(e.external_attr >> 16) not in (0, stat.S_IFREG) for e in entries)):
            raise ValueError("数据包文件数量、类型或路径有误，请重新下载原始 ZIP。")
        expected = expected_files(z.read(INDEX))
        if names != expected.keys():
            raise ValueError("数据包的路径与第 11 轮索引不一致。")
        missing = missing_files(root, expected)
        for name, sha in expected.items():
            with z.open(name) as src:
                if name in missing:
                    path = temp / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with path.open("xb") as dst:
                        shutil.copyfileobj(src, dst)
                    actual = digest(path)
                else:
                    actual = hashlib.file_digest(src, "sha256").hexdigest()
            if actual != sha:
                raise ValueError(f"数据包内容校验失败 {name}")
    return missing


def prepare(root=ROOT, *, check=False):
    index = target(root, INDEX)
    expected = expected_files(index.read_bytes()) if index.is_file() else FIXED
    missing = missing_files(root, expected)
    if not missing:
        print(f"第 11 轮数据校验通过，{NUM_DEMOS} 条示范、3 份索引、起始权重及第 09 轮对照权重和统计齐全。")
        return
    if missing == [REFERENCE]:
        source = target(root, LOCAL_REFERENCE)
        if source.is_file() and digest(source) == FIXED[REFERENCE]:
            if check:
                print("数据校验通过。已识别同哈希的本地对照权重，训练前请执行准备命令生成独立副本。")
                return
            with tempfile.TemporaryDirectory(dir=root, prefix=".study11-data-") as directory:
                copy = Path(directory) / source.name
                shutil.copyfile(source, copy)
                if digest(copy) != FIXED[REFERENCE]:
                    raise ValueError("第 09 轮对照权重复制失败。")
                dest = target(root, REFERENCE)
                dest.parent.mkdir(parents=True, exist_ok=True)
                os.link(copy, dest)
            print("第 11 轮数据校验通过，已复用本地第 09 轮权重并生成独立副本。")
            return
    if check:
        raise ValueError(f"缺少 {missing[0]}。请运行 python3 tools/prepare_study11.py 准备数据。")
    if not re.fullmatch(r"[0-9a-f]{64}", ARCHIVE_SHA):
        raise ValueError("尚未配置第 11 轮数据包校验值，请使用已发布版本。")
    local = target(root, ARCHIVE)
    with tempfile.TemporaryDirectory(dir=root, prefix=".study11-data-") as directory:
        temp = Path(directory)
        archive = local if local.exists() else temp / ARCHIVE
        if archive != local:
            download(archive)
        if not archive.is_file() or digest(archive) != ARCHIVE_SHA:
            raise ValueError(f"{ARCHIVE} 的 SHA-256 不符，请检查下载是否完整。\n{URL}")
        missing = stage(root, archive, temp)
        # Publish complete files without overwriting anything, even on a concurrent
        # create. An interrupted install can reuse each verified file on retry.
        if archive != local:
            os.link(archive, local)
        for name in missing:
            path = target(root, name)
            path.parent.mkdir(parents=True, exist_ok=True)
            os.link(temp / name, path)
    print(f"第 11 轮数据校验通过，已补齐 {len(missing)} 个文件，保留所有原有文件。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="只检查已解压的文件，不联网、不写入。")
    args = parser.parse_args()
    try:
        prepare(check=args.check)
    except (OSError, ValueError, zipfile.BadZipFile, RuntimeError) as exc:
        parser.exit(2, f"第 11 轮数据准备失败。{exc}\n")
    except KeyboardInterrupt:
        parser.exit(130, "\n已中断。再次执行可复用校验通过的文件。\n")


if __name__ == "__main__":
    main()
