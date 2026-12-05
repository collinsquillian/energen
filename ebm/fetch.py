"""Download the raw files of a dataset, without torch.

A cluster's login node has the internet but often cannot load torch (little
memory per user), and its compute nodes can load torch but may have no
internet. So fetching is kept apart from everything else: this module needs
only the standard library, and leaves the files where torchvision looks for
them: <root>/<folder>/raw/ for the MNIST-like sets, <root>/cifar-10-batches-py/ for
CIFAR-10 (one archive, unpacked), <root>/stl10_binary/ for STL-10 (its labelled images only),
<root>/ModelNet10/ for the meshes of ModelNet10. Checksums are torchvision's
(ModelNet10: of the archive as downloaded on 2026-11-27); https mirrors come first,
since a cluster may block plain http. Where Python cannot download (old certificates,
a proxy it does not know), curl is tried. A download is written to disk piece by piece:
the archive of STL-10 holds 2.6 GB, more than a login node may give one user in memory.

Run as a script, it needs nothing but Python, not even this package, so a login node
that cannot load torch can fetch every dataset:

    python -I ebm/fetch.py --root ./data mnist fashion_mnist kmnist cifar10 stl10
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import shutil
import subprocess
import tarfile
import time
import urllib.request
import zipfile
from pathlib import Path

SOURCES = {
    "mnist": ("MNIST", ["https://ossci-datasets.s3.amazonaws.com/mnist/", "http://yann.lecun.com/exdb/mnist/"], {
        "train-images-idx3-ubyte": "f68b3c2dcbeaaa9fbdd348bbdeb94873", "train-labels-idx1-ubyte": "d53e105ee54ea40749a09fcbcd1e9432",
        "t10k-images-idx3-ubyte": "9fb629c4189551a2d022fa330f9573f3", "t10k-labels-idx1-ubyte": "ec29112dd5afa0611ce80d1b7f02629c"}),
    "fashion_mnist": ("FashionMNIST", ["https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/",
                                       "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/"], {
        "train-images-idx3-ubyte": "8d4fb7e6c68d591d4c3dfef9ec88bf0d", "train-labels-idx1-ubyte": "25c81989df183df01b3e8a0aad5dffbe",
        "t10k-images-idx3-ubyte": "bef4ecab320f06d8554ea6380940ec79", "t10k-labels-idx1-ubyte": "bb300cfdad3c16e7a12a480ee83cd310"}),
    "kmnist": ("KMNIST", ["https://codh.rois.ac.jp/kmnist/dataset/kmnist/", "http://codh.rois.ac.jp/kmnist/dataset/kmnist/"], {
        "train-images-idx3-ubyte": "bdb82020997e1d708af4cf47b453dcf7", "train-labels-idx1-ubyte": "e144d726b3acfaa3e44228e80efcd344",
        "t10k-images-idx3-ubyte": "5c965bf0a639b31b8f53240b1b52f4d7", "t10k-labels-idx1-ubyte": "7320c461ea6c1c855c0b718fb2a4b134"}),
}
# one archive holding every file: (folder it unpacks to, mirrors, archive, its md5, files inside)
ARCHIVES = {
    "cifar10": ("cifar-10-batches-py", ["https://www.cs.toronto.edu/~kriz/"], "cifar-10-python.tar.gz",
                "c58f30108f718f92721af3b95e74349a",
                ["data_batch_1", "data_batch_2", "data_batch_3", "data_batch_4", "data_batch_5", "test_batch",
                 "batches.meta"]),
}
# ModelNet10 (family rot3d): 4,899 meshes of ten classes. It unpacks to ModelNet10/ModelNet10/<class>/{train,test}/*.off;
# ebm/rot3d/prep.py turns the meshes into clouds of surface points.
ARCHIVES["modelnet10"] = ("ModelNet10", ["https://3dvision.princeton.edu/projects/2014/3DShapeNets/",
                                         "http://3dvision.princeton.edu/projects/2014/3DShapeNets/"], "ModelNet10.zip",
                          "18f4c73879802c35aa6178f8e773a99e", ["ModelNet10/chair/train/chair_0001.off", "ModelNet10/toilet/test/toilet_0444.off"])
# STL-10: photos of ten classes at 96 x 96, 500 labelled training and 800 test images a class. The archive also
# holds 100,000 images without labels (2.6 GB unpacked), which nothing here reads: they are not unpacked.
ARCHIVES["stl10"] = ("stl10_binary", ["https://ai.stanford.edu/~acoates/stl10/", "http://ai.stanford.edu/~acoates/stl10/"],
                     "stl10_binary.tar.gz", "91f7769df0f17e558f3565bffb0c7dfb",
                     ["train_X.bin", "train_y.bin", "test_X.bin", "test_y.bin"])
LEFT_PACKED = {"stl10": ("unlabeled_X.bin",)}                     # members of an archive that stay in it
NAMES = sorted(SOURCES) + sorted(ARCHIVES)


def _download(url: str, to: Path) -> None:
    """The file at url, written to `to` piece by piece: by urllib, else by curl."""
    print(f"  downloading {url} -> {to}", flush=True)
    try:
        with urllib.request.urlopen(url, timeout=60) as response, open(to, "wb") as out:
            total = int(response.headers.get("Content-Length") or 0)
            done, t0 = 0, time.monotonic()
            last = t0
            while True:
                chunk = response.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
                done += len(chunk)
                now = time.monotonic()
                if now - last >= 2.0:
                    rate = (done / 2 ** 20) / max(now - t0, 1e-6)
                    if total:
                        print(f"    {done / 2 ** 20:.1f} / {total / 2 ** 20:.1f} MB ({100 * done / total:.0f}%, {rate:.1f} MB/s)", flush=True)
                    else:
                        print(f"    {done / 2 ** 20:.1f} MB ({rate:.1f} MB/s)", flush=True)
                    last = now
            elapsed = max(time.monotonic() - t0, 1e-6)
            print(f"    downloaded {done / 2 ** 20:.1f} MB in {elapsed:.1f}s ({(done / 2 ** 20) / elapsed:.1f} MB/s)", flush=True)
    except OSError as e:                                           # URLError is one
        if shutil.which("curl") is None:
            raise
        print(f"  urllib failed ({e}); trying curl...", flush=True)
        done_proc = subprocess.run(["curl", "-fL", "--progress-bar", "--max-time", "3600", "-o", str(to), url])
        if done_proc.returncode:
            raise OSError(f"{e}; curl exited with code {done_proc.returncode}") from e


def _md5(path: Path) -> str:
    """The checksum of a file, read piece by piece."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        for piece in iter(lambda: f.read(1 << 20), b""):
            h.update(piece)
    return h.hexdigest()


def _where(name: str, root: str | Path) -> tuple[Path, list[str]]:
    if name in ARCHIVES:
        folder, _, _, _, files = ARCHIVES[name]
        return Path(root) / folder, files
    folder, _, files = SOURCES[name]
    return Path(root) / folder / "raw", list(files)


def present(name: str, root: str | Path) -> bool:
    folder, files = _where(name, root)
    return all((folder / f).exists() for f in files)


def _get(mirrors: list[str], name: str, md5: str, archive: Path) -> None:
    """archive, from the first mirror whose copy has the checksum; written whole or not at all."""
    if archive.exists():
        print(f"  checking checksum of existing {archive}...", flush=True)
        if _md5(archive) == md5:
            print(f"  checksum ok: {archive}", flush=True)
            return
        print(f"  checksum mismatch on {archive}; re-downloading", flush=True)
    errors, part = [], archive.with_name(archive.name + ".part")
    for mirror in mirrors:
        try:
            _download(mirror + name, part)
            print(f"  verifying checksum of {part}...", flush=True)
            if _md5(part) != md5:
                raise OSError("checksum does not match")
        except OSError as e:                                      # URLError is one
            print(f"  mirror failed ({mirror}): {e}", flush=True)
            errors.append(f"{mirror}: {e}")
            part.unlink(missing_ok=True)
            continue
        part.replace(archive)
        return
    raise RuntimeError(f"could not download {name}:\n" + "\n".join(errors))


def _fetch_archive(name: str, root: str | Path) -> bool:
    folder, mirrors, archive_name, md5, files = ARCHIVES[name]
    if present(name, root):
        return False
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    archive = root / archive_name
    _get(mirrors, archive_name, md5, archive)
    print(f"  unpacking {archive} -> {root / folder}...", flush=True)
    staging = root / f"{folder}.part"
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir()
    if archive.suffix == ".zip":                                  # checked by md5 above
        with zipfile.ZipFile(archive) as z:
            z.extractall(staging / folder, [n for n in z.namelist() if not n.startswith("__MACOSX")])
    else:
        with tarfile.open(archive) as tar:                        # no path leaves staging
            skip = LEFT_PACKED.get(name, ())
            tar.extractall(staging, [m for m in tar if not m.name.endswith(skip)] if skip else None, filter="data")
    shutil.rmtree(root / folder, ignore_errors=True)
    (staging / folder).replace(root / folder)
    shutil.rmtree(staging, ignore_errors=True)
    return True


def fetch(name: str, root: str | Path) -> bool:
    """Make sure the raw files of `name` are under root; True if anything was downloaded.

    Each archive is checked against its checksum, and files appear under their
    final names only when whole, so an interrupted download leaves nothing
    that looks finished.
    """
    if name in ARCHIVES:
        return _fetch_archive(name, root)
    if name not in SOURCES:
        raise ValueError(f"dataset must be one of {NAMES}, got {name!r}")
    folder, mirrors, files = SOURCES[name]
    raw = Path(root) / folder / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    fetched = False
    for file, md5 in files.items():
        if (raw / file).exists():
            continue
        archive = raw / f"{file}.gz"
        _get(mirrors, archive.name, md5, archive)
        part = raw / f"{file}.part"
        with gzip.open(archive, "rb") as src, open(part, "wb") as dst:
            shutil.copyfileobj(src, dst)
        part.replace(raw / file)
        fetched = True
    return fetched


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="download datasets with the standard library only")
    p.add_argument("--root", default="./data")
    p.add_argument("names", nargs="+", choices=NAMES)
    args = p.parse_args()
    for name in args.names:
        print(f"checking {name}...", flush=True)
        fetched = fetch(name, args.root)
        folder = _where(name, args.root)[0]
        size = sum(f.stat().st_size for f in folder.rglob("*") if f.is_file() and f.suffix != ".gz") / 2 ** 20
        print(f"{name:14s} {'downloaded' if fetched else 'already there':14s} {folder}  ({size:.0f} MB)", flush=True)
