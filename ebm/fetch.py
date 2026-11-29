"""Download the raw files of a dataset, without torch.

A cluster's login node has the internet but often cannot load torch (little
memory per user), and its compute nodes can load torch but may have no
internet. So fetching is kept apart from everything else: this module needs
only the standard library, and leaves the files where torchvision looks for
them: <root>/<folder>/raw/ for the MNIST-like sets, <root>/cifar-10-batches-py/ for
CIFAR-10 (one archive, unpacked), <root>/ModelNet10/ for the meshes of ModelNet10. Checksums are torchvision's
(ModelNet10: of the archive as downloaded on 2026-11-27); https mirrors come first,
since a cluster may block plain http. Where Python cannot download (old certificates,
a proxy it does not know), curl is tried.

Run as a script, it needs nothing but Python, not even this package, so a login node
that cannot load torch can fetch every dataset:

    python -I ebm/fetch.py --root ./data mnist fashion_mnist kmnist cifar10
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import shutil
import subprocess
import tarfile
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
NAMES = sorted(SOURCES) + sorted(ARCHIVES)


def _download(url: str) -> bytes:
    """The bytes at url: by urllib, else by curl."""
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            return response.read()
    except OSError as e:                                           # URLError is one
        if shutil.which("curl") is None:
            raise
        done = subprocess.run(["curl", "-fsSL", "--max-time", "1800", url], capture_output=True)
        if done.returncode:
            raise OSError(f"{e}; curl: {done.stderr.decode(errors='replace').strip()}") from e
        return done.stdout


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
    if archive.exists() and hashlib.md5(archive.read_bytes()).hexdigest() == md5:
        return
    errors = []
    for mirror in mirrors:
        try:
            blob = _download(mirror + name)
            if hashlib.md5(blob).hexdigest() != md5:
                raise OSError("checksum does not match")
        except OSError as e:                                      # URLError is one
            errors.append(f"{mirror}: {e}")
            continue
        part = archive.with_name(archive.name + ".part")
        part.write_bytes(blob)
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
    staging = root / f"{folder}.part"
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir()
    if archive.suffix == ".zip":                                  # checked by md5 above
        with zipfile.ZipFile(archive) as z:
            z.extractall(staging / folder, [n for n in z.namelist() if not n.startswith("__MACOSX")])
    else:
        with tarfile.open(archive) as tar:                        # no path leaves staging
            tar.extractall(staging, filter="data")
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
        fetched = fetch(name, args.root)
        folder = _where(name, args.root)[0]
        size = sum(f.stat().st_size for f in folder.rglob("*") if f.is_file() and f.suffix != ".gz") / 2 ** 20
        print(f"{name:14s} {'downloaded' if fetched else 'already there':14s} {folder}  ({size:.0f} MB)")
