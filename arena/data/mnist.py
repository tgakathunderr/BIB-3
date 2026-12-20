"""MNIST (LeCun et al. 1998), read with numpy alone.

The four files are fetched once into ``arena/data/mnist/`` and checked against the
MD5 sums torchvision publishes, so every run reads the same bytes. Nothing here
needs torch or torchvision.
"""
from __future__ import annotations

import gzip
import hashlib
import urllib.request
from functools import lru_cache
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

FOLDER = Path(__file__).resolve().parent / "mnist"
MIRROR = "https://ossci-datasets.s3.amazonaws.com/mnist/"
FILES: Dict[str, str] = {  # file -> MD5, as published by torchvision
    "train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
    "train-labels-idx1-ubyte.gz": "d53e105ee54ea40749a09fcbcd1e9432",
    "t10k-images-idx3-ubyte.gz": "9fb629c4189551a2d022fa330f9573f3",
    "t10k-labels-idx1-ubyte.gz": "ec29112dd5afa0611ce80d1b7f02629c",
}
SPLITS = {"train": ("train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz"),
          "test": ("t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz")}
PIXELS = 28 * 28


class ChecksumError(RuntimeError):
    """A file's bytes are not the published MNIST bytes."""


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def checked(name: str, folder: Path = FOLDER) -> Path:
    """The path of one MNIST file, after making sure it is the published file."""
    if name not in FILES:
        raise KeyError(f"not an MNIST file: {name!r}")
    path = folder / name
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(MIRROR + name, path)
    found = md5(path)
    if found != FILES[name]:
        raise ChecksumError(f"{path} has MD5 {found}, expected {FILES[name]}")
    return path


def _idx(path: Path, magic: int, header: int) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        raw = f.read()
    if int.from_bytes(raw[:4], "big") != magic:
        raise ValueError(f"{path} is not an idx file of the expected kind")
    return np.frombuffer(raw, dtype=np.uint8, offset=header)


@lru_cache(maxsize=2)
def load(split: str, folder: Path = FOLDER) -> Tuple[np.ndarray, np.ndarray]:
    """(images, labels) for ``split`` ("train" or "test"). Images are float32 in [0, 1],
    one flat row of 784 pixels each; labels are int64 digits."""
    if split not in SPLITS:
        raise ValueError(f"split must be 'train' or 'test', got {split!r}")
    images_file, labels_file = SPLITS[split]
    images = _idx(checked(images_file, folder), 2051, 16).reshape(-1, PIXELS)
    labels = _idx(checked(labels_file, folder), 2049, 8)
    if len(images) != len(labels):
        raise ValueError("MNIST images and labels disagree in number")
    images = (images.astype(np.float32) / 255.0)
    images.setflags(write=False)
    labels = labels.astype(np.int64)
    labels.setflags(write=False)
    return images, labels
