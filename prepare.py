import argparse
import hashlib
import shutil
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

from search import DATA, MiniLM, read_papers


BEIR_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MODEL_BASE = f"https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/{MODEL_REVISION}"
ASSETS = (
    (BEIR_URL, "scifact.zip", "536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165"),
    (
        f"{MODEL_BASE}/tokenizer.json",
        "model/tokenizer.json",
        "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
    ),
    (
        f"{MODEL_BASE}/onnx/model.onnx",
        "model/model.onnx",
        "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452",
    ),
)
SCIFACT_FILES = ("corpus.jsonl", "queries.jsonl", "qrels/train.tsv", "qrels/test.tsv")


def has_hash(path, expected):
    if not path.is_file():
        return False
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest() == expected


def fetch(url, path, sha256):
    if has_hash(path, sha256):
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    print(f"Downloading {path.name}", flush=True)
    try:
        with urllib.request.urlopen(url, timeout=60) as response, temporary.open("wb") as file:
            shutil.copyfileobj(response, file, length=1024**2)
        if not has_hash(temporary, sha256):
            raise ValueError(f"SHA256 mismatch for {path.name}")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def prepare(data, batch_size, threads):
    for url, relative_path, sha256 in ASSETS:
        fetch(url, data / relative_path, sha256)
    with zipfile.ZipFile(data / "scifact.zip") as archive:
        for name in SCIFACT_FILES:
            archive.extract(f"scifact/{name}", data)

    papers = read_papers(data)
    encoder = MiniLM(data / "model", threads)
    vectors = []
    for start in range(0, len(papers), batch_size):
        batch = papers[start : start + batch_size]
        vectors.append(encoder.encode([f"{paper.title}. {paper.abstract}" for paper in batch]))
        if start % (batch_size * 20) == 0:
            print(f"Encoded {min(start + batch_size, len(papers)):,}/{len(papers):,} papers", flush=True)
    temporary = data / "embeddings.tmp"
    with temporary.open("wb") as file:
        np.savez(file, ids=np.asarray([paper.id for paper in papers]), vectors=np.concatenate(vectors))
    temporary.replace(data / "embeddings.npz")
    print(f"Index ready · {len(papers):,} papers", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download SciFact and build the local MiniLM index.")
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if min(args.batch_size, args.threads) < 1:
        parser.error("Batch size and CPU threads must be positive.")
    prepare(args.data, args.batch_size, args.threads)
