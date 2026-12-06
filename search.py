import json
import re
import sqlite3
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MODES = {"bm25": "Keywords", "dense": "Semantic", "hybrid": "Hybrid"}
POOL_SIZE = 100
RRF_K = 60


def json_lines(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


@dataclass(frozen=True)
class Paper:
    id: str
    title: str
    abstract: str


def read_papers(data):
    return [
        Paper(item["_id"], item["title"], item["text"])
        for item in json_lines(data / "scifact" / "corpus.jsonl")
    ]


def terms(text):
    return tuple(dict.fromkeys(re.findall(r"[^\W_]+", text.casefold())))


class MiniLM:
    """Run the published MiniLM export with attention-mask mean pooling."""

    def __init__(self, path, threads=4):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(path / "model.onnx"), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.inputs = {spec.name for spec in self.session.get_inputs()}
        self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=256)
        self.tokenizer.enable_padding(pad_id=self.tokenizer.token_to_id("[PAD]"), pad_token="[PAD]")

    def encode(self, texts):
        encodings = self.tokenizer.encode_batch(texts)
        mask = np.array([item.attention_mask for item in encodings], dtype=np.int64)
        fields = {
            "input_ids": np.array([item.ids for item in encodings], dtype=np.int64),
            "attention_mask": mask,
            "token_type_ids": np.array([item.type_ids for item in encodings], dtype=np.int64),
        }
        hidden = self.session.run(["last_hidden_state"], {name: fields[name] for name in self.inputs})[0]
        pooled = (hidden * mask[:, :, None].astype(np.float32)).sum(axis=1)
        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        return pooled / np.maximum(norms, 1e-12)


def reciprocal_rank_fusion(*rankings):
    scores = defaultdict(float)
    for ranking in rankings:
        for rank, (index, _) in enumerate(ranking, start=1):
            scores[index] += 1 / (RRF_K + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


class SearchEngine:
    def __init__(self, data=DATA, threads=4):
        self.papers = read_papers(data)
        with np.load(data / "embeddings.npz", allow_pickle=False) as archive:
            ids = archive["ids"].tolist()
            self.embeddings = archive["vectors"]
        if ids != [paper.id for paper in self.papers] or self.embeddings.shape != (len(ids), 384):
            raise ValueError("The embedding index does not match the corpus. Run python prepare.py.")
        self.encoder = MiniLM(data / "model", threads)
        self.connection = sqlite3.connect(":memory:", check_same_thread=False)
        self.lock = Lock()
        with self.connection:
            self.connection.execute(
                "CREATE VIRTUAL TABLE papers USING fts5(title, abstract, tokenize='porter unicode61')"
            )
            self.connection.executemany(
                "INSERT INTO papers(rowid, title, abstract) VALUES (?, ?, ?)",
                ((index, paper.title, paper.abstract) for index, paper in enumerate(self.papers, 1)),
            )

    def lexical(self, query, limit):
        tokens = terms(query)
        if not tokens:
            return []
        match = " OR ".join(f'"{token}"' for token in tokens)
        with self.lock:
            ranked = self.connection.execute(
                """
                SELECT rowid - 1, -bm25(papers, 1.0, 1.0) AS score
                FROM papers WHERE papers MATCH ?
                ORDER BY score DESC, rowid ASC LIMIT ?
                """,
                (match, limit),
            ).fetchall()
        return ranked

    def semantic(self, query, limit):
        query_vector = self.encoder.encode([query])[0]
        scores = np.einsum("ij,j->i", self.embeddings, query_vector)
        order = np.argsort(-scores, kind="stable")[:limit]
        return [(int(index), float(scores[index])) for index in order]

    def rank(self, query, mode, limit=10):
        query = query.strip()[:500]
        if not terms(query) or limit < 1:
            return []
        if mode == "bm25":
            return self.lexical(query, limit)
        if mode == "dense":
            return self.semantic(query, limit)
        if mode == "hybrid":
            candidates = max(limit, POOL_SIZE)
            return reciprocal_rank_fusion(
                self.lexical(query, candidates), self.semantic(query, candidates)
            )[:limit]
        raise ValueError(f"Unknown search mode {mode!r}")
