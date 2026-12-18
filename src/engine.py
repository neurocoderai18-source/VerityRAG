"""Small CPU bi-encoder, cross-encoder and ranked search."""

import hashlib, re, time
from collections import Counter
from functools import lru_cache
from pathlib import Path
import numpy as np
import faiss
import onnxruntime as ort
from tokenizers import Tokenizer
from rank_bm25 import BM25Okapi
from .ingestion import chunk

CACHE = Path(".local")


def ms(start):
    return (time.perf_counter() - start) * 1000


def tokens(text):
    return re.findall(r"\w+(?:\.\d+)*", text.lower())


def normalize(x):
    lengths = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.where(lengths == 0, 1, lengths)


def cosine(matrix, query):
    return normalize(matrix) @ normalize(query)


def bm25_reference(query, document, avg_len, idf, k1=1.5, b=0.75):
    counts = Counter(document)
    penalty = k1 * (1 - b + b * len(document) / avg_len)
    return sum(
        idf.get(t, 0) * (k1 + 1) * counts[t] / (counts[t] + penalty) for t in query
    )


def fuse(*rankings, k=60):
    scores = Counter()
    for order in rankings:
        for rank, index in enumerate(order, 1):
            scores[index] += 1 / (k + rank)
    return scores


@lru_cache
def tokenizer(name="embed", limit=None):
    t = Tokenizer.from_file(str(CACHE / f"{name}.json"))
    t.no_truncation()
    t.no_padding()
    if limit:
        t.enable_truncation(limit)
        t.enable_padding()
    return t


@lru_cache
def model(name):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    return ort.InferenceSession(
        str(CACHE / f"{name}.onnx"), options, providers=["CPUExecutionProvider"]
    )


def infer(items, name="embed"):
    t = tokenizer(name, 256 if name == "embed" else 512)
    batches = []
    for i in range(0, len(items), 12):
        batch = t.encode_batch(items[i : i + 12])
        X = {
            k: np.array([getattr(row, attr) for row in batch], dtype=np.int64)
            for k, attr in zip(
                ["input_ids", "token_type_ids", "attention_mask"],
                ["ids", "type_ids", "attention_mask"],
            )
        }
        y = model(name).run(None, X)[0]
        if name == "rank":
            batches.append(y[:, 0])
        else:
            mask = X["attention_mask"][:, :, None].astype("float32")
            batches.append(normalize((y * mask).sum(1) / mask.sum(1)))
    return np.concatenate(batches)


def saved_vectors(texts, folder=CACHE):
    key = hashlib.sha256(("MiniLM1110a243-v1" + repr(texts)).encode()).hexdigest()
    file = folder / f"{key}.npy"
    check = file.with_suffix(".sha256")
    if file.exists() and check.exists():
        if hashlib.sha256(file.read_bytes()).hexdigest() != check.read_text():
            raise ValueError("Damaged embedding cache")
        data = np.load(file, allow_pickle=False)
        if data.shape != (len(texts), 384) or not np.isfinite(data).all():
            raise ValueError("Invalid embedding matrix")
        return data, True
    data = infer(texts)
    np.save(file, data)
    check.write_text(hashlib.sha256(file.read_bytes()).hexdigest())
    return data, False


def route(q, top, gap):
    if "_" in q and top > 3 and gap > 1:
        return "B"
    if top < 1:
        return "C"
    if gap < 0.5:
        return "E"
    return "D"


def scope(q, chunks, version="", source="", date=""):
    explicit = re.findall(r"(?<![\w.])v?(\d+\.\d+\.\d+)(?!\w)", q)
    if not version and len(set(explicit)) == 1:
        version = explicit[0]
    return [
        i
        for i, d in enumerate(chunks)
        if (not version or d["version"] == version)
        and (not source or d["source"] == source)
        and (not date or d["date"] == date)
    ]


class Index:
    def __init__(self, docs, size=256, overlap=32):
        start = time.perf_counter()
        self.chunks = chunk(docs, tokenizer(), size, overlap)
        texts = [c["text"] for c in self.chunks]
        self.stats = dict(chunks=len(texts), chunk_ms=ms(start))
        start = time.perf_counter()
        self.X, cached = saved_vectors(texts)
        self.stats.update(
            embedding_or_load_ms=ms(start), cached=cached, bytes=self.X.nbytes
        )
        start = time.perf_counter()
        terms = [tokens(t) for t in texts]
        if not any(terms):
            raise ValueError("Corpus has no searchable words")
        self.bm = BM25Okapi(terms)
        self.flat = faiss.IndexFlatIP(self.X.shape[1])
        self.flat.add(self.X)
        self.stats["index_ms"] = ms(start)

    def search(self, q, method="D", k=3, **filters):
        if (
            not q.strip()
            or len(q) > 800
            or method not in list("ABCDEFGH") + ["CR", "FAISS"]
            or not 1 <= k <= 10
        ):
            raise ValueError("Invalid question, strategy or k")
        start = time.perf_counter()
        rerank = 0
        pool = (
            scope(q, self.chunks, **filters)
            if method == "H" or filters
            else list(range(len(self.chunks)))
        )

        def order(scores):
            return sorted(pool, key=lambda i: -scores[i])

        if method == "A" or not pool:
            return [], dict(route=method, retrieval_ms=ms(start), rerank_ms=0)
        if method not in ("C", "CR", "FAISS"):
            bm = self.bm.get_scores(tokens(q))
            lexical = order(bm)
            if method == "G":
                top = bm[lexical[0]]
                method = route(q, top, top - bm[lexical[min(1, len(pool) - 1)]])
        if method == "B":
            ranked, scores = lexical, bm
        else:
            vector = infer([q])[0]
            if method == "FAISS":
                distances, indices = self.flat.search(vector[None, :], len(self.X))
                dense = dict(zip(indices[0], distances[0]))
            else:
                dense = self.X @ vector
            semantic = order(dense)
            if method in ("C", "CR", "FAISS"):
                ranked, scores = semantic, dense
            else:
                scores = fuse(lexical[:50], semantic[:50])
                ranked = sorted(scores, key=lambda i: -scores[i])
        if method in ("E", "F", "CR", "H"):
            t = time.perf_counter()
            ids = ranked[: max(8, k)]
            logits = infer([(q, self.chunks[i]["text"]) for i in ids], "rank")
            scores = dict(zip(ids, logits))
            ranked = sorted(ids, key=lambda i: -scores[i])
            rerank = ms(t)
        hits = [dict(self.chunks[i], score=float(scores[i])) for i in ranked[:k]]
        return hits, dict(
            route=method, retrieval_ms=ms(start) - rerank, rerank_ms=rerank
        )
