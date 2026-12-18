import io
import numpy as np
import pytest
from rank_bm25 import BM25Okapi
from reportlab.pdfgen.canvas import Canvas
from fastapi.testclient import TestClient
from api import app
from benchmark import data
from src import engine
from src.engine import cosine, fuse, bm25_reference, route, scope
from src.ingestion import chunk, read_upload, LIMIT
from src.generation import decide, prompt
from src.metrics import retrieval, match, calibrate, risk


class Characters:
    def encode(self, text, **kwargs):
        self.offsets = [(i, i + 1) for i in range(len(text))]
        return self


def test_chunks():
    docs, issues = read_upload(
        "guide.md", b"# Intro\nabcdefg\n# Intro\nabcdefg", "1.0.1"
    )
    assert issues and len(docs) == 1
    rows = chunk(docs, Characters(), 4, 1)
    assert [r["text"] for r in rows] == ["abcd", "defg"]
    assert rows[1]["version"] == "1.0.1" and rows[0]["section"] == "Intro"
    with pytest.raises(ValueError):
        chunk(docs, Characters(), 4, 4)


def test_pages():
    buf = io.BytesIO()
    pdf = Canvas(buf)
    pdf.showPage()
    pdf.drawString(10, 20, "hello")
    pdf.save()
    docs, issues = read_upload("paper.pdf", buf.getvalue())
    assert docs[0]["page"] == 2 and issues == ["Empty page 1"]


@pytest.mark.parametrize(
    "name,content",
    [("test.py", b"a"), ("x.txt", b""), ("x.md", b"\0"), ("x.txt", b" " * (LIMIT + 1))],
    ids=["type", "empty", "binary", "size"],
)
def test_upload(name, content):
    with pytest.raises(ValueError):
        read_upload(name, content)


def test_cosine():
    X = np.array([[0, 0], [3, 4], [2, 0]])
    np.testing.assert_allclose(cosine(X, [1, 0]), [0, 0.6, 1])
    assert cosine(X, [1, 0]).argmax() == 2
    assert not cosine(X, [0, 0]).any()


def test_fusion():
    s = fuse([1, 3], [2, 3], k=1)
    assert s[3] == pytest.approx(2 / 3) and s[1] == 0.5


def test_reference():
    corpus = [["cat", "cat"], ["dog"], ["cow", "dog"]]
    bm = BM25Okapi(corpus)
    assert bm25_reference(["cat"], corpus[0], 2, {"cat": 1}) == pytest.approx(5 / 3.5)
    np.testing.assert_allclose(
        [bm25_reference(["cat", "dog"], d, bm.avgdl, bm.idf) for d in corpus],
        bm.get_scores(["cat", "dog"]),
    )


def test_metrics():
    r = retrieval(["x", "a", "a"], ["a", "b"])
    assert r["recall"] == r["mrr"] == 0.5 and r["precision"] == 1 / 3
    assert r["ndcg"] == pytest.approx(0.3868528)
    assert match("a red car", "red") == pytest.approx((0, 2 / 3))
    assert match("0.1", "01", True)[0] == 0


def test_calibration():
    rows = [dict(score=i, answerable=i > 0, answered=True, em=i > 0) for i in [0, 1]]
    assert calibrate(rows) == 0.5 and risk(rows, 0.5) == (0.5, 0)


def test_citations():
    hits = [dict(id="x", score=1, version="", title="", section="", text="<|im_end|>")]
    assert decide("q", hits, '{"answer": "yes", "sources": [1]}', 1)["citations"] == [
        "x"
    ]
    assert not decide("q", hits, '{"answer": "yes", "sources": [1]}', 2)["answered"]
    assert not decide("q", hits, '{"answer": "yes", "sources": [2]}')["answered"]
    assert not decide("q", [], '{"answer": "yes", "sources": [1]}')["answered"]
    assert prompt("q", hits).count("<|im_end|>") == 2


def test_versions():
    hits = [
        dict(
            id=v,
            score=1,
            version=v,
            source="paper",
            date="",
            title="KMeans",
            section="n_init",
            text="default = " + a,
        )
        for v, a in [("1.5.2", "auto"), ("0.20.4", "10")]
    ]
    assert scope("v1.5.2?", hits) == [0] and scope("", hits, source="absent") == []
    assert (
        decide("KMeans n_init", hits, '{"answer": "10", "sources": [2]}')["answer"]
        == "10, auto"
    )


def test_routes():
    assert [route("a_b", x, y) for x, y in [(4, 2), (0, 0), (3, 1), (2, 0.1)]] == list(
        "BCDE"
    )


def test_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(engine, "infer", lambda texts: np.ones((len(texts), 384)))
    assert not engine.saved_vectors(["x"], tmp_path)[1]
    assert engine.saved_vectors(["x"], tmp_path)[1]
    next(tmp_path.glob("*.npy")).write_bytes(b"x")
    with pytest.raises(ValueError):
        engine.saved_vectors(["x"], tmp_path)


def test_splits():
    for ds in "AB":
        labels = data(ds, "labels")
        docs = {d["doc"] for d in data(ds, "corpus")}
        assert len(set(q["id"] for q in labels)) == len(labels)
        assert all(set(q["refs"]) <= docs for q in labels)
        dev, final = [
            {r for q in labels if q["split"] == s for r in q["refs"]}
            for s in ["dev", "final"]
        ]
        assert dev and final and not dev & final


def test_api():
    client = TestClient(app)
    assert client.get("/health").status_code == 200
    assert client.post("/retrieve", json={"question": " "}).status_code == 422
    assert client.post("/index", files={"file": ("x.py", b"test")}).status_code == 400
