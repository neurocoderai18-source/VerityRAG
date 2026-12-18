"""Join frozen rankings to local generation. Labels enter scoring only."""

import sys, random
import psutil
from benchmark import OUT, data, load, save
from src.engine import Index
from src.generation import generate, decide
from src.metrics import match


def score(item, out, hits):
    refs = set(item["refs"])
    answered = out["answered"]
    by_id = {h["id"]: h for h in hits}
    cited = [by_id[i] for i in out["citations"]]
    docs = {h["doc"] for h in cited}
    common = len(refs & docs)
    v = item["version"]
    wrong = sum(h["version"] != v for h in cited) if v else 0
    scores = [match(out["answer"], a, item["dataset"] == "B") for a in item["answers"]]
    em, f1 = (
        map(max, zip(*scores))
        if scores and answered
        else (int(not refs and not answered),) * 2
    )
    # Conservative support proxy: exact match + complete references + literal spans.
    pieces = out["answer"].split(", ") if item["dataset"] == "B" else [out["answer"]]
    literal = all(
        any(p.lower() in h["text"][:1600].lower() for h in cited) for p in pieces
    )
    return dict(
        em=em,
        f1=f1,
        answerable=int(bool(refs)),
        classification=int(answered == bool(refs)),
        unsupported=int(
            answered and not (em and refs and common == len(refs) and literal)
        ),
        citation_precision=common / len(docs) if docs else None,
        citation_recall=common / len(refs) if refs else None,
        wrong_version=wrong,
        n_cited=len(cited),
    )


def run(smoke=False):
    cuts = load(OUT / "thresholds.json")
    labels = {item["id"]: item for ds in "AB" for item in data(ds, "labels")}
    chunks = {h["id"]: h for ds in "AB" for h in Index(data(ds, "corpus")).chunks}
    rankings = {
        (r["id"], r["method"]): r
        for r in load(OUT / "retrieval.json")
        if r["size"] == 256
    }
    rows = []
    tasks = [
        (i, m)
        for i, item in labels.items()
        for m in ("ABCDEFGH" if item["dataset"] == "B" else "ABCDEFG")
    ]
    random.Random(42).shuffle(tasks)
    if smoke:
        tasks = [
            (
                next(
                    i
                    for i, x in labels.items()
                    if x["dataset"] == ds and x["split"] == "dev"
                ),
                m,
            )
            for ds in "AB"
            for m in "AEH"
            if ds == "B" or m != "H"
        ]
    for n, (i, m) in enumerate(tasks):
        item = labels[i]
        q = item["question"]
        ds = item["dataset"]
        r = rankings.get((i, "E" if m == "F" else m))
        hits = (
            [dict(chunks[key], score=s) for key, s in zip(r["ids"], r["scores"])]
            if r
            else []
        )
        cut = cuts[ds] if m == "F" else None
        if cut is not None and hits[0]["score"] < cut:
            gen = dict(raw="", tokens=0, prompt_tokens=0, generation_ms=0, tps=None)
            cached = False
        else:
            gen, cached = generate(q, hits, m == "A", cache=not smoke)
        out = decide(q, hits, gen["raw"], cut, m == "A")
        timing = {k: r[k] if r else 0 for k in ("retrieval_ms", "rerank_ms", "score")}
        if n % 50 == 0 or smoke:
            print(n, i, m, gen, flush=True)
        rows.append(
            dict(
                id=i,
                dataset=ds,
                split=item["split"],
                category=item["category"],
                method=m,
                route=r["route"] if r else "A",
                cached=cached,
                **gen,
                **timing,
                **out,
                **score(item, out, hits),
                total_ms=timing["retrieval_ms"]
                + timing["rerank_ms"]
                + gen["generation_ms"],
                rss_mb=psutil.Process().memory_info().rss / 1e6,
            )
        )
    if not smoke:
        save("answers", rows)


if __name__ == "__main__":
    run("--smoke" in sys.argv)
