"""Retrieval pass. Generate answers separately with main.py."""

import json, csv, time, sys
from pathlib import Path
import numpy as np
from src.engine import Index, infer, ms
from src.metrics import retrieval, calibrate

OUT = Path("results")


def load(path):
    return json.loads(Path(path).read_bytes())


def data(ds, part):
    return load(f"datasets/{ds}_{part}.json")


def save(name, rows):
    (OUT / f"{name}.json").write_text(json.dumps(rows, indent=1), encoding="utf8")
    with (OUT / f"{name}.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: json.dumps(v) if isinstance(v, (list, dict)) else v
                    for k, v in row.items()
                }
            )


def compare(index, q):
    v = infer([q])
    t = time.perf_counter()
    order = np.argsort(-(index.X @ v[0]), kind="stable")[:3]
    exact = ms(t)
    t = time.perf_counter()
    other = index.flat.search(v, 3)[1][0]
    return dict(
        faiss_ms=ms(t), numpy_ms=exact, agreement=len(set(order) & set(other)) / 3
    )


def run(smoke=False):
    rows, build, comparisons = [], [], []
    infer([("warm", "up")], "rank")
    for size in [256] if smoke else [256, 128, 512]:
        for ds in "AB":
            index = Index(data(ds, "corpus"), size)
            print(size, ds, index.stats, flush=True)
            build.append(dict(dataset=ds, size=size, **index.stats))
            labels = data(ds, "labels")
            for item in labels[:2] if smoke else labels:
                q = item["question"]
                common = {k: item[k] for k in ["dataset", "id", "split", "category"]}
                if size == 256:
                    comparisons.append(dict(**common, **compare(index, q)))
                for method in (
                    ["B", "C", "D", "E", "CR", "G"] + (["H"] if ds == "B" else [])
                    if size == 256
                    else ["D"]
                ):
                    hits, times = index.search(q, method)
                    keys = [h["doc"] for h in hits]
                    v = item["version"]
                    rows.append(
                        dict(
                            **common,
                            method=method,
                            size=size,
                            **times,
                            ids=[h["id"] for h in hits],
                            scores=[h["score"] for h in hits],
                            score=hits[0]["score"],
                            answerable=int(bool(item["refs"])),
                            correct_version=int(hits[0]["version"] == v) if v else None,
                            recall1=retrieval(keys, item["refs"], 1)["recall"],
                            **retrieval(keys, item["refs"]),
                        )
                    )
    if smoke:
        return
    save("build", build)
    save("search", comparisons)
    save("retrieval", rows)
    cuts = {
        ds: calibrate(
            [
                r
                for r in rows
                if r["dataset"] == ds and r["split"] == "dev" and r["method"] == "E"
            ]
        )
        for ds in "AB"
    }
    (OUT / "thresholds.json").write_text(json.dumps(cuts))
    print(cuts)


if __name__ == "__main__":
    run("--smoke" in sys.argv)
