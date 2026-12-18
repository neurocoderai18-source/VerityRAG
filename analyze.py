"""Final-only summaries. No tuning in this file."""

import pandas as pd
import numpy as np
from benchmark import load, OUT, save
from src.metrics import risk


def final(name):
    return pd.DataFrame(load(OUT / f"{name}.json")).query("split == 'final'")


def summarize():
    answers = final("answers")
    rankings = final("retrieval")
    summaries, paired, curves, versions = [], [], [], []
    for (ds, m), g in answers.groupby(["dataset", "method"]):
        a = g[g.answered == 1]
        r = rankings[
            (rankings.method == ("E" if m == "F" else m))
            & (rankings.dataset == ds)
            & (rankings["size"] == 256)
            & (rankings.answerable == 1)
        ]
        s = dict(
            dataset=ds,
            method=m,
            n=len(g),
            coverage=g.answered.mean(),
            conditional_em=a.em.mean(),
            detection=1 - g[g.answerable == 0].answered.mean(),
            false_abstention=1 - g[g.answerable == 1].answered.mean(),
            validity=1 - g.invalid.sum() / g.claims.sum() if g.claims.sum() else None,
            p95_ms=g.total_ms.quantile(0.95),
            median_ms=g.total_ms.median(),
            rerank_fraction=(g.rerank_ms > 0).mean(),
        )
        s.update(
            g[
                [
                    "classification",
                    "em",
                    "f1",
                    "unsupported",
                    "citation_precision",
                    "citation_recall",
                    "total_ms",
                    "retrieval_ms",
                    "rerank_ms",
                    "generation_ms",
                    "tps",
                ]
            ]
            .mean()
            .to_dict()
        )
        s.update(r[["hit", "precision", "recall", "mrr", "ndcg"]].mean().to_dict())
        summaries.append(s)
        if m == "E":
            rows = g.to_dict("records")
            for threshold in sorted(g.score.unique()):
                coverage, error = risk(rows, threshold)
                if coverage:
                    curves.append(
                        dict(
                            dataset=ds,
                            threshold=threshold,
                            coverage=coverage,
                            risk=error,
                        )
                    )
        if ds == "B" and m in ("D", "E", "H"):
            v = g[g.category == "version"]
            versions.append(
                dict(
                    method=m,
                    n=len(v),
                    top1=r.correct_version.mean(),
                    wrong=v.wrong_version.sum(),
                    citations=v.n_cited.sum(),
                    em=v.em.mean(),
                    search_ms=(v.retrieval_ms + v.rerank_ms).mean(),
                )
            )
    rng = np.random.default_rng(17)
    for ds, g in answers.groupby("dataset"):
        table = g.pivot(index="id", columns="method", values="em")
        for first, second in ["ED", "FE", "GE", "DB"] + (["HE"] if ds == "B" else []):
            diff = (table[first] - table[second]).values
            assert not np.isnan(diff).any()
            lo, hi = np.quantile(
                rng.choice(diff, (5000, len(diff))).mean(1), [0.025, 0.975]
            )
            paired.append(
                dict(
                    dataset=ds,
                    contrast=first + "-" + second,
                    delta=diff.mean(),
                    low=lo,
                    high=hi,
                    wins=(diff > 0).sum(),
                    losses=(diff < 0).sum(),
                )
            )
    for name, rows in [
        ("summary", summaries),
        ("paired", paired),
        ("risk", curves),
        ("versions", versions),
    ]:
        save(name, load_records(rows))


def load_records(rows):
    import json

    return json.loads(pd.DataFrame(rows).to_json(orient="records", double_precision=12))


if __name__ == "__main__":
    summarize()
