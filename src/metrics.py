"""Metrics for binary judgments, spans and selective answering."""

import math, re, string
from collections import Counter


def retrieval(ids, refs, k=3):
    seen = set()
    hits = []
    for item in ids[:k]:
        hits.append(int(item in refs and item not in seen))
        seen.add(item)

    def gain(bits):
        return sum(x / math.log2(i + 2) for i, x in enumerate(bits))

    return dict(
        hit=int(any(hits)),
        recall=sum(hits) / max(1, len(refs)),
        precision=sum(hits) / k,
        mrr=1 / (hits.index(1) + 1) if any(hits) else 0,
        ndcg=gain(hits) / gain([1] * min(k, len(refs))) if refs else 0,
    )


def words(text, technical=False):
    if technical:
        return re.findall(r"[\w]+(?:\.\d+)*", text.lower())
    clean = text.lower().translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\b(a|an|the)\b", " ", clean).split()


def match(answer, gold, technical=False):
    a, b = words(answer, technical), words(gold, technical)
    shared = sum((Counter(a) & Counter(b)).values())
    return int(a == b), 2 * shared / (len(a) + len(b)) if a or b else 1.0


def calibrate(rows):
    # Maximise detection accuracy, breaking ties toward coverage.
    cuts = sorted({r["score"] for r in rows})
    cuts = (
        [cuts[0] - 1] + [(a + b) / 2 for a, b in zip(cuts, cuts[1:])] + [cuts[-1] + 1]
    )
    return max(
        cuts, key=lambda t: sum((r["score"] >= t) == r["answerable"] for r in rows)
    )


def risk(rows, threshold):
    answered = [r for r in rows if r["score"] >= threshold and r["answered"]]
    return len(answered) / len(rows), 1 - sum(r["em"] for r in answered) / len(
        answered
    ) if answered else None
