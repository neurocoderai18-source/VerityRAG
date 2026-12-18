"""Build disjoint question groups and separate evidence and labels."""

import ast, json, re, time
from pathlib import Path
from sources import ROOT, versions, url

# Two stable parameters, a paraphrase, and parameters with changed defaults.
topics = [
    (
        "RandomForestClassifier",
        "bootstrap",
        "criterion",
        "split quality measure",
        "max_features",
    ),
    (
        "RandomForestRegressor",
        "bootstrap",
        "min_samples_leaf",
        "minimum samples in a leaf",
        "criterion max_features",
    ),
    (
        "ExtraTreesClassifier",
        "bootstrap",
        "criterion",
        "split quality measure",
        "max_features",
    ),
    (
        "GradientBoostingClassifier",
        "learning_rate",
        "max_depth",
        "maximum depth per tree",
        "loss",
    ),
    (
        "GradientBoostingRegressor",
        "subsample",
        "learning_rate",
        "shrinkage factor",
        "loss",
    ),
    ("LogisticRegression", "penalty", "max_iter", "iteration limit", ""),
    ("KMeans", "n_clusters", "max_iter", "iteration limit", "n_init algorithm"),
    ("SVC", "kernel", "degree", "polynomial kernel degree", ""),
    ("PCA", "whiten", "svd_solver", "singular value decomposition solver", ""),
    (
        "TSNE",
        "perplexity",
        "n_components",
        "number of output dimensions",
        "learning_rate init",
    ),
    ("MLPClassifier", "activation", "solver", "weight optimizer", ""),
    ("DecisionTreeClassifier", "splitter", "criterion", "split quality measure", ""),
    ("Lasso", "alpha", "max_iter", "iteration limit", ""),
    ("Ridge", "solver", "fit_intercept", "flag for fitting an intercept", "tol"),
    ("KNeighborsClassifier", "n_neighbors", "metric", "distance metric", ""),
    ("StandardScaler", "copy", "with_mean", "centering flag", ""),
]
DEV = {0, 5, 6, 12}


def technical():
    docs = []
    values = {}
    for version in versions:
        for module in range(13):
            tree = ast.parse((ROOT / f"{version}-{module}.py").read_bytes())
            for cls in tree.body:
                if not isinstance(cls, ast.ClassDef) or cls.name not in {
                    t[0] for t in topics
                }:
                    continue
                init = next(
                    n
                    for n in cls.body
                    if isinstance(n, ast.FunctionDef) and n.name == "__init__"
                )
                args = init.args
                names = args.args[1:] + args.kwonlyargs
                defaults = args.defaults + args.kw_defaults
                assert len(names) == len(defaults)
                raw = ast.get_docstring(cls)
                for arg, node in zip(names, defaults):
                    key = arg.arg
                    match = re.search(rf"^{key}\s*:.*(?:\n(?: +.*|$))*", raw, re.M)
                    if not match:
                        continue
                    value = str(ast.literal_eval(node))
                    doc = f"{cls.name}/{version}/{key}"
                    values[doc] = value
                    docs.append(
                        dict(
                            doc=doc,
                            title=cls.name,
                            section=key,
                            version=version,
                            page=None,
                            source=url(version, module) + f"#L{node.lineno}",
                            date="",
                            text=f"scikit-learn {version} | {cls.name} | {key} default = {value}\n"
                            + match.group().strip(),
                        )
                    )
    questions = []
    old, new = versions
    for i, (name, a, b, phrase, changes) in enumerate(topics):

        def add(category, q, *pairs):
            refs = [f"{name}/{v}/{key}" for v, key in pairs]
            answers = [", ".join(values[r] for r in refs)] if refs else []
            questions.append(
                dict(
                    id=f"B{len(questions):03}",
                    question=q,
                    answers=answers,
                    refs=refs,
                    category=category,
                    split="dev" if i in DEV else "final",
                    dataset="B",
                    version=pairs[0][0] if category == "version" else "",
                    verification="AST checked" if refs else "provisional absence",
                )
            )

        for key in [a, b]:
            assert values[f"{name}/{old}/{key}"] == values[f"{name}/{new}/{key}"]
        add(
            "factual",
            f"In scikit-learn {new}, what is the default {a} of {name}?",
            (new, a),
        )
        add(
            "terminology",
            f"{name} ({old}): give the {b} constructor default.",
            (old, b),
        )
        add(
            "paraphrase", f"What is the initial {phrase} for {name} in {new}?", (new, b)
        )
        add(
            "multi",
            f"For {name} in {old}, list the defaults of {a} and {b}, in that order.",
            (old, a),
            (old, b),
        )
        add("missing", f"What is the default gpu_memory_limit of {name} in {new}?")
        add(
            "missing",
            f"What training time in seconds is guaranteed for {name} on a laptop?",
        )
        for key in changes.split():
            assert values[f"{name}/{old}/{key}"] != values[f"{name}/{new}/{key}"]
            for v in versions:
                add(
                    "version",
                    f"What is the default {key} for {name} in scikit-learn {v}?",
                    (v, key),
                )
            add(
                "conflict",
                f"What is the default {key} for {name}?",
                (old, key),
                (new, key),
            )
    assert "gpu_memory_limit" not in str(docs)
    return docs, questions


def squad():
    docs, questions = [], []
    for i, article in enumerate(
        json.loads((ROOT / "dev-v2.0.json").read_bytes())["data"][:10]
    ):
        for j, p in enumerate(article["paragraphs"][:16]):
            doc = f"squad/{i}/{j}"
            docs.append(
                dict(
                    doc=doc,
                    title=article["title"],
                    section=str(j),
                    source="SQuAD 2.0 dev",
                    text=p["context"],
                    page=None,
                    version="",
                    date="",
                )
            )
            if j >= 3:
                continue
            for impossible in [False, True]:
                item = next(
                    (q for q in p["qas"] if q["is_impossible"] == impossible), None
                )
                if not item:
                    continue
                answers = list(dict.fromkeys(a["text"] for a in item["answers"]))
                assert all(ans in p["context"] for ans in answers)
                questions.append(
                    dict(
                        id=item["id"],
                        question=item["question"],
                        answers=answers,
                        refs=[] if impossible else [doc],
                        category="impossible" if impossible else "span",
                        split="dev" if i < 3 else "final",
                        dataset="A",
                        version="",
                        verification="official",
                    )
                )
    return docs, questions


if __name__ == "__main__":
    start = time.perf_counter()
    for ds, build in zip("AB", [squad, technical]):
        docs, labels = build()
        print(ds, len(docs), len(labels))
        for key, rows in [("corpus", docs), ("labels", labels)]:
            Path(f"datasets/{ds}_{key}.json").write_text(
                json.dumps(rows, indent=2), encoding="utf8"
            )
    Path("results/preparation.json").write_text(
        json.dumps({"parse_ms": 1000 * (time.perf_counter() - start)})
    )
