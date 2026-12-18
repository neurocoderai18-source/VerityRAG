"""Run with streamlit run app.py from the project root."""

import pandas as pd
import streamlit as st
from benchmark import data, load, OUT
from src.engine import Index
from src.ingestion import read_upload
from src.generation import ask
from src.metrics import risk

st.set_page_config(page_title="VerityRAG", layout="wide", page_icon="◈")
names = dict(
    A="No retrieval",
    B="BM25",
    C="Semantic",
    D="Hybrid",
    E="Hybrid + reranking",
    F="Calibrated abstention",
    G="Adaptive",
    H="Version-aware",
)
sections = [
    "Evaluation Dashboard",
    "Document Query Lab",
    "Retrieval Explorer",
    "Reliability Lab",
    "Performance Dashboard",
]
st.sidebar.title("◈  VerityRAG")
st.sidebar.caption("LOCAL RESEARCH WORKSPACE")
page = st.sidebar.radio("Workspace", sections, label_visibility="collapsed")
ds = st.sidebar.selectbox(
    "Evidence collection",
    ["B", "A"],
    format_func=lambda d: {
        "B": "scikit-learn · two releases",
        "A": "SQuAD 2.0 · sample",
    }[d],
)
st.sidebar.divider()
st.sidebar.caption(
    "Qwen2.5 0.5B  /  Q4_K_M\n\nMiniLM  /  ONNX Runtime\n\nTop 3 passages  /  256 WordPieces"
)
st.caption(
    "VERITYRAG   /   "
    + ("TECHNICAL DOCUMENTATION" if ds == "B" else "READING COMPREHENSION")
)
st.title(page)
cut = load(OUT / "thresholds.json")[ds]


@st.cache_resource
def built_in(d):
    return Index(data(d, "corpus"))


def card(h, cited=False):
    tag = "Cited  ·  " if cited else ""
    with st.expander(
        tag
        + h["id"]
        + (f"   ·   {h['score']:.4f}" if h["score"] is not None else " [metadata]"),
        expanded=cited,
    ):
        st.text(f"{h['title']}   {h['version']}   {h['section']}   {h['date']}")
        st.text(h["source"] + (f"   p. {h['page']}" if h["page"] else ""))
        st.text(h["text"])


def metrics(pairs):
    for col, (k, v) in zip(st.columns(len(pairs)), pairs):
        col.metric(k, v, border=True)


def live():
    with st.expander("Use your own PDF, Markdown or text files"):
        files = st.file_uploader(
            "8 MiB per file · replaces the sample",
            type=["pdf", "txt", "md"],
            accept_multiple_files=True,
        )
        docs = {}
        for i, file in enumerate(files):
            version = st.text_input("Version for " + file.name, key=f"v{i}")
            try:
                extracted, issues = read_upload(file.name, file.getvalue(), version)
                for issue in issues:
                    st.warning(issue)
                for h in extracted:
                    docs[h["doc"]] = h
            except Exception as exc:
                st.error(str(exc))
                st.stop()
    q = st.text_input(
        "Question",
        "What is the default n_init for KMeans in scikit-learn 1.5.2?"
        if ds == "B"
        else "Where is Normandy located?",
        max_chars=800,
    )
    if page == sections[1]:
        method = st.selectbox(
            "Strategy",
            list(names),
            index=7 if ds == "B" else 4,
            format_func=lambda m: f"{m} · {names[m]}",
        )
        if method == "F":
            st.caption(
                f"Threshold {cut:.3f} learned on collection {ds}. Transfer to uploads is unvalidated."
            )
    if not st.button("Run query", type="primary", disabled=not q.strip()):
        return
    with st.spinner("Searching local evidence…"):
        index = Index(list(docs.values())) if files else built_in(ds)
        if page == sections[2]:
            for col, m in zip(st.columns(2) * 2, "BCDE"):
                with col:
                    st.subheader(names[m])
                    hits, t = index.search(q, m)
                    st.caption(
                        f"{sum([t['retrieval_ms'], t['rerank_ms']]):.1f} ms · scores use method-specific scales"
                    )
                    for h in hits:
                        card(h)
            return
        result = ask(index, q, method, cut)
    if result["conflicts"]:
        st.warning("Versions disagree. Specify a release to resolve the question.")
        st.table(result["conflicts"])
    if result["answered"]:
        st.subheader("Answer")
        st.text(result["answer"])
    else:
        st.info("Abstained · " + result["reason"])
    metrics(
        [
            ("Retrieval", f"{result['retrieval_ms']:.1f} ms"),
            ("Reranking", f"{result['rerank_ms']:.1f} ms"),
            ("Generation", f"{result['generation_ms']:.1f} ms"),
        ]
    )
    for h in result["passages"]:
        card(h, h["id"] in result["citations"])


def examples(df):
    labels = {x["id"]: x for x in data(ds, "labels")}
    st.subheader("Question review")
    pick = st.selectbox(
        "Method",
        sorted(df.method.unique(), key=lambda m: (m != "F", m)),
        format_func=lambda m: f"{m} · {names[m]}",
    )
    sub = df[df.method == pick].copy()
    sub["question"] = sub.id.map(lambda i: labels[i]["question"])
    sub["reference"] = sub.id.map(
        lambda i: " / ".join(labels[i]["answers"]) or "Abstain"
    )
    st.dataframe(
        sub[
            [
                "question",
                "reference",
                "answer",
                "em",
                "reason",
                "citations",
                "conflicts",
            ]
        ],
        hide_index=True,
        width="stretch",
    )
    if len(sub):
        i = st.selectbox(
            "Inspect prediction",
            list(sub.id),
            format_func=lambda key: labels[key]["question"],
        )
        row = sub[sub.id == i].iloc[0]
        st.text(row.answer or row.reason)
        st.json(
            dict(
                citations=row.citations,
                conflicts=row.conflicts,
                reference=labels[i]["answers"],
            )
        )


def dashboard():
    if not (OUT / "answers.json").exists():
        st.info("Run main.py to generate the evaluation.")
        return
    df = pd.DataFrame(load(OUT / "answers.json"))
    df = df[(df.split == "final") & (df.dataset == ds)]
    category = st.selectbox(
        "Question category", ["All categories"] + sorted(df.category.unique())
    )
    if category != "All categories":
        df = df[df.category == category]
    grouped = df.groupby("method")
    stats = grouped[
        [
            "em",
            "f1",
            "answered",
            "unsupported",
            "retrieval_ms",
            "rerank_ms",
            "generation_ms",
            "total_ms",
        ]
    ].mean()
    stats["P95 ms"] = grouped.total_ms.quantile(0.95)
    stats = stats.rename(
        index={k: k + " · " + v for k, v in names.items()},
        columns={
            "em": "Exact match",
            "f1": "Token F1",
            "answered": "Coverage",
            "unsupported": "Unsupported proxy",
            "total_ms": "Mean ms",
        },
    )
    if page == sections[0]:
        best = " + ".join(
            m
            for m, value in grouped.em.mean().items()
            if value == stats["Exact match"].max()
        )
        metrics(
            [
                ("Questions", df.id.nunique()),
                ("Strategies", len(stats)),
                ("Best EM", f"{stats['Exact match'].max():.1%}"),
                ("Leaders", best),
            ]
        )
        st.subheader("Answer quality")
        st.caption(
            "Exact match rewards correct abstention. The unsupported proxy checks literal evidence and reference agreement."
        )
        st.dataframe(stats.iloc[:, :4].style.format("{:.1%}"), width="stretch")
        r = pd.DataFrame(load(OUT / "retrieval.json"))
        r = r[(r.id.isin(df.id)) & (r.answerable == 1) & (r["size"] == 256)]
        if len(r):
            st.subheader("Evidence retrieval")
            st.bar_chart(
                r.groupby("method")[["recall", "mrr", "ndcg"]]
                .mean()
                .rename(index={**names, "CR": "Semantic + reranking"}),
                stack=False,
            )
        examples(df)
    elif page == sections[3]:
        rows = df[df.method == "E"].to_dict("records")
        t = st.slider("Top cross-encoder logit", -15.0, 15.0, float(cut), step=0.01)
        cov, err = risk(rows, t)
        metrics(
            [
                ("Coverage", f"{cov:.1%}"),
                (
                    "Error among answered",
                    f"{err:.1%}" if err is not None else "Undefined",
                ),
            ]
        )
        curve = [risk(rows, x["score"]) for x in rows]
        st.line_chart(
            pd.DataFrame(curve, columns=["Coverage", "Risk"])
            .dropna()
            .drop_duplicates(),
            x="Coverage",
            y="Risk",
        )
        choice = st.radio(
            "Review",
            ["Unsupported proxy", "Detected conflicts", "All"],
            horizontal=True,
        )
        if choice == "Unsupported proxy":
            df = df[df.unsupported == 1]
        if choice == "Detected conflicts":
            df = df[df.conflicts.map(bool)]
        st.caption(
            "Examples use the frozen runs. Slider changes only the replay above."
        )
        if len(df):
            examples(df)
        else:
            st.info("No matching examples")
    else:
        st.caption(
            "Reconstructed service time in milliseconds. Identical prompts reuse the original inference measurement."
        )
        st.bar_chart(stats[["retrieval_ms", "rerank_ms", "generation_ms"]], stack=True)
        st.scatter_chart(
            stats.reset_index(), x="Mean ms", y="Exact match", color="method"
        )
        st.dataframe(
            stats[["Mean ms", "P95 ms", "Exact match"]].round(3), width="stretch"
        )
        st.table(pd.DataFrame(load(OUT / "build.json")).query("dataset == @ds"))


if page in sections[1:3]:
    try:
        live()
    except Exception as exc:
        st.error(
            f"Check local weights, document size and llama-server on port 8091. {exc}"
        )
else:
    dashboard()
