"""Render publication figures from the archived experiment only."""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from analyze import final, OUT, load

NAVY = "#122d40"
TEAL = "#087d72"
BLUE = "#4766b0"
ORANGE = "#b34c29"
PALE = "#edf4f5"
path = Path("figures")
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "text.color": NAVY,
        "axes.labelcolor": NAVY,
        "xtick.color": NAVY,
        "ytick.color": NAVY,
        "pdf.fonttype": 42,
    }
)
labels = {
    "A": "Closed book",
    "B": "BM25",
    "C": "Semantic",
    "D": "Hybrid",
    "E": "Reranked",
    "F": "Abstention",
    "G": "Adaptive",
    "H": "Version-aware",
    "CR": "Dense + rank",
}


def sheet(num, title, note):
    fig = plt.figure(figsize=(11, 6.25), facecolor="white")
    fig.text(
        0.055,
        0.925,
        f"VERITYRAG     /     {num:02d}                                         LOCAL INFERENCE      +      EVIDENCE RETRIEVAL",
        color=TEAL,
        weight="bold",
        size=10,
    )
    fig.text(0.053, 0.818, title, weight="bold", size=23)
    fig.text(0.055, 0.047, note, color="#455f70", size=10)
    return fig


def axis(fig, left=0.20, width=0.74):
    ax = fig.add_axes([left, 0.205, width, 0.535])
    ax.spines[:].set_visible(False)
    ax.grid(axis="x", color="#dce6ea")
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=7)
    return ax


def export(fig, name):
    for ext in ["png", "pdf"]:
        fig.savefig(path / f"{name}.{ext}", dpi=220)
    plt.close(fig)


def bars(ax, frame):
    y = np.arange(len(frame))
    for i, key in enumerate(frame):
        ax.barh(
            y + 0.34 * (i - 0.5), frame[key], 0.32, color=[BLUE, TEAL][i], label=key
        )
    ax.set_yticks(y, [labels.get(m, m) for m in frame.index])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=2, frameon=False)


def box(f, x, y, w, h, title, body):
    f.add_artist(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.008,rounding_size=0.018",
            fc=PALE,
            ec="none",
            zorder=-1,
        )
    )
    f.text(x + 0.017, y + h - 0.065, title, size=14, weight="bold", color=TEAL)
    f.text(x + 0.017, y + 0.042, body, size=11, linespacing=1.5)


def diagrams():
    for n, title, name, items in [
        (
            1,
            "From question to verifiable answer",
            "architecture",
            [
                ("01   Input", "PDF, TXT, Markdown\nPages, sections, versions"),
                ("02   Index", "MiniLM vectors + BM25\nLocal cache and FAISS"),
                ("03   Search", "Version scope or routing\nFusion of ranked lists"),
                ("04   Selection", "Cross-encoder on eight\nKeep three passages"),
                (
                    "05   Decision",
                    "Optional logit threshold\nLocal Qwen + citation checks",
                ),
                ("06   Review", "Answer or abstention\nSources and conflicting values"),
            ],
        ),
        (
            2,
            "Building and querying the index",
            "pipeline",
            [
                ("01   Extract", "Read uploaded bytes\nLog empty pages and errors"),
                ("02   Segment", "Preserve source offsets\n32 WordPieces overlap"),
                ("03   Encode", "Masked mean pooling\n384 normalized coordinates"),
                ("04   Retrieve", "BM25 term frequencies\nCosine via inner products"),
                ("05   Combine", "Top 50 per ranking\nReciprocal rank sum, k = 60"),
                ("06   Rescore", "Joint question + passage\nRank by raw logit"),
            ],
        ),
    ]:
        f = sheet(
            n,
            title,
            "Read each row left to right. Reference answers stay in the evaluator and never enter the model prompt.",
        )
        for i, (t, b) in enumerate(items):
            box(f, 0.06 + 0.304 * (i % 3), 0.49 - 0.29 * (i // 3), 0.271, 0.218, t, b)
        export(f, name)


def plots():
    diagrams()
    s = pd.DataFrame(load(OUT / "summary.json"))
    r = final("retrieval").query("answerable == 1")
    a = final("answers")
    base = r[r["size"] == 256]
    b = s[s.dataset == "B"].set_index("method")
    for num, title, name, df, col in [
        (3, "Which methods retrieve a relevant source?", "hit", base, "hit"),
        (4, "How much reference evidence is recovered?", "recall", base, "recall"),
        (5, "How early does the first relevant source rank?", "mrr", base, "mrr"),
        (6, "Hybrid recall across chunk sizes", "chunks", r[r.method == "D"], "recall"),
        (8, "Exact match by answer strategy", "accuracy", s, "em"),
        (9, "Answers failing the support check", "unsupported", s, "unsupported"),
    ]:
        frame = df.pivot_table(
            index="size" if num == 6 else "method", columns="dataset", values=col
        )
        frame.columns = ["SQuAD sample", "Technical docs"]
        note = {
            3: "Hit@3",
            4: "Recall@3",
            5: "MRR@3",
            6: "Recall@3 by maximum WordPieces, 32 overlap. Dense input capped at 256.",
            8: "Includes correct abstentions.",
            9: "Fraction of all questions. Strict reference and literal-span proxy, not an entailment test.",
        }[num]
        f = sheet(
            num,
            title,
            note
            + (
                "   Answerable only."
                if num < 8
                else "   Version filtering tested on docs only."
            ),
        )
        bars(axis(f), frame)
        export(f, name)
    for num, title, name in [
        (7, "What does reranking cost?", "reranking"),
        (12, "Answer quality and service time", "tradeoff"),
    ]:
        f = sheet(
            num,
            title,
            "Technical final split. "
            + (
                "Answerable questions only. Times include candidate search."
                if num == 7
                else "Stage sums use original inference timings for repeated prompts."
            ),
        )
        ax = axis(f, 0.12, 0.81)
        if num == 7:
            g = (
                base[(base.dataset == "B") & base.method.isin(["C", "CR", "D", "E"])]
                .groupby("method")
                .mean(numeric_only=True)
            )
            x, y = g.retrieval_ms + g.rerank_ms, g.recall
        else:
            x, y = b.total_ms, b.em
        ax.scatter(x, y, s=95, color=TEAL)
        for m in x.index:
            ax.annotate(
                m,
                (x[m], y[m]),
                xytext=(6, 6),
                textcoords="offset points",
                weight="bold",
            )
        ax.margins(0.13, 0.18)
        ax.set_xlabel("Mean latency (ms)")
        ax.set_ylabel("Recall@3" if num == 7 else "Exact match")
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        f.text(0.12, 0.762, "    ".join(m + "  " + labels[m] for m in x.index), size=9)
        export(f, name)
    f = sheet(
        10,
        "Risk as the system answers more questions",
        "Sweep of top reranker logits on held-out data. Risk is one minus exact match among answered questions.",
    )
    ax = axis(f, 0.12, 0.81)
    for (ds, g), color in zip(
        pd.DataFrame(load(OUT / "risk.json")).groupby("dataset"), [BLUE, TEAL]
    ):
        ax.step(
            g.coverage,
            g.risk,
            color=color,
            lw=2,
            label={"A": "SQuAD", "B": "Technical docs"}[ds],
        )
        row = s[(s.method == "F") & (s.dataset == ds)].iloc[0]
        ax.scatter(row.coverage, 1 - row.conditional_em, s=100, c=color)
    ax.set(xlabel="Coverage", ylabel="Risk", xlim=(0, 1), ylim=(0, 1.05))
    ax.legend(frameon=False)
    export(f, "risk")
    v = pd.DataFrame(load(OUT / "versions.json")).set_index("method")
    f = sheet(
        11,
        "Choosing the right software release",
        "16 held-out questions on changed defaults. Retrieval checks the first passage. Answer scores require exact match.",
    )
    bars(
        axis(f),
        v[["top1", "em"]].rename(
            columns={"top1": "Correct version at rank 1", "em": "Exact match"}
        ),
    )
    export(f, "versions")
    f = sheet(
        13,
        "Where does response time go?",
        "Mean milliseconds per technical question. Includes skipped generation at zero cost. Excludes UI and cold start.",
    )
    ax = axis(f)
    b[["retrieval_ms", "rerank_ms", "generation_ms"]].rename(
        index=labels,
        columns={
            "retrieval_ms": "Search",
            "rerank_ms": "Rerank",
            "generation_ms": "Generate",
        },
    ).plot.barh(stacked=True, color=[BLUE, ORANGE, TEAL], ax=ax)
    ax.set_ylabel("")
    ax.legend(frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(0, 1))
    export(f, "latency")
    f = sheet(
        14,
        "Which questions lead to errors?",
        "Technical final split. Error includes incorrect abstention. Small categories are especially uncertain.",
    )
    errors = 1 - a[a.dataset == "B"].pivot_table(
        index="category", columns="method", values="em"
    )
    ax = axis(f)
    ax.grid(False)
    ax.imshow(errors, aspect="auto", cmap="Oranges", vmin=0, vmax=1)
    ax.set_xticks(range(8), errors.columns)
    ax.set_yticks(range(len(errors)), errors.index)
    for (i, j), value in np.ndenumerate(errors.values):
        ax.text(
            j,
            i,
            f"{value:.0%}",
            ha="center",
            va="center",
            color="white" if value > 0.55 else NAVY,
        )
    export(f, "errors")
    f = sheet(
        15,
        "Retrieval, reliability and the cost of answering",
        "Technical documentation  /  96 held-out questions  /  Recall@3 uses 72 answerable items  /  Timings are stage sums.",
    )
    for i, m in enumerate("DEF"):
        row = b.loc[m]
        x = 0.055 + i * 0.307
        box(
            f,
            x,
            0.195,
            0.275,
            0.52,
            labels[m],
            f"Coverage       {row.coverage:.1%}\nRecall@3        {row.recall:.1%}\nMean time      {row.total_ms:.0f} ms",
        )
        f.text(x + 0.016, 0.485, f"{row.em:.1%}", weight="bold", size=34)
        f.text(x + 0.018, 0.425, "Exact match", size=12)
    export(f, "summary")


if __name__ == "__main__":
    plots()
