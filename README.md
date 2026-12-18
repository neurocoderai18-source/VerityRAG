# VerityRAG

**When should a local language model answer a question about a document?** VerityRAG retrieves passages, checks the requested software release and can abstain when the evidence scores poorly. Its evaluation separates finding the right passage from using it correctly.

[Technical report](docs/report.pdf) · [Markdown](docs/report.md) · [Measurements](results/summary.csv) · [Dataset and licences](datasets/README.md) · [CPU tests](.github/workflows/tests.yml)

![Technical benchmark summary](figures/summary.png)

## Findings from a single laptop run

- On 96 held-out technical questions, a development-selected threshold raised exact match from **56.25% to 64.58%** after reranking. Coverage fell from 84.38% to 65.63%. Correct abstentions count toward exact match.
- On 16 changed-default questions, filtering by software release reduced wrong-version citations from **3/22 to 0/19** and raised exact match from 7/16 to 10/16.
- On a 42-question SQuAD sample, reranking improved hybrid MRR@3 from 0.833 to 0.952 on answerable items, yet exact match across all items fell from 33.33% to 28.57%.
- BM25 beat plain hybrid on technical exact match. The adaptive router reranked fewer queries but had higher mean technical latency than always reranking. On these small collections FAISS and NumPy returned identical top-three sets.

## Controlled comparison

Technical final split. Recall uses the 72 answerable questions. Time is the sum of separately measured search, reranking and generation stages. Repeated prompts reuse the original inference time. The unsupported proxy requires an exact answer, all reference sources and literal answer components. It is a strict diagnostic with no human entailment judgment.

| Method | Recall@3 | EM | Coverage | Unsupported proxy | Mean ms | P95 ms |
|---|---:|---:|---:|---:|---:|---:|
| A · Closed book | — | 0.0% | 94.8% | 94.8% | 228 | 316 |
| B · BM25 | 79.2% | 46.9% | 95.8% | 61.5% | 195 | 240 |
| C · Semantic | 52.8% | 33.3% | 92.7% | 72.9% | 188 | 246 |
| D · Hybrid | 76.4% | 43.8% | 88.5% | 58.3% | 155 | 243 |
| E · Hybrid + reranker | 88.9% | 56.2% | 84.4% | 41.7% | 276 | 384 |
| F · E + abstention | 88.9% | 64.6% | 65.6% | 26.0% | 223 | 361 |
| G · Adaptive | 86.8% | 54.2% | 84.4% | 46.9% | 281 | 396 |
| H · E + version filter | 92.4% | 64.6% | 83.3% | 36.5% | 295 | 386 |

The paired E minus D difference is +12.5 percentage points with an exploratory question-bootstrap 95% interval of +4.2 to +20.8. Repeated question templates limit independence. [Paired differences](results/paired.csv) · [Versions](results/versions.csv) · [Raw predictions](results/answers.json) · [Retrieval](results/retrieval.csv) · [Figures](figures)

## How it works

![Architecture](figures/architecture.png)

1. Read PDF pages or UTF-8 text and Markdown. Preserve source, heading, version and page. Split using WordPiece offsets, with 32 tokens of overlap by default.
2. Cache normalized 384-dimensional MiniLM embeddings. Cosine equals the dot product divided by both norms. A zero embedding contributes zero. Compare NumPy multiplication to FAISS exact inner product.
3. BM25 rewards rare matching terms with diminishing returns and length normalization. Hybrid sums 1/(60 + rank) across the first 50 results of each list.
4. Optionally rerank eight candidates with a cross-encoder. Route using identifiers, BM25 strength and score gap, or constrain by release. A development-selected logit threshold can skip generation.
5. Pass three evidence records to local Qwen with constrained JSON. Validate citation membership. Show both values for detected parameter conflicts. Interactive H also checks exact field metadata beyond the ranked list. This extra check was added after evaluation and is excluded from the table.

The contribution is a reproducible comparison of these choices with traceable failures. See [mathematics, prior work and references](docs/report.md) and the [code](src).

## Run locally

Tested on Windows x64 with Python 3.12.10, Ryzen 7 7435HS, AVX2 and a 6 GiB RTX 4050 Laptop GPU. Run from the repository root. No cloud key is needed.

~~~powershell
git clone https://github.com/neurocoderai18-source/VerityRAG.git
cd VerityRAG
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r windows-lock.txt
python -m pytest -q
python -m streamlit run app.py --server.port 8517
~~~

Use requirements.txt for compatible ranges on other environments. The evaluation, reliability and performance views read committed results offline. Open http://127.0.0.1:8517 locally. For live queries, open another activated PowerShell in this directory and run the following.

~~~powershell
python fetch.py
python runtime.py
.\server.ps1
~~~

Wait for the server to load on port 8091. For CPU fallback use `python runtime.py --cpu` and `.\server.ps1 -Cpu`. Runtime installation targets Windows x64. Elsewhere supply a compatible llama.cpp server with the same flags. CPU-only generation was not timed. Revisions in [fetch.py](fetch.py) select Apache-2.0 all-MiniLM-L6-v2, ms-marco-MiniLM-L6-v2 and Qwen2.5-0.5B-Instruct GGUF Q4_K_M. Weight downloads total about 538 MB. [Hardware and model record](results/environment.json)

Try **What is the default n_init for KMeans in scikit-learn 1.5.2?** Then remove the release to compare versions. Inspect each cited parameter. A correct value can appear beside an irrelevant citation.

| Evaluation | Local query |
|---|---|
| ![Evaluation dashboard](docs/evaluation.jpg) | ![Source review](docs/query.jpg) |

## Reproduce

Use a clean clone to preserve the archived run. Activate the environment and keep the model server running. Preparation is optional when using the checked-in datasets. Run the smoke checks first. The retrieval smoke test fills the vector cache, so subsequent build rows can report load time. For a cold build use a clean vector cache.

~~~powershell
python sources.py
python prepare.py
python benchmark.py --smoke
python benchmark.py
python main.py --smoke
python main.py
python analyze.py
python visualize.py
python -m pytest -q
~~~

The run writes JSON and CSV records into results. Rebuild offline summaries and plots with the last two analysis scripts. `python report.py` typesets the archived narrative. Update prose and hardware metadata before using it for a different run. Development and final rows share an index but have disjoint article or estimator groups. F reuses E rankings. CR means semantic reranking without generation. Deterministic settings do not guarantee bitwise identity across backends.

## Local API and limits

Run `python -m uvicorn api:app --host 127.0.0.1 --port 8000` and open http://127.0.0.1:8000/docs. GET /health and /results report status and saved predictions. POST /index accepts a file upload and replaces the process-local index. POST /retrieve and /answer accept JSON such as `{"question":"What is the default n_init for KMeans?","method":"H"}`. Optional version, source and date filters match metadata exactly. Supply a threshold for F. The dashboard imports the same engine directly.

Keep the services on loopback. There is no user authentication. Files are limited to 8 MiB and PDFs to 200 pages. Scans require external OCR. Use trusted local files. Prompt content is untrusted, the model has no tools and uploads are never published by the app. Cached vectors and inference artifacts stay under .local. Stop servers with Ctrl+C when finished.

## Interpretation and attribution

SQuAD 2.0 is adapted under CC BY-SA 4.0. The technical collection uses BSD-licensed scikit-learn releases. See [notices and sampling](datasets/README.md). Labels are separate from model inputs. Technical references share extraction logic with the corpus. Missing-evidence labels are provisional. The model struggles with two-field answers and exact formatting. Results apply to these samples and this hardware.

OpenAI Codex assisted substantially with design, implementation, AI-generated question templates, execution, analysis, documentation and visuals. This is an exploratory portfolio project. No independent human verification of generated labels, peer review or personal mastery is claimed.
