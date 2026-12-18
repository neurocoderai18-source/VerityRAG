# VerityRAG

## Evidence-grounded generation on a laptop

### Abstract

Can a small language model answer technical questions more reliably if it retrieves better evidence and declines weak requests? This local experiment compares eight strategies using a quantized Qwen model. It covers 138 held-out questions across two collections. On 96 technical items, reranking raised exact match from 43.75% to 56.25%. A development-selected threshold reached 64.58% while returning answers on 65.63% of questions. Version filtering tied that score with wider coverage. On the SQuAD sample, reranking improved evidence retrieval yet reduced exact match. A good ranking alone did not guarantee a correct answer.

![Technical results](../figures/summary.png)

### Introduction and research questions

A default value can be correct in one manual and wrong in another. A citation can point to a real passage and still miss the requested parameter. This study asks whether hybrid retrieval, reranking and selective answering alleviate those failures. It also asks which configurations fit a latency budget. The analysis compares measured means against illustrative budgets after the run. It does not train a latency optimizer.

Independent technical project with extensive AI assistance in implementation, question design, analysis and writing. No peer review, independent human label validation or claim of algorithmic novelty.

## Architecture and prior work

### Design

![Architecture](../figures/architecture.png)

The application extracts text with pypdf or UTF-8 decoding. It reports unreadable and blank pages, tracks duplicates, respects page and heading boundaries and retains document metadata. Overlapping chunks keep source offsets in WordPieces. The two evaluation adapters supply paragraph and parameter records directly, so the benchmark does not measure PDF extraction accuracy.

### Related work

Lewis et al. [1] connect retrieval and generation. This implementation passes evidence in a prompt with fixed weights. Sentence-BERT [2] motivates independent encodings that can be cached. Robertson and Zaragoza [3] explain probabilistic keyword retrieval. Cormack et al. [4] combine rankings without requiring comparable raw scores. Nogueira and Cho [5] motivate joint question-passage scoring. SQuAD 2.0 [6] provides adversarial no-answer examples. Selective classification [7] motivates plotting risk against coverage.

### Safety and boundaries

Passages and questions are treated as data. The prompt escapes chat control prefixes and tells the model to ignore embedded commands. The decoder has no execution tools. Source numbers are checked against the retrieved list before display. Prompt injection can still affect text. The loopback services are single-user prototypes, unsuitable for untrusted networks or hostile PDF workloads.

## Data and experimental controls

### A   Reading comprehension adapted to retrieval

The first ten SQuAD 2.0 development articles contribute sixteen paragraphs each. From the first three paragraphs per article, take the first answerable and first impossible item. Accepted spans were checked against the original text. Articles one to three supply 18 development questions. Seven others supply 42 final questions, evenly divided by answerability. Relevance means the original supporting paragraph. Impossible items have no positive references. Other paragraphs could contain answers, a limitation of adapting this protocol. This is a convenience sample of development data, separate from the hidden official test.

### B   Versioned technical evidence

The two tagged scikit-learn releases 0.20.4 and 1.5.2 yield 443 parameter records for sixteen estimators. A generated header states the literal constructor default, followed by the parameter documentation. Python AST parsing reads the default without importing the downloaded source. Each record links to the tagged source line. Questions ask about literal defaults. Sentinel parameters may differ from runtime behavior.

Four estimators supply 33 development questions. The other twelve supply 96 final questions, including 24 missing, 16 version-specific changes, eight ambiguous cases and twelve each of factual, terminology, paraphrase and two-field queries. Missing cases ask about an absent GPU parameter or guaranteed training time. These labels are provisional. The other 97 technical questions use checked literals, with no independent human validation. Repeated templates and shared extraction code can inflate scores. No sampled questions were excluded.

### Frozen comparison

The main run uses up to 256 WordPieces with 32 overlap and three retrieved chunks. Hybrid-only sensitivity repeats at 128 and 512. Development examples informed the JSON format. The top-logit cut maximizes development answerability accuracy over adjacent midpoints and extreme choices, preferring the smaller cut on ties. Cuts were fixed at 2.7126 for A and 4.1366 for B before final generation. Final retrieval summaries were visible during development smoke checks. This was an exploratory evaluation without blinding or preregistration.

Labels stay outside the generator. A seeded shuffle interleaves method-question pairs. The 1,452 records include 454 cache hits and 50 threshold skips. Equal prompts reuse the same original timing and output. No model fine-tuning or paid service was used.

## Mathematics and scoring

### Retrievers

For vectors x and q, cosine is x dot q divided by the product of their Euclidean lengths. A zero vector stays zero. Mean pooling masks padding, then each row is normalized once. Matrix-vector multiplication and FAISS IndexFlatIP both compute exact normalized inner products.

For each query term, BM25 adds IDF times f(k1 + 1) / [f + k1(1 - b + bL/avgL)]. Here f counts occurrences, L is passage length, k1 = 1.5 and b = 0.75. IDF is log[(N - df + 0.5)/(df + 0.5)] for N chunks and df containing the term. rank-bm25 replaces negative IDFs with 0.25 times the original mean IDF. The manual reference uses that adjusted dictionary. A toy corpus tests numerical equality.

RRF adds 1/(60 + rank) per list containing a candidate, using one-based ranks and up to fifty candidates per list. Reranking scores the top eight jointly with the question. The router first computes BM25. An underscore, top score above three and gap above one select BM25. A top below one selects dense search. Otherwise gaps below 0.5 trigger reranking, and larger gaps use hybrid. These are heuristic signals. No score is interpreted as a probability.

### Metrics

A repeated source counts once. Hit@3 asks whether any reference appears. Recall divides distinct hits by reference count and precision divides by three. MRR averages reciprocal first-hit rank with zero on misses. NDCG divides the sum of binary gains discounted by log2(rank + 1) by its ideal value. Retrieval means exclude questions without positive references. Source credit can overestimate support when only a fragment was retrieved.

Exact match (EM) uses normalized tokens and the best reference. English normalization removes ASCII punctuation and articles. Technical normalization retains identifier underscores and decimal sequences. Token F1 is twice the multiset overlap divided by total tokens. Correct refusal earns one on missing questions. Coverage counts returned answers over all questions. Risk is one minus EM on returned answers. Detection measures refusal on missing cases. False abstention measures refusal on answerable cases.

Citation validity checks nonzero source numbers. Citation precision compares distinct cited sources to references when citations exist. Recall uses all answerable items. The unsupported proxy counts answers lacking exact agreement, complete reference coverage or literal answer components in cited text, divided by all questions. It penalizes paraphrases and closed-book answers. It cannot establish entailment or a hallucination rate.

## Retrieval results

![Recall comparison](../figures/recall.png)

### What improved

On 72 answerable technical questions, BM25 achieved 79.2% recall and 0.715 MRR. Dense search scored 52.8% and 0.456. Hybrid scored 76.4% and 0.611. Dense reranking reached 76.4% and 0.812. Hybrid reranking reached 88.9% and 0.882, adding 116.7 ms on average. Version filtering before reranking reached 92.4% and 0.896. The gain from lexical matching is consistent with repeated exact parameter names.

On 21 answerable SQuAD items, dense recall was 95.2% versus 90.5% for BM25 and hybrid. Reranking lifted hybrid MRR from 0.833 to 0.952 at 155.6 ms additional mean cost. The first relevant paragraph became easier to find even though answer EM fell by two questions across the full final split.

### Sensitivity and index agreement

At 128, 256 and 512 WordPieces, hybrid Recall@3 was 85.4%, 76.4% and 76.4% for technical documentation and 85.7%, 90.5% and 90.5% for SQuAD. The encoder truncates to 256 including special tokens. Longer windows therefore test asymmetric visibility. The main 256 setting was retained throughout.

Across 138 final queries, FAISS and NumPy had 100% top-three set overlap. Search alone averaged 0.080 and 0.092 ms respectively. Query encoding was excluded. These tiny exact indexes and single measurements cannot establish a scaling advantage.

## Reliability and error analysis

![Risk versus coverage](../figures/risk.png)

### Paired effects

On technical documentation, reranking won 16 and lost four questions relative to hybrid. The EM difference was +12.5 percentage points with an exploratory 95% paired bootstrap interval of +4.2 to +20.8. Adding abstention won twelve and lost four, or +8.3 points with interval +1.0 to +16.7. The procedure resamples question differences 5,000 times with seed 17. Templates within estimators are correlated, so question-level intervals can be too narrow.

The gate detected 24 of 24 missing technical items, up from twelve. Incorrect abstention rose from 4.2% to 12.5%. Answered-only EM grew from 51.9% to 60.3%. The support proxy fell from 41.7% to 26.0%. All claimed nonzero citation indices were valid, yet citation precision for the gated system was only 72.2%. Its citation recall was 67.4%.

On SQuAD, EM was 33.3% for hybrid, 28.6% with reranking and 42.9% with the gate. The gate detected only six of 21 impossible cases. Adversarial negatives posed a harder test than absent parameter templates.

### Concrete failures

The gated system missed every two-field technical exact match. For B081 it included the field names with the correct values. B069 returned only the degree. Strict scoring conflates formatting and information loss. Paraphrase EM fell from 83.3% to 50.0% with the gate. The same cutoff that rejected missing requests also suppressed useful evidence.

## Versions and latency budgets

![Quality and timing](../figures/tradeoff.png)

### Version constraints

On sixteen explicitly changed defaults, hybrid put the right release first eight times. Reranking and filtered reranking each did so sixteen times. Yet ordinary reranking cited the wrong version three times in 22 citations. An exact release constraint reduced this to zero of 19 and improved EM from 7/16 to 10/16. Mean search including reranking changed from 134.4 to 126.7 ms. Candidate composition and runtime noise prevent isolating filter overhead.

When two retrieved headers for the named class and parameter disagree, a deterministic rule presents both values in release order. Six of eight ambiguous H cases were resolved. B017 and B047 lacked both matches. After evaluation, the interactive H path added a metadata lookup for explicit class and field names when no release is specified. The frozen scores exclude this enhancement. General prose contradictions remain unsolved.

### Adaptive routing

On technical questions G used BM25 five times, hybrid 27 times and reranked hybrid 64 times. Mean reranking cost fell to 85.9 ms from 120.1 ms for E, but mean combined latency rose to 280.5 ms from 276.1 ms. G shared a 4.13-second generation outlier with BM25 on B081. G scored 54.2% EM versus 56.25% for E and missed two more version questions. P95 was 396.5 versus 384.3 ms.

Under an illustrative 200 ms mean budget, BM25 had the highest technical EM among eligible methods at 46.9%. Hybrid was faster at 154.9 ms but scored 43.75%. At 250 ms the gate reached 64.58% at 223.1 ms. None of these means guarantees a deadline. Repeating on other devices is necessary.

## Implementation record and limitations

### Runtime

Windows x64, Python 3.12.10, Ryzen 7 7435HS, 25.44 GB physical memory and RTX 4050 Laptop with 6,141 MiB. ONNX Runtime used four CPU threads for quantized AVX2 MiniLM models. Qwen2.5-0.5B-Instruct Q4_K_M ran via llama.cpp b13465 Vulkan, one slot, 4,096 context tokens, greedy decoding, seed 17 and 40 new tokens. Each of three passages was capped at 1,600 characters. The closed-book control uses a memory-only instruction. Other prompts and decoding settings are shared.

The model card describes a 0.49B architecture. The GGUF runtime reported 630,167,424 parameters. Both counts are disclosed because serialized tensors and architectural counts can differ. The file is 491,400,032 bytes. Exact revisions are pinned in fetch.py. No weights are redistributed.

### Computation

Source parsing took 280 ms. At size 256, embedding A and B took 3.49 and 7.87 seconds respectively, and index construction took 12.2 and 13.6 ms. The Python generation driver peaked at 101.1 MB across recorded samples. A separate server snapshot was 695.4 MB. Whole-device use sampled at 2,170 MiB includes unrelated programs. Median reported decoding throughput across non-skipped rows including reuse was 230 tokens/s. It excludes prompt processing.

Response time sums separate retrieval, reranking and generation measurements. It omits validation, UI, queueing and cold start. GPU warm-up, background applications, fixed retrieval order and repeated prompts affect measurements. No repeated-trial variance estimate, CPU generator benchmark or isolated VRAM peak is available.

### Conclusion and future work

On structured technical questions, explicit scope and abstention were valuable for different reasons. The former removed conflicting releases and the latter reduced unsupported attempts at a measurable coverage cost. Simple hybrid fusion did not consistently beat either retriever. The next study should use independently authored questions, blind human support checks, grouped uncertainty estimates, repeated warm and cold runs and an explicit multi-field extraction baseline. A larger corpus is needed to test scaling. These results do not establish general hallucination prevention.

## References and reproducibility

### Research

1. Lewis et al. (2020). [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401).

2. Reimers and Gurevych (2019). [Sentence-BERT](https://arxiv.org/abs/1908.10084).

3. Robertson and Zaragoza (2009). [The Probabilistic Relevance Framework, BM25 and Beyond](https://doi.org/10.1561/1500000019).

4. Cormack, Clarke and Buettcher (2009). [Reciprocal Rank Fusion](https://cormack.uwaterloo.ca/cormack/cormacksigir09-rrf.pdf).

5. Nogueira and Cho (2019). [Passage Re-ranking with BERT](https://arxiv.org/abs/1901.04085).

6. Rajpurkar, Jia and Liang (2018). [Know What You Don't Know](https://arxiv.org/abs/1806.03822).

7. Geifman and El-Yaniv (2017). [Selective Classification for Deep Neural Networks](https://arxiv.org/abs/1705.08500).

### Model and data sources

The [sentence encoder](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), [cross-encoder](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2), [Qwen architecture](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) and [GGUF release](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF) carry Apache 2.0 model cards. The [SQuAD distribution](https://rajpurkar.github.io/SQuAD-explorer/) uses CC BY-SA 4.0. scikit-learn [0.20.4](https://github.com/scikit-learn/scikit-learn/blob/0.20.4/COPYING) and [1.5.2](https://github.com/scikit-learn/scikit-learn/blob/1.5.2/COPYING) use three-clause BSD terms.

### Audit path

The [project repository](https://github.com/neurocoderai18-source/VerityRAG) includes the two corpora, question files, source notices and environment record. In results, start with summary.csv and paired.csv. Join answers.csv to retrieval.csv on question ID and method at size 256. Use E for F and no ranking for A. Compare raw JSON, the final decision and the reference separately.

From the project root run the CPU tests, then analyze.py and visualize.py to rebuild summaries and figures offline. For fresh inference, follow the README in a clean clone. The report describes the archived run. Retain original files when comparing a later run.
