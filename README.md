# Multi-Agent AI Research and Fact-Verification Platform


https://github.com/user-attachments/assets/68a6fee0-abee-4bbb-bbc8-fb1532c21421


This project is a supervised academic prototype for research question support and direct claim verification against a local SciFact corpus. Research mode plans searchable questions, retrieves and reranks passages, extracts passage-level facets, assesses source eligibility, drafts from compatible evidence, extracts and filters claims, verifies claims with natural language inference (NLI), analyzes possible contradictions, independently assesses question answerability, checks citations, and produces a Markdown report. Direct claim mode follows a shorter retrieval and verification path without research drafting, claim extraction, independent research-question assessment, or citation checks. The Streamlit Evaluation page reads saved evaluation artifacts.

## Architecture

```mermaid
flowchart TD
    start --> planner --> retrieve --> evidence_facet_extraction --> eligibility_assessment
    eligibility_assessment --> drafter --> claim_extractor --> relevance_filter
    relevance_filter --> verifier --> contradiction --> question_answerability_assessment
    question_answerability_assessment --> citation --> report --> finish
    direct[Direct claim mode] --> direct_retrieval[Retrieve]
    direct_retrieval --> direct_verifier[Verify claim]
    direct_verifier --> direct_contradiction[Analyze contradictions]
    direct_contradiction --> direct_report[Generate internal report content]
```

The sequential in-process LangGraph contains 12 ordered nodes: `planner`, `retrieve`, `evidence_facet_extraction`, `eligibility_assessment`, `drafter`, `claim_extractor`, `relevance_filter`, `verifier`, `contradiction`, `question_answerability_assessment`, `citation`, and `report`. Direct claim mode uses local retrieval, verification, contradiction analysis, and internal report generation while skipping the research-only work; its Streamlit branch does not expose the report tab or save/download the report. See [the workflow diagram](docs/workflow.mmd). Retrieval uses FAISS and an optional cross-encoder reranker. DeBERTa NLI contributes claim-level SUPPORTED, REFUTED, or NEI verdicts.

## Windows setup

Run from the repository root in PowerShell with Python 3.11.

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item -LiteralPath .env.example -Destination .env
```

`requirements.txt` contains core runtime dependencies. Install `requirements-evaluation.txt` for evaluation commands, or `requirements-dev.txt` to include evaluation and test dependencies. These files constrain supported versions but are not a fully locked or hash-verified environment.

Reuse an existing Python 3.11 virtual environment if available. Copy the example only when creating a new `.env`. Process environment variables override `.env` values. Relative paths resolve from the repository root.

The general application configuration defaults to the `BAAI/bge-reranker-v2-m3` reranker. The graph and Verify page use the benchmark profile, which overrides it with `cross-encoder/ms-marco-MiniLM-L-6-v2` and the TRAIN cutoffs in `results/thresholds.json`. The Verify page and report show the effective NLI model, reranker, retrieval pool size, and thresholds. To use Gemini for the graph, set `LLM_PROVIDER=gemini` and provide `GEMINI_API_KEY` in the local `.env`; model weights load from the local cache.

The `.env.example` revisions are BGE-M3 `5617a9f61b028005a4858fdac845db406aefb181`, the general BGE reranker `953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e`, and DeBERTa `6f5cf0a2b59cabb106aca4c287eed12e357e90eb`. The benchmark profile uses MiniLM revision `233902d25c440f23af6f7d6e94d2946bac0bee0a`.

## Expected data artifacts

| Path | Contents |
| --- | --- |
| `data/scifact/data/` | `corpus.jsonl` and train, dev, and test claim JSONL files |
| `data/scifact/processed/nli_eval_100.csv` | Gold claim–evidence pairs for NLI evaluation |
| `data/scifact_bgem3.faiss` | Inner-product index with 21,651 normalized 1,024-dimensional BAAI/bge-m3 vectors |
| `data/scifact_chunks.json` | Chunk metadata in FAISS row order |
| `data/models/scifact_nli/` | Optional fine-tuned binary model with weights, config, and tokenizer files |

Retrieval queries must match the index embedding model, normalization, and 256-token sequence limit. The indexed passages use `title + ". " + text`.

## Build the SciFact index in Colab

Place the SciFact `corpus.jsonl` in the Colab working directory. Enable a GPU runtime if available. Run the following in a notebook cell, then run the Python cell below.

```python
%pip install faiss-cpu sentence-transformers
```

```python
import json
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

chunks = []
with Path("corpus.jsonl").open(encoding="utf-8") as corpus:
    for line in corpus:
        doc = json.loads(line)
        sentences = doc["abstract"]
        for start in range(0, max(1, len(sentences) - 1), 2):
            chunks.append({
                "chunk_id": len(chunks),
                "doc_id": doc["doc_id"],
                "title": doc["title"],
                "sent_start": start,
                "text": " ".join(sentences[start:start + 3]).strip(),
            })

assert len(chunks) == 21_651
embedder = SentenceTransformer("BAAI/bge-m3")
embedder.max_seq_length = 256
index = faiss.IndexFlatIP(1024)
for start in range(0, len(chunks), 128):
    batch = chunks[start:start + 128]
    vectors = embedder.encode(
        [f"{chunk['title']}. {chunk['text']}" for chunk in batch],
        batch_size=16,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    index.add(np.ascontiguousarray(vectors, dtype=np.float32))

assert index.ntotal == len(chunks)
faiss.write_index(index, "scifact_bgem3.faiss")
Path("scifact_chunks.json").write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")
```

Download both outputs into the local `data/` directory. Keep the pair together so each FAISS row matches its chunk ID. The builder uses a three-sentence window with stride two, retaining short abstracts and trailing two-sentence windows.

## Run the Stage 0 smoke test

```powershell
.venv\Scripts\python.exe -c "from src.config import load_settings; print(load_settings())"
```

The output shows resolved paths, model settings, and thresholds. API keys are excluded from the printed settings. The smoke test requires no model weights or network access.

`ClaimResult.nli_scores` maps evidence IDs to label scores. Each evidence record carries its document ID, chunk ID, and starting sentence index.

## Run the app

From the repository root, start Streamlit with the repository's virtual environment.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/app.py
```

- **Verify → Research question** runs the verification graph, displays the draft, claim verdicts, evidence, conflicts, and citation checks, and offers a Markdown download. A provider outage can leave a partial report with local retrieval results.
- **Verify → Direct claim (offline)** checks one factual statement you enter against local SciFact evidence. It uses the same retrieval and NLI profile and needs no hosted credentials. Research drafting, claim extraction, independent research-question answerability, and citation checking are skipped. The graph generates report content internally, but the current direct-claim page does not expose a report tab or save/download that report.
- Research reports distinguish the chunks used by the extractor from the passages retrieved for verification. Use a chunk link in a verdict, citation, or lineage entry to inspect the local passage. Draft citations are individually checked and flagged for review when unsupported, invalid, missing, or unavailable.
- **Evaluation** reads saved artifacts from `results/`. It shows retrieval and gold-evidence NLI metrics, compares retrieval-to-verdict claim verification runs, and shows node timings after a graph run in the current session.

Claim-level NLI verdicts, source-level evidence eligibility, and independent research-question answerability are separate assessments. Only explicitly compatible passages enter Phase 2 research drafting and claim extraction; failed, unresolved, or unassessed eligibility is not promoted. Independently retrieved NLI evidence without a matching eligibility trace stays `not_assessed`. Older traces missing a Phase 2 assessment are not inferred from legacy draft-derived answerability (`answer_provided`, `insufficient_evidence`, or `draft_failed`). The genuine legacy fallback is used only when planning was not run, and is distinct from a Phase 2 planning or eligibility failure. See [system architecture](docs/SYSTEM_ARCHITECTURE.md) for the assessment and failure details.

Evaluation separates the production SciFact benchmark, Colab experiments, and Windows performance. The Configuration A dashboard shows model comparisons, per-class scores and confusion matrices, recorded learning curves, fusion, and TF-IDF retrieval metrics from local artifacts. The dashboard identifies metrics recomputed from saved predictions and metrics checked against saved confusion matrices. Separate Phase 6 and Phase 7 dashboard views show fixed-input evidence-processing GPU experiments; their results are not comparable to or combined with the production 90-claim retrieval-to-verdict result. Phase 8 has experimental evaluation code/configurations but no verified scored result artifact in this workspace. See the [evaluation artifact import and verification notes](docs/colab-evaluation-transfer.md) and [model evaluation](docs/MODEL_EVALUATION.md).

Verify validates the configured FAISS index and SciFact metadata, the TRAIN thresholds in the configured results directory, and local model files. The website loads model weights from disk. If the MiniLM reranker fails, verification continues in FAISS order and records partial completion. An unverified result indicates a processing failure. An NEI verdict indicates that retrieval returned no evidence or that the successfully scored evidence did not meet a verdict threshold.

Set `LLM_PROVIDER=gemini`, `groq`, or `ollama` in the repository's `.env` or process environment for research mode. Gemini requires `GEMINI_API_KEY`, Groq requires `GROQ_API_KEY`, and Ollama requires a running endpoint and the configured model. The readiness display checks configuration and local artifacts. A live request confirms provider availability. Evaluation can open independently using the saved artifacts.

Research mode can resolve PubMed links for up to two source documents per run. It sends only public source titles to Europe PMC and requires a title and abstract-text match before attaching a link. Set `RESOLVE_SOURCE_METADATA=false` to skip these lookups. Evidence retrieval always uses the local SciFact corpus.

The website defaults to four PyTorch CPU threads (`CPU_THREADS=4`). Streamlit queues verification runs across sessions and reuses one loaded instance of each model. Exact embeddings, reranking inputs, and ordered NLI pairs can be reused within a run. Query and passage scores are cleared from the inference cache when the run ends. DeBERTa uses single-pair inference to avoid padding longer passages into a CPU batch.

Conflict analysis uses up to 24 passage pairs (`CONTRADICTION_PAIR_BUDGET`) and 16 claims. Same-claim comparisons examine passages with opposing thresholded votes. Cross-claim comparisons keep the existing topical eligibility rule and consider different documents. When both queues have candidates, they share the pair budget, with unused slots available to the other queue. Stages report omitted or failed comparisons. Opposing votes require scope review and are excluded from verified findings. The original verdict and all passage scores remain visible. Automated conflict signals do not confirm that populations, outcomes, or conditions match.

## Run the pipeline, graph, and tests

```powershell
.\.venv\Scripts\python.exe -m scripts.try_pipeline "Vitamin D supplementation reduces fractures."
.\.venv\Scripts\python.exe -m scripts.run_graph --question "Does vitamin D supplementation reduce fracture risk?" --save-report
.\.venv\Scripts\python.exe -m scripts.run_graph --export-mermaid
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q tests diagnostics
```

## Evaluation commands

Keep exploratory outputs separate so the saved benchmark results and frozen TRAIN cutoffs remain intact. Run this block in a PowerShell session used for exploratory evaluation.

```powershell
$env:RESULTS_DIR = "results/scratch"
$env:RERANKER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
$env:USE_RERANKER = "true"
.\.venv\Scripts\python.exe -m eval.inspect_scifact
.\.venv\Scripts\python.exe -m eval.prepare_nli_eval
$env:NLI_EVAL_PATH = "results/scratch/nli_eval_100.csv"
.\.venv\Scripts\python.exe -m eval.eval_retrieval --limit 20 --no-rerank
Copy-Item results/scratch/retrieval_metrics.json results/scratch/retrieval_no_rerank.json
.\.venv\Scripts\python.exe -m eval.eval_retrieval --limit 20
Copy-Item results/scratch/retrieval_metrics.json results/scratch/retrieval_minilm_rerank.json
.\.venv\Scripts\python.exe -m eval.eval_nli_gold --limit 100
Copy-Item results/thresholds.json results/scratch/thresholds.json
.\.venv\Scripts\python.exe -m eval.eval_end_to_end --limit 30 --seed 42 --tag exploratory
```

The NLI pair generator defaults to `results/scratch/nli_eval_100.csv` and refuses to replace an existing file. Use `--overwrite` only when intentionally replacing that output. Set `NLI_EVAL_PATH` as above to evaluate the generated scratch CSV; the committed `data/scifact/processed/nli_eval_100.csv` is left untouched by default.

For a separate TRAIN-only tuning experiment, run `python -m eval.tune_thresholds --retrieved --limit 90 --seed 42` with the scratch `RESULTS_DIR` still set. The command writes tuning results to that directory. Keep the original [thresholds.json](results/thresholds.json) for the final evaluation.

The held-out run used the following command with `RESULTS_DIR` pointing to `results/`, MiniLM reranking, and the frozen TRAIN cutoffs (support 0.4, refute 0.9). It excludes dev30 and smoke claims, uses seed 7 with 30 claims per class, and refuses to overwrite the completed final outputs.

```powershell
.\.venv\Scripts\python.exe -m eval.eval_end_to_end --tag final --exclude-seen --seed 7 --limit 90
.\.venv\Scripts\python.exe -m eval.error_analysis
```

## Saved results

### Retrieval on SciFact dev

| Saved run | n | Recall@5 | Recall@10 | Recall@20 | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| [FAISS only](results/retrieval_no_rerank.json) | 20 | 85% | 95% | 100% | 0.843 |
| [FAISS + MiniLM](results/retrieval_minilm_rerank.json) | 20 | 95% | 100% | 100% | 0.860 |

### Gold-evidence NLI

These are the two methods in [nli_gold_zero_shot.json](results/nli_gold_zero_shot.json). Macro-F1 averages SUPPORTED and REFUTED.

| Method | n | Accuracy | Wilson 95% CI | Macro-F1 | NEI predictions |
| --- | ---: | ---: | ---: | ---: | ---: |
| Binary forced argmax (SUPPORT/REFUTE only) | 100 | 86% | 77.9–91.5% | 0.859 | 0 |
| Thresholded (0.75 / 0.75) | 100 | 41% | 31.9–50.8% | 0.543 | 56 |

The 86% is binary forced-argmax accuracy on supplied gold evidence pairs, not three-class or end-to-end accuracy. The 90-claim production result below is a different retrieval-to-verdict task. The saved 100-pair diagnostic and 90-claim development slice share 37 claim IDs, so they are not independent claim-level validation samples.

### Retrieval-to-verdict claim verification accuracy

The benchmark measures claim verification from retrieved evidence. The LLM drafting and reporting graph runs separately.

| Saved run | n | Support / refute | Accuracy | Wilson 95% CI | Macro-F1 |
| --- | ---: | --- | ---: | ---: | ---: |
| [Dev30](results/e2e_dev30.json) | 30 | 0.30 / 0.30 | 63.3% | 45.5–78.1% | 0.611 |
| [Dev30, gold-tuned cutoffs](results/e2e_dev30_gold_thresholds.json) | 30 | 0.30 / 0.30 | 63.3% | 45.5–78.1% | 0.611 |
| [Dev30, retrieved-evidence cutoffs](results/e2e_dev30_retrieved_thr.json) | 30 | 0.40 / 0.90 | 70.0% | 52.1–83.3% | 0.700 |
| [Dev30, retrieved-evidence v1 snapshot](results/e2e_dev30_retrieved_thr_v1.json) | 30 | 0.40 / 0.90 | 70.0% | 52.1–83.3% | 0.700 |
| [Final held-out dev slice](results/e2e_final_heldout.json) | 90 | 0.40 / 0.90 | 62.2% | 51.9–71.5% | 0.621 |

The final 90-claim SciFact development slice was evaluated once, with zero overlap against the prior dev30 and smoke runs. It shares 37 claim IDs with the separate 100-pair gold-evidence NLI diagnostic; the tasks differ, but these are not independent claim-level validation samples. SciFact test labels are not public. The [final predictions](results/e2e_final_heldout_predictions.csv) and [error analysis](results/error_analysis.md) record individual outcomes.

## Limitations

- Gold-evidence NLI receives annotated passages directly. Retrieval-to-verdict claim verification also depends on retrieval and reranking.
- The retrieval sample and dev slices are small. Their results are sensitive to sample composition, and the reported accuracy confidence intervals are wide. Balanced dev sampling changes the class mix.
- The corpus is SciFact-only. The evaluation uses single-annotator labels and cannot estimate inter-annotator agreement. Test labels are hidden, so the final evaluation uses held-out dev claims.
- The Configuration A fine-tuned results around 91% are evidence-pair classification results, not end-to-end claim-verification accuracy. Phase 6/7 are fixed-input experiments, not independent production validation; Phase 8 has no verified scored benchmark result.
- The deployed NLI model is zero-shot DeBERTa-v3-base. A fine-tuned DeBERTa-small was trained in Colab and remains outside the integrated pipeline.
- LLM output varies from run to run. Free-tier Gemini requests can return HTTP 503, including after retries.
- Conflict and citation detectors were tested mostly with synthetic fixtures and unit tests. Automated verdicts and flagged conflicts require human review before consequential use.
