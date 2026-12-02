# Final test report

Batch 5 acceptance was performed on 29 November 2026 on Windows build 26300 with 7.41 GiB visible RAM. The target is CPU inference and one supervised user on an 8 GB machine. **Release decision: Conditionally Ready for an FYP demonstration.** Rehearse the live browser workflow and real-model direct-claim path on the intended machine before presenting. Concurrent operation and production deployment remain unqualified.

## Recovery and inspection

The pre-change archive is at `reports/checkpoints/batch5-before-acceptance/working-tree.zip`. All 112 entries passed CRC and the archived working-tree files matched their source bytes. The archive contains the base commit, tracked patch, modified files, and untracked project artifacts. SHA-256 is `3d8ef890bccd6f2f6d140894d6a2ddf2c89a42bba6250155a71251222a46b94f`.

Inspection covered the app and graph entry points, configuration and dependencies, saved evaluation artifacts, report and evidence links, inference loading and concurrency behavior, and claims made in the UI. All 75 Python source files compiled. The installed environment passed `pip check`. The credential-pattern scan returned no matches in the scanned project source and artifacts. Local environment files and caches were excluded. No release-blocking import, configuration or path defect was reproduced. The Performance and limitations view previously cited a 20-case challenge whose results are absent from the export. It now marks the challenge unavailable for artifact verification, with an AppTest regression. Model and data artifacts, production thresholds and inference code were left intact.

## Acceptance cases

Live website startup was tested over loopback HTTP. The Gemini call used the application planner, outside the browser. Saved predictions characterize the recorded model runs. AppTest checks the Streamlit component tree. Mocked tests exercise application logic under controlled inputs.

| # | Feature | Case and expected outcome | Observed |
|---:|---|---|---|
| 1 | Startup | Start the app and request health and root endpoints. Expect healthy and HTTP 200. | Passed on actual Streamlit server. Browser rendering remains pending. |
| 2 | Live Gemini submission | Submit the vitamin D fracture question. Expect research progress and a result or clear failure. | Live planner passed after retry. Full website submission deferred. |
| 3 | Decomposition | Ask about older adults and fracture risk. Expect 3–5 distinct searchable questions. | Live planner returned three schema-valid questions. |
| 4 | Retrieval and reranking | Retrieve local chunks and apply MiniLM. Expect evidence ordering and a graceful fallback on failure. | Saved production benchmark and automated fallback cases passed. Fresh real-model run deferred. |
| 5 | Claim extraction | Give the extractor a cited fixture draft. Expect atomic claims with valid draft sentence references. | Automated structured extraction and lineage tests passed. |
| 6 | Supported verdict | Saved SciFact claim 230. Expect SUPPORTED. | Saved production prediction matched. Fresh inference deferred. |
| 7 | Refuted verdict | Saved SciFact claim 1370. Expect REFUTED. | Saved production prediction matched. Fresh inference deferred. |
| 8 | Insufficient evidence | Saved SciFact claim 1207. Expect NEI. | Saved production prediction matched. Fresh inference deferred. |
| 9 | Contradiction | Supply evidence with opposing votes. Expect potential conflict and review status. | Synthetic automated conflict and report exclusion cases passed. |
| 10 | Citation validation | Cite an unsupported or out-of-scope passage. Expect a visible review flag. | Automated validation and report cases passed. |
| 11 | Internal evidence links | Select an evidence reference. Expect the linked chunk to be identifiable. | Automated lineage and link output checks passed. Browser click deferred. |
| 12 | External publication link | Match title and abstract identity. Expect a verified link only on match. | Mocked metadata success and ambiguous-identity cases passed. Live link following deferred. |
| 13 | Workflow progress | Run the graph twice. Expect running and terminal stage events each time. | Mocked execution and queue tests passed. |
| 14 | Research report | Render a report with decisive and conflicted claims. Expect completed findings and separate review sections. | Automated report tests passed. Fresh browser-generated report deferred. |
| 15 | Markdown download | Click download and open the resulting file. Expect the displayed report content. | Markdown generation tested. Browser file download deferred. |
| 16 | Offline verification | Enter a claim without a hosted key. Expect local evidence and a verdict. | Mocked AppTest passed. Fresh real-model verification deferred. |
| 17 | Provider outage | Simulate provider failure. Expect bounded retries and recoverable partial status. | Mocked tests passed. The first live planner attempt surfaced a sanitized connection error. |
| 18 | Production dashboard | Open Evaluation. Expect 62.22% on 90 balanced claims and validated matrix. | AppTest and saved prediction validation passed. |
| 19 | Colab dashboard | Select all 11 runs. Expect comparisons, matrices, curves and retrieval metrics from artifacts. | AppTest and artifact regressions passed with model loaders blocked. |
| 20 | Performance views | Open Performance and limitations. Expect qualified timing and unavailable challenge. | AppTest passed. Chrome rendering deferred. |

The three saved verdict cases are positive controls. The full benchmark has 34 incorrect predictions among 90 claims. No acceptance example was used to tune thresholds.

All 218 baseline tests passed in 15.03 s. After the wording fix and its regression test, all 219 tests passed in 22.57 s using the repository virtual environment and offline model settings. `git diff --check` passed.

## Windows measurements

| Check | Result |
|---|---|
| Cold server process to health response | 6.10 s. Root HTTP 200. |
| Peak server process working set for HTTP startup | 75.1 MiB. This excludes browser sessions and inference. |
| Available system memory at server startup | 0.97 GiB before and 0.91 GiB after startup. |
| Chrome preflight and retry | Initial attempt deferred at 0.64 GiB available. At 1.33 GiB a later loopback check timed out, with a sampled minimum of 1.16 GiB. On retry at 1.44 GiB, Streamlit health passed and headless Chrome exited with code 2147483651 before its debugging endpoint became available. No browser navigation or downloads were verified. |
| Live Gemini planner | First attempt failed before an HTTP response after 3.57 s. Retry with network access passed in 1.36 s. |
| Warm real-model inference, repeated submissions and actual file download | Deferred. No Batch 5 timings or peak inference RAM measured. |
| Prior Batch 3 offline measurement | 24.78 s cold, 2.20 s median of five warm runs, 2.43 GiB peak process working set. The two-session Chrome check stopped below 0.38 GiB available RAM. |

The Batch 5 Chrome preflight reserved headroom above the historical stop point. No concurrent inference or browser load test was forced.

## Equal-weight readiness audit

Each component contributes up to one point using the original quarter-point scale. Full credit here indicates evidence sufficient for the limited academic scope. A score of 0.75 reflects material acceptance evidence with a remaining live, presentation or generalization gap.

| # | Component | Score | Evidence |
|---:|---|---:|---|
| 1 | Research question decomposition | 0.75 | Live planner succeeded. Browser submission pending. |
| 2 | Document and source retrieval | 1.00 | Saved SciFact retrieval and end-to-end outcomes, plus fallback tests. |
| 3 | BGE-M3 and FAISS | 1.00 | Prepared index and metadata, benchmark profile and artifact validation. |
| 4 | Cross-encoder reranking | 1.00 | Saved MiniLM evaluation and reranker fallback regression. |
| 5 | Claim extraction | 0.75 | Structured extraction and lineage tests passed. Fresh live graph run pending. |
| 6 | Pretrained DeBERTa verification | 1.00 | Production model profile and saved real-model verdicts verified. |
| 7 | Three-class verdict classification | 1.00 | Balanced saved benchmark and recomputed confusion matrix. |
| 8 | Claim-to-evidence mapping | 1.00 | Saved claim records and provenance tests. |
| 9 | Contradiction detection | 0.75 | Synthetic conflicts and review exclusions passed. Automatic scope alignment remains unqualified. |
| 10 | Citation validation | 0.75 | Automated entailment, provenance and metadata cases. Live publication-link traversal pending. |
| 11 | LangGraph orchestration | 1.00 | Graph stage order, timings and degradation tests. |
| 12 | LLM integration | 0.75 | Live Gemini planner and mocked outage tests. Full browser path pending. |
| 13 | Research report generation | 0.75 | Markdown content tests. Actual browser download pending. |
| 14 | Evaluation dashboard | 0.75 | All imported views AppTest-verified. Chrome pending. |
| 15 | Frontend and backend integration | 0.75 | Loopback startup and AppTest. Full browser journeys pending. |
| 16 | Error handling and offline fallback | 0.75 | Mocked outage and offline tests. Fresh real-model acceptance pending. |
| 17 | Windows and 8 GB RAM compatibility | 0.75 | Prior real-model measurements and current startup. Current inference and concurrency unqualified. |
| | **Total** | **14.50 / 17 (85.29%)** | Same total as the previous confirmed audit. |

See the [Supervisor demonstration](DEMO_GUIDE.md), [install and launch instructions](INSTALLATION_GUIDE.md), and [research integrity notes](MODEL_EVALUATION.md).

## December 1, 2026 completion verification

The focused extraction and Ollama request-path tests passed (76 tests). Planner, eligibility, answerability, NLI, graph, pipeline, report, and trace tests passed (159 tests). The complete repository test suite passed with the repository interpreter using `python -m pytest -q`: **476 passed in 26.15 s**. Invoking the standalone `pytest.exe` entry point instead failed to import the untracked `diagnostics` package during collection; using the virtual-environment interpreter module resolved that environment-specific path issue without modifying those files.

The Streamlit app started on loopback and `/_stcore/health` returned `ok`. One full research-mode graph run used local Ollama `qwen2.5:0.5b`, with no hosted provider or source-metadata lookup. It took 62.15 seconds and was correctly recorded as partial: planner fallback, five retrieved chunks, three successful facet extractions, two exact-source-span rejections, zero eligible evidence, no draft, and no claims or verdicts. Artifacts: [`20261201T145213.979589Z.md`](../reports/20261201T145213.979589Z.md) and [`20261201T145213.979589Z.trace.json`](../reports/20261201T145213.979589Z.trace.json). This demonstrates safe failure and trace generation, not a successful end-to-end research answer.

The later deterministic span-selection change replaces free-form quote reproduction with model-selected sentence/clause IDs resolved to exact source slices and offsets. Focused regression tests use the actual failed passages, chunks 6655 and 7610, and verify valid selections, unknown IDs, missing selections, repeated text offsets, and rejected unsupported normalized terms. One bounded Ollama request on chunk 6655 used `qwen2.5:0.5b` and took 8.24 seconds; it failed validation because three facets were marked present without selected spans. The output and schema were saved in [`20261201T151735.651193Z.ollama-schema-verification.json`](../reports/20261201T151735.651193Z.ollama-schema-verification.json). The request schema was then tightened to constrain presence/span combinations; no second model request was made. The earlier full smoke remains the latest end-to-end run.

The extraction contract now asks the model for `presence` and a required `span_id` only for present or ambiguous facets. The application derives a present facet's normalized value from the exact selected source slice; ambiguous and unreported values remain null. The prior live schema-verification response omitted normalized values, which are no longer part of the model contract. Downstream eligibility matching was not changed; exact sentence/clause values can miss semantically equivalent requested terms. The focused extraction/request-path suite passed 81 tests and the complete suite passed 481 tests. `git diff --check` was clean. No live model request or full research run was made for this contract change.

The production claim-verdict result remains 56/90 (62.22% accuracy, Macro-F1 0.6215), with retrieval hits 56/60 and NEI recall 53.33%. Evidence-pair experiments remain separate and are not end-to-end claim-verdict metrics. `git diff --check` was run after this report update.

The targeted eligibility compatibility update now derives a concise value only by locating one unique exact token sequence for a required facet in the selected source span. `original_wording` is that exact source substring, while `supporting_quote` and its offsets continue to cover the selected exact sentence/clause. Missing or unsupported wording and nearby detected multi-value/negation cues keep the facet ambiguous with null wording/value. Eligibility remains exact-match and fail-closed, so semantic synonyms are unresolved. Focused extraction, eligibility, graph, and request-path tests passed (140 tests); the full suite passed (485 tests). No live model request or full research run was performed.
