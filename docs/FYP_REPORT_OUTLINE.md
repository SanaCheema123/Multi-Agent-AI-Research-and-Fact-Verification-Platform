# FYP report outline

Use this outline for the final written submission. Keep claims tied to the saved code, dataset artifacts, evaluation outputs, and cited literature. Do not describe the prototype as a distributed multi-agent system: its production workflow is a sequential LangGraph. Do not present evidence-pair scores as end-to-end claim-verdict accuracy.

## 1. Abstract

Summarize the research problem, system approach, evaluated dataset, actual production result (56/90; 62.22% accuracy; Macro-F1 0.6215), and key limitations. State that the latest live research smoke ended partial and did not produce verified claims.

## 2. Introduction

Introduce the difficulty of locating, tracing, and assessing scientific evidence for research questions. Define the intended users and the supervised academic-prototype scope.

## 3. Problem Statement

Describe the risk of unsupported scientific answers, opaque evidence selection, invalid citations, and conflating retrieval or pair-classification scores with complete claim verification.

## 4. Objectives

List the project objectives: question planning, SciFact retrieval, passage provenance, structured facet extraction, conservative eligibility, claim verification, contradiction review, answerability, citation checks, transparent reports, and evaluation.

## 5. Literature Review

Review source-backed work on scientific claim verification, evidence retrieval, natural-language inference, structured language-model output, and provenance. Add only references that have been independently checked; no bibliography is supplied by this outline.

## 6. Proposed Methodology

Explain the local SciFact corpus and index, research-question workflow, conservative evidence eligibility, NLI labels, citation checks, datasets and splits, metrics, thresholds, and reproducibility controls. Distinguish development-slice evaluation from supplied-evidence pair experiments.

## 7. System Architecture

Describe the Streamlit interface, the sequential 12-node LangGraph, BGE-M3 and FAISS retrieval, MiniLM reranking, Ollama or configured hosted generation, DeBERTa verification, report export, and versioned trace. Document each failure and fallback boundary.

## 8. Implementation

Describe the Python modules and schemas, exact-source quote validation, evidence identity and chunk lineage, fail-closed eligibility, bounded diagnostics, provider timeout configuration, and test organization. Explain that facet normalization currently preserves source wording.

## 9. Experimental Setup

Record hardware and software versions, model names/revisions, local model availability, corpus and dataset versions, thresholds, random seeds where applicable, split construction, and exact commands. Separate CPU live smoke behavior from saved benchmark evaluation.

## 10. Results and Discussion

Report 56/90 production accuracy, Macro-F1 0.6215, retrieval hits 56/60, and NEI recall 53.33%. Report the 260-pair internal experiment and 338-pair gold-evidence experiment separately, with their own denominators and definitions. Discuss the partial December 1 smoke (3/5 facet extractions; 0 eligible passages; 0 claims/verdicts) and its exact-span failures.

## 11. Limitations

Discuss corpus coverage, development-slice size, model variability, conservative exact phrase matching, identity normalization, no successful live end-to-end research answer in the latest smoke, memory pressure on the 8 GB CPU host, evaluation overlap, synthetic conflict tests, and the need for expert review.

## 12. Conclusion and Future Work

Summarize demonstrated functionality without claiming a successful live research answer. Prioritize reliable source-span selection under unchanged validators, then rerun one bounded live workflow. Consider synonym-aware normalization only with explicit source support and separate validation.

## 13. References

List verified bibliographic references for SciFact, the retrieval and reranking models, DeBERTa/NLI, LangGraph, Streamlit, and any cited methods. Confirm title, authors, venue, year, and DOI or stable URL from primary sources before submission; do not cite this outline as evidence.
