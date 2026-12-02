# Supervisor demonstration

Allow eight minutes. Rehearse once on the prepared Windows host with one Streamlit browser tab. Confirm cached models and provider reachability before presenting. Open the app from the repository root with `\.venv\Scripts\python.exe -m streamlit run app/app.py`.

| Time | Demonstrate | What to show |
|---|---|---|
| 0:00–1:00 | Open Verify | State that evidence is retrieved from local SciFact abstracts. Show the configured provider and artifact status. |
| 1:00–3:30 | Submit “Does vitamin D supplementation reduce fracture risk in older adults?” | Watch the staged workflow. Inspect the sub-questions, draft, and claim ↔ evidence mapping. Read the actual verdicts. |
| 3:30–4:30 | Inspect citations and export | Follow a chunk reference, inspect citation status, and open a verified external link if one appears. Download and open the Markdown report. |
| 4:30–5:30 | Run a direct claim | Use “Vitamin D supplementation reduces fractures.” Show the verdict and evidence. Explain that this path uses no hosted generation. Report content is generated internally, but the current direct-claim page does not expose a report tab or report download. |
| 5:30–7:30 | Compare dashboard conditions | Show the production claim-verification result (62.22% on 90 development claims), then Configuration A gold-pair versus TF-IDF retrieved conditions and the separate Phase 6/7 evidence-processing experiment views. Explain the metrics' denominators and that none measures research-question answerability. |
| 7:30–8:00 | Close with limitations | Explain the model selection, possible residual overlap, missing challenge export, and conditional single-user qualification. |

If Gemini is unavailable, show the warning, switch to Direct claim when memory permits, and demonstrate the saved dashboard. Explain that presence of a conflict, valid publication link, or particular verdict depends on the evidence returned.
