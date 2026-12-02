# Phase 5A Local workflow

Run from the repository root.

```powershell
.\.venv\Scripts\streamlit.exe run diagnostics/fact_verification/phase5a/review_app.py --server.address 127.0.0.1
```

Enter a stable pseudonymous reviewer ID. Start with the initial queue. Saved records are scoped to the reviewer and queue hash. Toggle **Show only unreviewed** off to edit a prior label. SQLite stores progress in `~/.scifact_phase5a_annotations.sqlite3`. Download exports to a private location outside the repository. The app has no user authentication. Keep it local, have two reviewers work independently, and give the local adjudicator access to their exports only after both reviews are finished. If reviewers use separate machines, merge the exports' annotation arrays under the same queue hash before using the builder. Use unique reviewer IDs and retain timestamps. The export contains human attestations but cannot authenticate people.

The queue contains source context and optional triage cues. A subset of an annotated evidence set can still support or refute a claim. A lexical match without an annotation may also do so. Triage does not assign a label. Use **AMBIGUOUS / NEEDS REVIEW** when the selected passage and record leave the answer unclear. Distinguish topical relevance from sufficiency. An absent result does not establish the opposite outcome.

## Configuration A

Use the single `configuration_a_colab.zip` package and its `COLAB.md`. It contains the original verified Phase 4 training and validation pairs plus trainer inputs. No human annotations, model cache, review queues, production code or credential files are included. This is exploratory weak-neutral training.

## Configuration B — pending human review

The builder retains annotated support/refutation pairs and replaces weak unrelated neutrals with genuinely adjudicated relevant NEI. It requires at least two identified reviewer records, one separate adjudicator with rationale, timestamps, and the original queue hash. Review labels of support, refutation, or ambiguity stay recorded in the export. They are excluded from B's neutral additions. The original grouped train/validation assignment is preserved, with three labels required in each output split.

```powershell
.\.venv\Scripts\python.exe -B -m diagnostics.fact_verification.phase5a.build_configuration_b --annotations <merged-export.json>
```

Optional `--overlap-decisions` accepts a JSON array of decisions with `id`, `relation`, `reviewer_id`, `human_attestation`, and `rationale`. Use `semantic_duplicate`, `shared_topic`, `different`, or `ambiguous`. Compare the actual proposition, polarity, qualifiers, population and outcomes. Shared topic is not a duplicate. B excludes deterministic exact matches and human-confirmed semantic duplicates. Any undecided lexical flags remain risks to report. Shared source documents and exact reused evidence remain separate evaluation limitations.

When materialized, B's manifest references the unchanged A hyperparameters. The A ZIP preflight intentionally permits only original weak-neutral rows. Approve and validate a B-specific provenance-aware trainer preflight before packaging B for training.
