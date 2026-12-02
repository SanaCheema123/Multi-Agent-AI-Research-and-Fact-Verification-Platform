# Phase 3 blind review

Status is **awaiting human review**. The 120 candidates are synthetic and clustered into 40 related scenarios. Their provisional labels are bookkeeping only. Distribute only `blind_review.json` and this guide to reviewers. Keep the candidate labels, development traces, predictions and probabilities out of the review materials.

1. Have two people independently copy the blind packet and fill only their assigned reviewer fields. Neither reviewer should see the other person's labels before submission. Use stable reviewer IDs. A third person then reconciles differences in the adjudicator fields of a merged copy, retaining both original reviews and the rationale for the final verdict.
2. Mark **SUPPORTED** when the passage establishes the claim at its stated scope and strength. Mark **REFUTED** when it establishes an incompatible result at that same scope. Mark **NEI** when evidence is absent, uncertain, partial, irrelevant or unaligned. Absence of a reported effect is not an established absence of that effect. Treat statistical significance, direction, point estimates, equivalence and no-effect claims as distinct qualifiers.
3. Record population, intervention/exposure, comparator, outcome and timeframe for the claim and each passage. Record polarity and essential conjuncts. Use null or unknown if a field is unavailable. Quote the exact supporting text in `spans` and name the corresponding facet in each span record. Mark a missing field separately from an explicitly incompatible one. A compound claim needs evidence for all essential conjuncts to receive support.
4. Judge passage pairs separately from verdicts. **Comparable** requires evidence of aligned population, exposure, comparator, endpoint and timeframe. **Non-comparable** requires an explicit material incompatibility. Use **unknown** when key scope information is missing. For matching scope with genuinely unresolved strong opposition, use NEI at the case level and document both sides. Consider each passage's design and qualifiers when deciding whether the apparent opposition is genuine.
5. Preserve review disagreements and report agreement before adjudication. Human-adjudicate the semantic nearest neighbors and any ambiguous candidates. Keep related scenario groups together and avoid treating all 120 cases as independent. If exclusions or text revisions are necessary, make a separately versioned packet and new freeze before scoring. No human reviews, agreement statistics, or independent policy results exist yet.

After the review is complete and independent verification of its provenance is available, set the merged packet's top-level status to `human_review_complete`. Run the frozen runner on that external copy. The gate checks completeness and distinct reviewer IDs. It cannot authenticate reviewer identities. Keep the untouched blank packet as the hash-verified reference.

```powershell
.\.venv\Scripts\python.exe -B diagnostics/fact_verification/phase3/run_experiments.py --reviewed <completed-review.json>
```

Compare P0 with the frozen automatic candidate on identical model outputs. Interpret P3 with reviewer comparability as an annotation-assisted reference. Predeclare the primary measures as false definitive predictions on NEI and retention of true definitive verdicts. Review stratified accuracy, coverage, and recall with scenario-level clustering.
