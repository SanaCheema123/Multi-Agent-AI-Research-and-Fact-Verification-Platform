"""Run the research workflow or export its Mermaid diagram."""

import argparse
import sys
from collections import Counter

from src.agents.graph import export_mermaid, run
from src.report import save_report
from src.schemas import ReportState

SAMPLE_QUESTION = "Does vitamin D supplementation reduce fracture risk?"


def print_details(state: ReportState) -> None:
    evidence_by_claim = {
        (result.claim_id, evidence.evidence_id): evidence
        for result in state.results
        for evidence in result.evidence
    }
    print("Details")
    for conflict in state.conflicts:
        print(f"Conflict: claim_id_a={conflict.claim_id_a} claim_id_b={conflict.claim_id_b}")
        for side, claim_id, evidence_id in zip(
            ("a", "b"), (conflict.claim_id_a, conflict.claim_id_b), conflict.evidence_ids
        ):
            evidence = evidence_by_claim.get((claim_id, evidence_id))
            if evidence is None:
                print(f"  {side}: evidence {evidence_id} unavailable")
            else:
                print(f"  {side}: doc_id={evidence.doc_id} text={evidence.text[:200]!r}")
        for score in ("topic_similarity", "a_to_b", "b_to_a"):
            print(f"  {score}: {conflict.scores.get(score)}")
    for result in state.results:
        print(f"Claim {result.claim_id}: verdict={result.verdict} max_pair_score={result.confidence}")
    print(f"Draft status: {state.draft.status if state.draft else 'unavailable'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question", default=SAMPLE_QUESTION)
    parser.add_argument("--export-mermaid", action="store_true", help="Write docs/workflow.mmd and exit.")
    parser.add_argument("--show-details", action="store_true", help="Print conflicts, claim results, and draft status.")
    parser.add_argument("--save-report", action="store_true", help="Save a Markdown report in reports/.")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if args.export_mermaid:
        print(f"Wrote {export_mermaid()}")
        return

    state = run(args.question)
    for node, status in state.node_status.items():
        print(f"{node:<18} {status:<8} {state.timings[node]:.3f}s")
    counts = Counter(result.verdict for result in state.results)
    citation_issues = sum(check.status in {"citation_mismatch", "unresolvable"} for check in state.citation_checks)
    print("Summary")
    for verdict in ("SUPPORTED", "REFUTED", "NEI"):
        print(f"{verdict}: {counts[verdict]}")
    print(f"Conflicts: {len(state.conflicts)}")
    print(f"Citation issues: {citation_issues}")
    print(f"Off-topic or over-limit claims: {len(state.off_topic_claims)}")
    print(f"Rejected claims: {len(state.rejected_claims)}")
    print(f"Errors: {len(state.errors)}")
    for error in state.errors:
        print(f"- {error.node} ({error.error_type}): {error.message}")
    if args.show_details:
        print_details(state)
    if args.save_report:
        if state.report_markdown is None:
            parser.exit(1, "Report generation failed. See the workflow errors above.\n")
        print(f"Wrote {save_report(state)}")


if __name__ == "__main__":
    main()
