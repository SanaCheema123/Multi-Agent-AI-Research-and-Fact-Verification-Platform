"""Local annotation interface for the Phase 5A scientific evidence queue."""

import hashlib
import json
import sys
from pathlib import Path

import streamlit as st

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from annotations import LABELS, REASONS, ROLES, records, save

QUEUE_PATH = HERE / "review_queue.json"
# Store mutable private annotations outside the Git workspace.
DB = Path.home() / ".scifact_phase5a_annotations.sqlite3"


def main():
    st.set_page_config(page_title="Scientific evidence review", layout="wide")
    st.title("Scientific evidence review")
    st.caption("Local reviewer tool · Phase 5A")
    raw = QUEUE_PATH.read_bytes()
    queue_hash = hashlib.sha256(raw).hexdigest()
    queue = json.loads(raw)["items"]
    ids = {item["id"] for item in queue}
    with st.expander("Annotation instructions", expanded=True):
        st.markdown(
            "**SUPPORTED:** the selected passage establishes the scoped claim. "
            "**REFUTED:** it establishes an explicitly incompatible result in the same scope. "
            "**NEI:** the passage does not establish either direction, including absent outcomes and scope mismatches. "
            "**AMBIGUOUS / NEEDS REVIEW:** wording, evidence interpretation or study scope is unclear.\n\n"
            "Judge the selected passage. Use context to resolve references and record if missing context matters. "
            "Check population, intervention, comparator, outcome, timeframe, uncertainty and every conjunct. "
            "Two reviewers should work independently before adjudication."
        )
    reviewer = st.sidebar.text_input("Reviewer ID").strip()
    role = st.sidebar.selectbox("Role", ROLES)
    batch = st.sidebar.selectbox("Queue", ["initial", "later", "all"])
    if not reviewer:
        st.info("Enter your reviewer ID to begin or resume.")
        return
    saved = records(DB, queue_hash)
    mine = {row["sample_id"]: row for row in saved if row["reviewer_id"] == reviewer}
    cases = [item for item in queue if batch == "all" or item["batch"] == batch]
    if st.sidebar.toggle("Show only unreviewed", value=True):
        cases = [item for item in cases if item["id"] not in mine]
    st.sidebar.caption(f"{len(mine)} saved annotations for this reviewer")
    export = [row for row in saved if row["reviewer_id"] == reviewer or role == "adjudicator"]
    st.sidebar.download_button("Export annotations", json.dumps({
        "queue_sha256": queue_hash, "annotations": export,
    }, ensure_ascii=False, indent=2), "phase5a_annotations.json", mime="application/json")
    if not cases:
        st.success("No candidates remain in this view.")
        return
    item = st.selectbox("Candidate", cases, format_func=lambda row: f"{row['rank']} · {row['id']}")
    current = mine.get(item["id"], {})
    st.subheader("Claim")
    st.text(item["claim"])
    st.subheader("Selected evidence")
    st.text(item["evidence"])
    st.caption(f"SciFact document {item['doc_id']} · sentence indices (zero-based): {item['sentence_indices']}")
    st.text(item["document_title"])
    with st.expander("Source abstract context"):
        for index, sentence in enumerate(item["context"]):
            st.text(f"{index}: {sentence}")
    if role == "adjudicator":
        with st.expander("Independent reviewer submissions"):
            for row in saved:
                if row["sample_id"] == item["id"] and row["role"] == "reviewer":
                    st.text(f"{row['reviewer_id']} · {row['label']} · {row['rationale']}")
    with st.form(f"review-{reviewer}-{role}-{item['id']}"):
        label = st.radio("Your label", LABELS,
                         index=LABELS.index(current["label"]) if current else None)
        reasons = st.multiselect("Optional reasons", REASONS, default=current.get("reasons", []))
        relevant = st.checkbox("Evidence is topically relevant", value=current.get("relevant", False))
        rationale = st.text_area("Rationale", value=current.get("rationale", ""))
        attested = st.checkbox("I reviewed this evidence myself.")
        if st.form_submit_button("Save annotation"):
            try:
                save(DB, queue_hash, {"sample_id": item["id"], "reviewer_id": reviewer, "role": role,
                                     "label": label, "reasons": reasons, "relevant": relevant,
                                     "rationale": rationale, "human_attestation": attested}, ids)
            except ValueError as error:
                st.error(str(error))
            else:
                st.rerun()


if __name__ == "__main__":
    main()
