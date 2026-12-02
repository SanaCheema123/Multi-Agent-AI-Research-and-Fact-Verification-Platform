"""Experimental review policy. Raw decisions are retained without changing production thresholds."""

import re

REPRESENTATIONS = ("full", "normalized_full", "normalized_context_dedup")
HYBRIDS = ("hybrid", "selective_hybrid")
EXTRA_FORWARD_BUDGET = 4
REVIEW = "REVIEW_REQUIRED"
CONTEXT_CUE = re.compile(r"\b(?:arms?|subgroups?|whereas|although|respectively|either|only|not|without)\b", re.I)
GAP_CUE = re.compile(
    r"\b(?:too few|unavailable|unreported|were excluded|no .{0,45} (?:data|scores)|"
    r"not .{0,25}(?:report|assess|measur|determin|document)[a-z]*)\b", re.I
)
DRUG_NAME = re.compile(r"\bdrug\s+([a-z](?:-[a-z0-9]+)?|[0-9]+)\b", re.I)
CONTENT_STOPWORDS = frozenset("""
    a an and are as at be been by did do does for from had has have in into is it its of on or
    that the their them there these this those to was were what when where which who with without
    no not role result results study studies evidence data effect effects level levels group groups
    report reported reporting measured measure measuring assess assessed assessment determine determined
""".split())


def content_terms(text):
    """Return simple lexical anchors, excluding common grammatical and report words."""
    return {word for word in re.findall(r"[a-z][a-z0-9-]*", text.casefold())
            if word not in CONTENT_STOPWORDS and len(word) > 1}


def evidence_relevance(claim, item):
    """Exclude plainly off-topic evidence while retaining the source for auditing."""
    premise = item.get("premise") or item.get("original_scored_input") or item.get("original_full_passage", "")
    claim_drugs = {name.casefold() for name in DRUG_NAME.findall(claim)}
    evidence_drugs = {name.casefold() for name in DRUG_NAME.findall(premise)}
    if claim_drugs and evidence_drugs and not claim_drugs.intersection(evidence_drugs):
        return False, "named_drug_mismatch"
    if not content_terms(claim).intersection(content_terms(premise)):
        return False, "no_shared_claim_topic_terms"
    return True, None


def compound_gap(claim, items):
    """Detect explicit missing evidence for a coordinated claim component."""
    if not re.search(r"\b(?:and|or)\b", claim, re.I):
        return None
    claim_terms = content_terms(claim)
    for item in items:
        premise = item.get("premise") or item.get("original_scored_input") or item.get("original_full_passage", "")
        for sentence in re.split(r"(?<=[.!?])\s+", premise):
            if GAP_CUE.search(sentence):
                component_terms = claim_terms.intersection(content_terms(sentence))
                if component_terms:
                    return {"evidence_id": item["id"], "unreported_claim_terms": sorted(component_terms),
                            "gap_sentence": sentence}
    return None


def decide_with_safeguards(claim, evidence, decide, settings):
    """Use the production aggregation on eligible evidence, then apply conservative checks."""
    eligible, excluded = [], []
    for item in evidence:
        is_relevant, reason = evidence_relevance(claim, item)
        item["verdict_eligible"] = is_relevant
        item["verdict_exclusion_reason"] = reason
        (eligible if is_relevant else excluded).append(item)

    all_scores = {item["id"]: item["probabilities"] for item in evidence}
    eligible_scores = {item["id"]: item["probabilities"] for item in eligible}
    raw_prediction = decide(all_scores, settings)
    prediction = decide(eligible_scores, settings)
    support_threshold = settings.support_threshold
    ambiguities = [
        {"evidence_id": item["id"], "doc_id": item["doc_id"],
         "entailment": item["probabilities"]["entailment"],
         "contradiction": item["probabilities"]["contradiction"]}
        for item in eligible
        if item["probabilities"]["entailment"] >= support_threshold
        and item["probabilities"]["contradiction"] >= support_threshold
    ]
    gap = compound_gap(claim, eligible) if prediction == "SUPPORTED" else None
    reasons = []
    if excluded:
        reasons.append("irrelevant_evidence_excluded")
    if gap:
        prediction = "NEI"
        reasons.append("compound_claim_component_unreported")
    return raw_prediction, prediction, {
        "excluded_evidence": [{"id": item["id"], "reason": item["verdict_exclusion_reason"]}
                              for item in excluded],
        "ambiguous_evidence_scores": ambiguities,
        "compound_claim_gap": gap,
        "safeguard_reasons": reasons,
    }


def overlaps(first, second):
    return (first["doc_id"] == second["doc_id"]
            and bool(set(first["original_indices"]) & set(second["original_indices"])))


def triggers(full):
    evidence = full["evidence"]
    return (
        full["prediction"] == "NEI" or full["opposing"]
        or any(overlaps(a, b) for i, a in enumerate(evidence) for b in evidence[i + 1:])
        or any(CONTEXT_CUE.search(item["original_full_passage"]) or GAP_CUE.search(item["original_full_passage"])
               for item in evidence)
    )


def opposing_records(views):
    records = []
    for name, row in views.items():
        by_id = {item["id"]: item for item in row["evidence"]}
        for pair in row["opposing_pairs"]:
            left, right = (by_id[pair[key]] for key in ("supported", "refuted"))
            same_doc = left["doc_id"] == right["doc_id"]
            left_ids, right_ids = set(left["scored_indices"]), set(right["scored_indices"])
            if same_doc and left_ids & right_ids:
                kind = "overlapping_source_scope_unknown"
            else:
                kind = "distinct_source_sentences_scope_unknown"
            records.append({"representation": name, "kind": kind, **pair})
    return records


def finalize(views):
    baseline = views["full"] if "full" in views else next(iter(views.values()))
    predictions = {method: row["prediction"] for method, row in views.items()}
    disagreement = len(set(predictions.values())) > 1
    source = opposing_records(views)
    ambiguities = [
        {"representation": name, **record}
        for name, row in views.items()
        for record in row.get("ambiguous_evidence_scores", ())
    ]

    # Also detect conflicting votes on the same input source across representations.
    by_source = {}
    for row in views.values():
        for item in row["evidence"]:
            by_source.setdefault((item["doc_id"], item["id"]), set()).add(item["threshold_vote"])
    # Neutral/decisive changes are coverage signals. Opposite decisive votes are instability signals.
    flips = [{"doc_id": doc_id, "id": key} for (doc_id, key), labels in by_source.items()
             if {"SUPPORTED", "REFUTED"} <= labels]
    review = bool(source or disagreement or flips or ambiguities)
    return {
        "prediction": baseline["prediction"],
        "final_verdict": REVIEW if review else baseline["prediction"],
        "opposing": bool(source),
        "review_required": review,
        "representation_disagreement": disagreement,
        "source_opposing_votes": source,
        "same_source_vote_flips": flips,
        "ambiguous_evidence_scores": ambiguities,
        "raw_predictions_by_representation": predictions,
    }


def preserve_unresolved_review(row, prior):
    """Carry baseline source conflicts through a representation that loses them."""
    unresolved = bool(
        row.get("unresolved_review") or row.get("review_required")
        or prior.get("unresolved_review") or prior.get("review_required") or prior.get("opposing")
    )
    if not unresolved:
        row["unresolved_review"] = False
        return row

    # A baseline source conflict remains source conflict metadata even if the
    # current representation deduplicated the opposing pair away.
    if prior.get("opposing"):
        row["opposing"] = True
        pairs = list(row.get("opposing_pairs", ()))
        for pair in prior.get("opposing_pairs", ()):
            if pair not in pairs:
                pairs.append(pair)
        row["opposing_pairs"] = pairs
        source_votes = list(row.get("source_opposing_votes", ()))
        for vote in prior.get("source_opposing_votes", ()):
            if vote not in source_votes:
                source_votes.append(vote)
        row["source_opposing_votes"] = source_votes

    row["unresolved_review"] = True
    row["review_required"] = True
    row["final_verdict"] = REVIEW
    return row


def hybrid_case(case, method, predict, *, started, time_now, score, probe_cutoff):
    """Always cover all original passages. Selective evaluation only adds complete views."""
    shared = {}
    baseline = predict(case, "full", shared)
    views = {"full": baseline}
    remaining = EXTRA_FORWARD_BUDGET
    deferred = []
    for name in REPRESENTATIONS[1:]:
        if method == "selective_hybrid" and (not triggers(baseline) or len(case["passages"]) > remaining):
            deferred.append(name)
            continue
        view = predict(case, name, shared)
        views[name] = view
        remaining -= view["forwards"]
    final = finalize(views)
    probe = None
    # The probe only routes a candidate to review. It cannot turn an absence cue into an NEI verdict.
    item = next((item for item in baseline["evidence"] if GAP_CUE.search(item["original_full_passage"])), None)
    if (item and not final["review_required"] and baseline["prediction"] != "NEI"
            and (method != "selective_hybrid" or remaining > 0)):
        premise = item["original_full_passage"]
        hypothesis = f"The passage leaves unresolved whether this claim is true: [{case['hypothesis']}]"
        raw = score(premise, hypothesis, f"{item['id']}-adequacy")
        p = raw["probabilities"]
        flagged = p["entailment"] >= probe_cutoff and p["entailment"] > max(p["neutral"], p["contradiction"])
        probe = {"source_id": item["id"], "doc_id": item["doc_id"], "premise": premise,
                 "hypothesis": hypothesis, "flags_review": flagged, **raw}
        if flagged:
            final.update(final_verdict=REVIEW, review_required=True)
    return {
        **baseline, **final, "representations": views, "skipped_representations": deferred,
        "adequacy_probe": probe,
        "additional_forward_budget": EXTRA_FORWARD_BUDGET if method == "selective_hybrid" else None,
        "additional_forwards": sum(view["forwards"] for name, view in views.items() if name != "full") + int(probe is not None),
        "forwards": sum(row["forwards"] for row in views.values()) + int(probe is not None),
        "reuse_count": sum(row["reuse_count"] for row in views.values()), "seconds": time_now() - started,
    }


def coverage(rows):
    finalized = [row for row in rows if row["final_verdict"] != REVIEW]
    correct = sum(row["final_verdict"] == row["gold"] for row in finalized)
    return {
        "samples": len(rows), "finalized": len(finalized), "abstentions": len(rows) - len(finalized),
        "abstention_rate": (len(rows) - len(finalized)) / len(rows),
        "finalized_coverage": len(finalized) / len(rows),
        "finalized_verdict_accuracy_all_cases": correct / len(rows),
        "accuracy_among_finalized": correct / len(finalized) if finalized else None,
        "gold_nei_finalized_as_nei": sum(row["gold"] == row["final_verdict"] == "NEI" for row in rows),
        "gold_nei_sent_to_review": sum(row["gold"] == "NEI" and row["final_verdict"] == REVIEW for row in rows),
        "finalized_nei_recall_all_gold_nei": (
            sum(row["gold"] == row["final_verdict"] == "NEI" for row in rows)
            / sum(row["gold"] == "NEI" for row in rows) if any(row["gold"] == "NEI" for row in rows) else None
        ),
    }


def finalized_pairs(predictions):
    """Compare final decisions while listing review transitions separately."""
    references = {name: {row["id"]: row for row in rows} for name, rows in predictions["full"].items()}
    output = {}
    for method, datasets in predictions.items():
        output[method] = {}
        for name, rows in datasets.items():
            pairs = {"improved": [], "regressed": [], "new_reviews": [], "reviews_resolved": []}
            for row in rows:
                prior = references[name][row["id"]]
                now = row["final_verdict"]
                before = prior["final_verdict"]
                gold = row["gold"]
                if now == gold and before != gold:
                    pairs["improved"].append(row["id"])
                if now != gold and before == gold:
                    pairs["regressed"].append(row["id"])
                if now == REVIEW and before != REVIEW:
                    pairs["new_reviews"].append(row["id"])
                if before == REVIEW and now != REVIEW:
                    pairs["reviews_resolved"].append(row["id"])
            output[method][name] = pairs
    return output
