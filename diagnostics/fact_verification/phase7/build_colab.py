"""Build the isolated Phase 7 Colab package from the frozen Phase 6 input contract."""

import hashlib
from pathlib import Path
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile

from diagnostics.fact_verification.phase6.build_colab import MODEL, build, payload, replace_once

HERE = Path(__file__).resolve().parent
ADDITIONS = ("normalization.py", "comparison.py", "data/robustness.json")


def derive_runner(text):
    patches = [
        ("from assembly import", "from comparison import paired_results, robustness_inputs, scored_input\nfrom assembly import"),
        ('METHODS = ("full", "sentence", "context", "context_dedup")',
         'METHODS = ("full", "context", "context_dedup", "normalized_full", "normalized_context_dedup")'),
        ('    r_passages = ', '    datasets["authored_robustness"] = robustness_inputs(read)\n    r_passages = '),
        ('        hypothesis = case["hypothesis"]',
         '        original_hypothesis = case["hypothesis"]\n'
         '        hypothesis, hypothesis_edits = scored_input(original_hypothesis, method)\n'
         '        full_method = method in ("full", "normalized_full")\n'
         '        dedup = method in ("context_dedup", "normalized_context_dedup")'),
        ('context=method in ("context", "context_dedup"), radius=config["scope_radius"],',
         'context=True, radius=config["scope_radius"],'),
        ('if method != "full" else None', 'if not full_method else None'),
        ('            text = selection.text if selection else full', '''
            original_input = selection.text if selection else full
            text, evidence_edits = scored_input(original_input, method)
            if selection and tokens(text, hypothesis) > cap:
                # Keep the candidate and provenance observable. Fall back to the original passage.
                attempted = {"premise": text, "transformations": evidence_edits,
                             "sentence_indices": [item.index for item in selection.sentences]}
                selection = refs[key] = None
                original_input = full
                text, evidence_edits = scored_input(full, method)
            else:
                attempted = None'''.lstrip("\n")),
        ('identity = text if method == "full" else selection.sentences if method == "context_dedup" else key',
         'identity = text if full_method or dedup else key'),
        ('"anchor": selection.anchor.index if selection else None, "premise": text,',
         '"anchor": selection.anchor.index if selection else None, "premise": text,\n'
         '                             "original_full_passage": full, "original_scored_input": original_input,\n'
         '                             "transformations": evidence_edits, "over_cap_assembly": attempted,'),
        ('            "evidence": evidence, "opposing":', 
         '            "scored_hypothesis": hypothesis, "hypothesis_transformations": hypothesis_edits,\n'
         '            "evidence": evidence, "opposing":'),
        ('all_rows = [*runs["synthetic_development"], *runs["source_train_pairs"], regression[method]]',
         'all_rows = [row for group in runs.values() for row in group] + [regression[method]]'),
        ('    original = r["citation_hypothesis"]',
         '    paired = paired_results(predictions)\n'
         '    for row in regression.values():\n'
         '        row["unresolved_review"] = bool(regression["full"]["opposing"] or row["opposing"])\n'
         '    original = r["citation_hypothesis"]'),
        ('"predictions": predictions, "metrics": metrics,', '"predictions": predictions, "paired": paired, "metrics": metrics,'),
        ('default=Path("phase6_gpu_results.json")', 'default=Path("phase7_gpu_results.json")'),
    ]
    for old, new in patches:
        text = replace_once(text, old, new)
    return text.encode()


def package(snapshot, output):
    with tempfile.TemporaryDirectory() as temp:
        base = Path(temp) / "base.zip"
        build(snapshot, base)
        with ZipFile(base) as archive:
            files = {name: archive.read(name) for name in archive.namelist() if name != "manifest.json"}
    files["run_evaluation.py"] = derive_runner(files["run_evaluation.py"].decode("utf-8-sig"))
    files["verify_package.py"] = replace_once(
        files["verify_package.py"].decode("utf-8-sig"), '    "assembly.py", "scope.py",',
        '    "normalization.py", "comparison.py", "data/robustness.json", "assembly.py", "scope.py",'
    ).replace(
        '    from assembly import assemble',
        '''    from normalization import normalize
    from comparison import robustness_inputs
    cases = robustness_inputs(read)
    if (len(cases) != len({row["id"] for row in cases}) or len(cases) != 16
            or any(not row["rationale"] or not row["passages"]
                   or row["gold"] not in ("SUPPORTED", "REFUTED", "NEI") for row in cases)):
        raise ValueError("Unexpected robustness controls.")
    if normalize("0.005 g/day").text != "5 mg/day":
        raise ValueError("Normalization smoke failed.")
    from assembly import assemble'''
    ).replace("All 15 payload hashes", "All 18 payload hashes").encode()
    files["README.md"] = (HERE / "COLAB.md").read_bytes()
    for name in ADDITIONS:
        files[name] = (HERE / Path(name).name).read_bytes()
    files["manifest.json"] = payload({"schema_version": 1, "files": {
        name: {"bytes": len(blob), "sha256": hashlib.sha256(blob).hexdigest()}
        for name, blob in sorted(files.items())
    }})
    with ZipFile(output, "x", ZIP_DEFLATED) as archive:
        for name, blob in sorted(files.items()):
            archive.writestr(name, blob)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "phase7_colab_evaluation.zip")
    parser.add_argument("--snapshots", type=Path, default=Path.home() / ".cache/huggingface/hub" /
                        f"models--{MODEL.replace('/', '--')}/snapshots")
    args = parser.parse_args()
    package(args.snapshots, args.output)
