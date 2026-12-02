"""Assemble the standalone Phase 8 GPU experiment from verified Phase 7 sources."""

import hashlib
from pathlib import Path
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile

from diagnostics.fact_verification.phase6.build_colab import MODEL, payload, replace_once
from diagnostics.fact_verification.phase7.build_colab import package as phase7_package

HERE = Path(__file__).resolve().parent


def enable_cpu_runner(text):
    replacements = [
        ("def run():", "def run(device_name=\"cuda\", local_only=False):"),
        ('''    if not torch.cuda.is_available():
        raise RuntimeError("Select a GPU runtime. CPU fallback is disabled.")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    device = torch.device("cuda:0")
    sync = torch.cuda.synchronize''',
         '''    use_cuda = device_name == "cuda"
    if use_cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    if use_cuda:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    device = torch.device("cuda:0" if use_cuda else "cpu")
    sync = torch.cuda.synchronize if use_cuda else (lambda: None)'''),
        ("allow_patterns=list(config[\"model_files_sha256\"]))", "allow_patterns=list(config[\"model_files_sha256\"]), local_files_only=local_only)"),
        ("        torch.cuda.reset_peak_memory_stats()", "        if use_cuda:\n            torch.cuda.reset_peak_memory_stats()"),
        ('''            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(),''',
         '''            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated() if use_cuda else None,
            "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved() if use_cuda else None,'''),
        ('''        "environment": {"device": torch.cuda.get_device_name(), "device_total_bytes": torch.cuda.get_device_properties(0).total_memory,
                        "cuda": torch.version.cuda, "precision": config["precision"],''',
         '''        "environment": {"device": torch.cuda.get_device_name() if use_cuda else "cpu",
                        "device_total_bytes": torch.cuda.get_device_properties(0).total_memory if use_cuda else None,
                        "cuda": torch.version.cuda if use_cuda else None, "precision": config["precision"],'''),
        ('''    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("phase8_gpu_results.json"))''',
         '''    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--local-only", action="store_true", help="Use only the already cached pinned checkpoint.")
    parser.add_argument("--output", type=Path, default=Path("phase8_results.json"))'''),
        ("        result = run()", "        result = run(args.device, args.local_only)"),
    ]
    for old, new in replacements:
        text = replace_once(text, old, new)
    return text


def derive_runner(text):
    replacements = [
        ("from comparison import",
         "from hybrid import HYBRIDS, coverage, decide_with_safeguards, finalize, finalized_pairs, hybrid_case, preserve_unresolved_review\nfrom comparison import"),
        ('METHODS = ("full", "context", "context_dedup", "normalized_full", "normalized_context_dedup")',
         'METHODS = ("full", "normalized_full", "normalized_context_dedup", *HYBRIDS)'),
        ('    r_passages = ', '    datasets["phase8_controls"] = robustness_inputs(read, "data/phase8_controls.json")\n    r_passages = '),
        ('    def predict(case, method):',
         '    def predict(case, method, shared=None):\n'
         '        if method in HYBRIDS:\n'
         '            return hybrid_case(case, method, predict, started=perf_counter(), time_now=perf_counter,\n'
         '                               score=lambda p, h, k: {"pair_tokens": tokens(p, h), **score(p, h, k)},\n'
         '                               probe_cutoff=settings.refute_threshold)'),
        ('        evidence, cache, refs = [], {}, {}',
         '        evidence, cache, refs = [], ({} if shared is None else shared), {}\n'
         '        forward_start = len(cache)'),
        ('identity = text if full_method or dedup else key',
         'identity = (text, hypothesis) if shared is not None or full_method or dedup else key'),
        ('"reused": reused, **cache[identity]', '"reused": reused, "threshold_vote": vote(cache[identity]["probabilities"]), **cache[identity]'),
        ('        pairs = []\n        for a in evidence:\n            for b in evidence:\n                if (',
         '        raw_prediction, prediction, safeguards = decide_with_safeguards(\n'
         '            case["hypothesis"], evidence, decide_verdict, settings)\n'
         '        pairs = []\n        for a in evidence:\n            for b in evidence:\n                if ('),
        ('if (a["id"] == b["id"] or vote(a["probabilities"]) != "SUPPORTED"',
         'if (not a["verdict_eligible"] or not b["verdict_eligible"] or a["id"] == b["id"]\n'
         '                        or vote(a["probabilities"]) != "SUPPORTED"'),
        ('"prediction": decide_verdict({row["id"]: row["probabilities"] for row in evidence}, settings),',
         '"prediction": prediction, "raw_prediction_all_evidence": raw_prediction, **safeguards,'),
        ('        return {\n            **{key: value for key, value in case.items() if key != "passages"},',
         '        row = {\n            **{key: value for key, value in case.items() if key != "passages"},'),
        ('"opposing_pairs": pairs, "forwards": len(cache),\n            "reuse_count": len(evidence) - len(cache),',
         '"opposing_pairs": pairs, "forwards": len(cache) - forward_start,\n'
         '            "reuse_count": len(evidence) - (len(cache) - forward_start),'),
        ('    predictions, metrics, performance, regression = {}, {}, {}, {}',
         '        return {**row, **finalize({method: row})}\n\n'
         '    predictions, metrics, performance, regression = {}, {}, {}, {}'),
        ('metrics[method] = {name: evaluate(rows) for name, rows in runs.items()}',
         'metrics[method] = {name: {**evaluate(rows), "finalization": coverage(rows)} for name, rows in runs.items()}'),
        ('    original = r["citation_hypothesis"]',
         '''    tracked = {"R13", "R06", "64:15", "34:11", "2:0"}
    diagnostic_cases = {
        method: [row for rows in datasets.values() for row in rows if row["id"] in tracked]
        for method, datasets in predictions.items()
    }
    original = r["citation_hypothesis"]'''),
        ('row["unresolved_review"] = bool(regression["full"]["opposing"] or row["opposing"])',
         'preserve_unresolved_review(row, regression["full"])'),
        ('"predictions": predictions, "paired": paired, "metrics": metrics,',
         '"predictions": predictions, "paired": paired, "finalized_paired": finalized_pairs(predictions),\n'
         '        "metrics": metrics, "diagnostic_cases": diagnostic_cases,'),
        ('default=Path("phase7_gpu_results.json")', 'default=Path("phase8_gpu_results.json")'),
    ]
    for old, new in replacements:
        text = replace_once(text, old, new)
    return text.encode()


def package(snapshot, output):
    with tempfile.TemporaryDirectory() as temp:
        base = Path(temp) / "base.zip"
        phase7_package(snapshot, base)
        with ZipFile(base) as archive:
            files = {name: archive.read(name) for name in archive.namelist() if name != "manifest.json"}
    files["run_evaluation.py"] = enable_cpu_runner(
        derive_runner(files["run_evaluation.py"].decode("utf-8-sig")).decode("utf-8" )
    ).encode()
    files["comparison.py"] = (
        files["comparison.py"].decode("utf-8-sig").replace('def robustness_inputs(read):',
                                                         'def robustness_inputs(read, filename="data/robustness.json"):')
        .replace('read("data/robustness.json")', 'read(filename)')
        .replace('from normalization import normalize',
                 'from normalization import normalize\nfrom hybrid import preserve_unresolved_review')
        .replace('row["unresolved_review"] = bool(prior["opposing"] or row["opposing"])',
                 'preserve_unresolved_review(row, prior)')
    ).encode()
    verify = files["verify_package.py"].decode("utf-8-sig")
    verify = replace_once(verify, '    "normalization.py",', '    "hybrid.py", "COLAB.md", "data/phase8_controls.json", "normalization.py",')
    verify = replace_once(verify, '    from normalization import normalize',
                          '    from hybrid import coverage\n    from normalization import normalize')
    verify = replace_once(verify, '    cases = robustness_inputs(read)',
                          '''    controls = robustness_inputs(read, "data/phase8_controls.json")
    if (len(controls) != len({row["id"] for row in controls}) or len(controls) != 12
            or not all(row["rationale"] and row["passages"] for row in controls)):
        raise ValueError("Invalid Phase 8 controls.")
    cases = robustness_inputs(read)''')
    files["verify_package.py"] = verify.replace("All 18 payload hashes", "All 21 payload hashes").encode()
    files["hybrid.py"] = (HERE / "hybrid.py").read_bytes()
    files["data/phase8_controls.json"] = (HERE / "controls.json").read_bytes()
    for name in ("README.md", "COLAB.md"):
        files[name] = (HERE / name).read_bytes()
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
    parser.add_argument("--output", type=Path, default=HERE / "phase8_colab_evaluation_safety_audit.zip")
    parser.add_argument("--snapshots", type=Path, default=Path.home() / ".cache/huggingface/hub" /
                        f"models--{MODEL.replace('/', '--')}/snapshots")
    args = parser.parse_args()
    package(args.snapshots, args.output)
