# Transfer Configuration A evaluation artifacts

The Colab exports are required before their results can be shown as verified. In the original Colab environment, mount Drive and run the cell below. It reads only the listed basenames within the three experiment directories, preserves relative paths, and writes a new ZIP under `/content`. Download the ZIP from Colab's Files panel. Keep the original ZIP and extracted files unchanged. Place the extracted files under a local working directory and provide the ZIP or its path for schema mapping and artifact verification.

```python
from pathlib import Path
import json
import re
from zipfile import ZipFile, ZIP_DEFLATED
from google.colab import drive

drive.mount("/content/drive")
root = Path("/content/drive/MyDrive/MultiAgent_FactVerification")
folders = ("run-02", "external_evaluation", "reproducibility_backup")
required = {
    "before_finetuning_validation_results.json",
    "before_finetuning_confusion_matrix.json",
    "best_validation_results.json",
    "best_validation_details.json",
    "train_results.json",
    "run_manifest.json",
    "external_model_comparison.csv",
    "three_class_model_comparison.csv",
    "pretrained_predictions.json",
    "fine_tuned_predictions.json",
    "pretrained_claim_verdicts.json",
    "fine_tuned_claim_verdicts.json",
    "dual_model_fusion_predictions.json",
    "retrieval_results_top5.json",
    "aggregation_config.json",
    "dual_model_fusion_config.json",
}
if not root.is_dir():
    raise FileNotFoundError(root)
secret = re.compile(
    r'AIza[\w-]{30,}|hf_[A-Za-z0-9]{20,}|gsk_[A-Za-z0-9]{20,}|'
    r'sk-[A-Za-z0-9_-]{20,}|-----BEGIN .*PRIVATE KEY-----|Bearer\s+[A-Za-z0-9._-]{12,}',
    re.I,
)

def contains_credentials(value):
    if isinstance(value, dict):
        return any(
            (bool(item) and re.search(
                r'(^|[_.-])(api[_-]?key|password|credential|(?:access|hf|hub)[_-]?token|secret|private[_-]?key)([_.-]|$)',
                key, re.I
            )) or contains_credentials(item)
            for key, item in value.items()
        )
    if isinstance(value, list):
        return any(map(contains_credentials, value))
    return False

selected = []
for folder in folders:
    for path in sorted((root / folder).rglob("*")):
        if path.name not in required or not path.is_file() or path.is_symlink():
            continue
        if not path.resolve().is_relative_to(root.resolve()) or path.stat().st_size > 10 * 1024**2:
            print("Skipped outside root or oversized:", path.name)
            continue
        raw = path.read_text(encoding="utf-8-sig")
        if secret.search(raw) or (path.suffix == ".json" and contains_credentials(json.loads(raw))):
            print("Skipped potential credentials:", path.name)
            continue
        selected.append(path)

missing = required - {path.name for path in selected}
print("Missing or skipped:", sorted(missing))
if not selected:
    raise FileNotFoundError("No allowlisted evaluation artifacts found.")
if sum(path.stat().st_size for path in selected) > 50 * 1024**2:
    raise ValueError("Selected files exceed 50 MiB. Check for duplicate exports before packaging.")
out = Path("/content/config-a-evaluation-artifacts.zip")
with ZipFile(out, "x", ZIP_DEFLATED) as archive:
    for path in selected:
        archive.write(path, path.relative_to(root).as_posix())
print(out, len(selected), "files")
```

Review the included files before transferring. If a file contains a credential, prepare a separately redacted copy and record which credential field was removed. Keep the original in Drive. If training epoch history or challenge predictions are in separately named JSON or CSV files, add only their exact basenames to the allowlist after confirming they contain evaluation records. For a complete comparison, supply recorded per-epoch training and validation metrics, and the 20 challenge labels and each model's predictions, if those records exist. The app cannot infer them from summary accuracy.

## Normalized import contract

After inspecting the original formats, create one `*.experiment.json` per model and condition in `results/experiments/`. Originals or copied evidence files must be under that directory, and references are relative to the manifest's directory. `app/experiments.py` defines schema version 1. The manifest records model, condition, dataset, split, sample count, retrieval, aggregation, source files, ordered labels, and available metrics. A normalized predictions CSV uses `gold_verdict` and `predicted_verdict`. Matrix rows are actual and columns predicted, in the declared label order. Use proportions rather than percentages. Record epoch metrics only for epochs with saved measurements. Retain original label mappings and subset definitions in the source files. Presence of a manifest or supporting file alone does not reproduce an experiment.

## Reference values and import status

The original Configuration A ZIP has been imported into `results/experiments/`. The [import audit](../results/experiments/import-audit.json) records the archive and source-file SHA-256 hashes, the normalized manifests, and the retrieval denominators. To reproduce the import with the same ZIP, run `python -m eval.import_colab_evaluation` in a checkout where the destination is absent. The importer refuses to overwrite existing artifacts.

Internal validation metrics were recomputed from saved confusion matrices and checked against the metric summaries and class counts. Its per-pair predictions were absent. External gold and retrieved-evidence metrics were recomputed from saved predictions and checked against both comparison CSVs. Fusion metrics came from its saved claim predictions. Retrieval used the first matching gold document among the top five and a denominator of 188 claims with annotated gold documents.

Gold evidence Macro-F1 averages SUPPORTED and REFUTED. The gold pair files have no actual NEI cases, and NEI predictions still appear in the confusion matrices and count against accuracy. The strict subset excludes documents shared with training and claims flagged as near duplicates. Residual overlap may remain. The training export records intermediate training loss and four epoch-end validation measurements for loss and accuracy. It has no training accuracy.

| Colab condition | N | Pretrained accuracy | Fine-tuned accuracy |
|---|---:|---:|---:|
| Internal validation | 260 pairs | 54.62% | 91.15% |
| External gold evidence | 338 pairs | 46.45% | 91.42% |
| Non-shared annotated document subset | 139 pairs | 41.73% | 92.81% |
| Strict gold subset | 138 pairs | 41.30% | 92.75% |
| TF-IDF retrieved evidence | 298 claims | 57.38% | 61.07% |
| Manually designed challenge | 20 cases | Unverified | Unverified |

The fine-tuned results around 91% in the internal and gold-evidence rows are pair-classification metrics on supplied evidence, not end-to-end claim-verification accuracy. The separate 100-pair binary NLI diagnostic shares 37 claim IDs with the production 90-claim SciFact development slice. These are different tasks, but the shared claims mean they are not independent claim-level validation samples.

All reference values for the imported conditions match at the reported precision. That includes fine-tuned internal and external Macro-F1 of 91.19% and 91.35%, retrieved Macro-F1 of 56.10% pretrained and 59.51% fine-tuned, and retrieved NEI recall of 65.45% pretrained and 41.82% fine-tuned. Fusion scored 58.72% accuracy, 57.76% Macro-F1, and 69.09% NEI recall. TF-IDF retrieval scored 80.32% Hit Rate@5 and 0.6476 MRR@5. The separately reported 20-case challenge values of 100% pretrained and 70% fine-tuned are an unverified historical note only: no labels, predictions, or evaluation artifact for those cases was found in the supplied archive or project results. Do not use those values as a benchmark result. The production SciFact benchmark is a different retrieval-to-verdict task than Configuration A's supplied-evidence pair experiments; however, the separate 100-pair NLI diagnostic shares 37 claim IDs with the production 90-claim development slice, so those two results are not independent claim-level validation samples.

## Separate Phase 6 and Phase 7 evidence-processing exports

The repository also contains verified, checksum-audited exports at [`results/phase6_gpu`](../results/phase6_gpu/) and [`results/phase7_gpu`](../results/phase7_gpu/). These are separate fixed-input GPU experiments using the pinned production NLI checkpoint and TRAIN cutoffs. They vary passage representation and exact evidence reuse; they do not include production retrieval and must not be combined with Configuration A or the production 90-claim SciFact development result.

Phase 6 compares full passages, lexical anchor sentences, bounded same-document context, and context with source-position reuse. Its saved classification records cover 60 reused synthetic development cases and 30 reused SciFact TRAIN evidence pairs, including weakly constructed neutral pairs. Phase 7 compares full, context, deduplicated-context, and normalized representations across those same sets plus 16 authored robustness controls. Its paired outcome records count case IDs whose verdict improved or regressed relative to full passages.

Both exports include accuracy (fraction of cases with the correct three-class verdict), macro precision/recall/F1 (unweighted averages over SUPPORTED, REFUTED, and NEI), per-class scores, NEI recall, confusion matrices (actual rows, predicted columns), false-support rate among gold non-support cases, and false-refutation rate among gold non-refute cases. Opposing-vote recall and false-conflict rate use six analyst-labeled synthetic comparable pairs and single-passage structural negatives; they are not end-to-end conflict detection metrics. GPU elapsed time, mean case time, NLI forwards, reused pairs, CUDA memory, and sampled process RSS characterize supplied-evidence scoring, not full-system latency. Phase 6's risedronate replay and controlled ablations are separate diagnostics, excluded from aggregate classification metrics.

The local loaders validate checksums, saved prediction rows, recomputed classification and paired metrics, and run records. That establishes consistency of the imported artifacts; it does not mean these phases were independently rerun for this documentation update. Neither phase is an independent validation set or a comparable production retrieval-to-verdict benchmark. Phase 8 has experimental evaluation code and configurations, but no verified scored result artifact is present in the current workspace, so no Phase 8 benchmark result or production improvement is claimed.
