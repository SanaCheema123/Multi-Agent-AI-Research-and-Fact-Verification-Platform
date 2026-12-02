# Phase 7 GPU comparison

This package runs five offline evidence-processing and normalization methods. It downloads only the pinned production DeBERTa model and installs the pinned text dependencies. It uses the existing CUDA-enabled Colab PyTorch build. No credentials, training, held-out benchmark or production integration are involved.

Upload phase7_colab_evaluation.zip to My Drive. Select a GPU runtime (Tesla T4 is suitable). Run this Python cell.

```python
from google.colab import drive
drive.mount("/content/drive")
```

Extract and verify the package in a fresh directory.

```bash
%%bash
set -euo pipefail
python - <<'PY'
from pathlib import Path, PurePosixPath
from zipfile import ZipFile
base = Path("/content/phase7_colab")
with ZipFile("/content/drive/MyDrive/phase7_colab_evaluation.zip") as z:
    names = z.namelist()
    assert len(names) == len(set(names)) == 19 and z.testzip() is None
    assert all(not PurePosixPath(n).is_absolute() and ".." not in PurePosixPath(n).parts
               and chr(92) not in n and ":" not in n and not n.endswith("/") for n in names)
    base.mkdir()
    for n in names:
        target = base / n
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(z.read(n))
PY
cd /content/phase7_colab
python verify_package.py
python -m pip install -r requirements.txt
nvidia-smi
python -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))'
python run_evaluation.py --check-only
```

Run inference and save the JSON, execution log and checksums directly to Drive.

```bash
%%bash
set -euo pipefail
cd /content/phase7_colab
out=/content/drive/MyDrive/phase7_results/$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p /content/drive/MyDrive/phase7_results
mkdir "$out"
python -u run_evaluation.py --output "$out/phase7_gpu_results.json" 2>&1 | tee "$out/run.log"
(cd "$out" && sha256sum phase7_gpu_results.json run.log > SHA256SUMS)
```

A is full passage, B is bounded context, C is bounded context with exact scored-input reuse, D is normalized full passage, and E is normalized bounded context with exact scored-input reuse. Each method keeps all original passage records. Reuse shares scores for identical final premises within a claim and retains provenance for every input. The original full passages and lexical selection are auditable in the normalized rows; edits carry before/after strings and sequential offsets. Raw baseline and method opposing votes are retained, and the union is marked for review. Metrics use raw model predictions before review. Explicit scope metadata is limited to analyst probes; unknown scope remains unknown.

Datasets are reported separately: 60 reused synthetic vignettes, 30 reused SciFact TRAIN pairs (including 10 weak-neutral rows), 16 author-constructed controls with rationale, and the separate risedronate diagnostic including the 21 original ablations. No dataset supplies independent validation. Synthetic single-passages are structural negatives for opposing votes, and the genuine and false conflict controls have explicit reference flags. The output contains paired improvements and regressions, remaining errors with transformations, and cases where narrowing lost baseline opposing votes.

This is a single-session GPU supplied-evidence benchmark. Host RSS and CUDA allocated/reserved memory are measured separately. Compare methods on the same device and treat small time differences cautiously. Windows CPU measurements and full website latency are separate.
