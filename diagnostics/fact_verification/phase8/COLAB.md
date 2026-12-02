# Run Phase 8 on Colab

Upload phase8_colab_evaluation_safety_audit.zip to the root of My Drive and select a CPU runtime for a fresh CPU evaluation. The pinned checkpoint must already be present in the Hugging Face cache; the `--local-only` run below will not download it. Run this Python cell.

```python
from google.colab import drive
drive.mount("/content/drive")
```

Then run this Bash cell to extract to a fresh directory and verify the package and CPU mode.

```bash
%%bash
set -euo pipefail
python - <<'PY'
from pathlib import Path, PurePosixPath
from zipfile import ZipFile
root = Path("/content/phase8_colab_safety_audit")
with ZipFile("/content/drive/MyDrive/phase8_colab_evaluation_safety_audit.zip") as archive:
    names = archive.namelist()
    assert len(names) == len(set(names)) == 22 and archive.testzip() is None
    assert all(not PurePosixPath(n).is_absolute() and ".." not in PurePosixPath(n).parts
               and chr(92) not in n and ":" not in n and not n.endswith("/") for n in names)
    root.mkdir()
    for name in names:
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(archive.read(name))
PY
cd /content/phase8_colab_safety_audit
python verify_package.py
python -m pip install -r requirements.txt
python -c 'import torch; print(torch.__version__, "CUDA available:", torch.cuda.is_available())'
python run_evaluation.py --check-only --device cpu
```

Execute inference and save the original JSON, log and checksums to a new Drive folder.

```bash
%%bash
set -euo pipefail
cd /content/phase8_colab_safety_audit
base=/content/drive/MyDrive/phase8_cpu_results
mkdir -p "$base"
out="$base/$(date -u +%Y%m%dT%H%M%SZ)"
mkdir "$out"
python -u run_evaluation.py --device cpu --local-only --output "$out/phase8_cpu_results.json" 2>&1 | tee "$out/run.log"
(cd "$out" && sha256sum phase8_cpu_results.json run.log > SHA256SUMS)
```
