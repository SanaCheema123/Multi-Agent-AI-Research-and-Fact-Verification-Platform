# Configuration A — exploratory weak-neutral Colab run

This package preserves the Phase 4 prepared training and validation pairs. Configuration B awaits genuine reviews and is outside this package. Do not run the training cell until training is approved.

## Preflight cells

**1. Select hardware.** In Colab choose **Runtime → Change runtime type → T4 GPU**. Open a fresh notebook and upload `configuration_a_colab.zip` to `/content/`.

**2. Mount Drive.**

```python
from google.colab import drive
drive.mount("/content/drive")
```

**3. Extract into a new directory and verify every packaged file.**

```python
import hashlib, json, zipfile
from pathlib import Path

root = Path("/content/scifact_phase5a")
root.mkdir(exist_ok=False)
with zipfile.ZipFile("/content/configuration_a_colab.zip") as archive:
    assert all(not Path(n).is_absolute() and ".." not in Path(n).parts for n in archive.namelist())
    archive.extractall(root)
package = json.loads((root / "package_manifest.json").read_text())
for name, expected in package["files"].items():
    assert hashlib.sha256((root / name).read_bytes()).hexdigest() == expected, name
print("Package hashes verified")
```

**4. Install trainer dependencies in Colab only.** Keep the runtime's CUDA PyTorch. Restart the runtime if Colab requests it. Re-run the Drive mount after restarting.

```python
%pip install 'transformers==5.24.0' 'accelerate>=1.1,<2' sentencepiece scikit-learn
```

**5. Check the GPU and environment.**

```python
import torch
from importlib.metadata import version
assert torch.cuda.is_available(), "Select a GPU runtime first."
print(torch.cuda.get_device_name(0))
print("GPU GiB:", round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1))
for name in ["torch", "transformers", "accelerate", "scikit-learn"]:
    print(name, version(name))
```

**6. Validate data and configuration.** This command does not load weights or train.

```python
!python /content/scifact_phase5a/train_colab.py
```

Expected: **999 train, 260 validation pairs**. Original provenance manifest also references the Phase 4 review queue, which is outside this training package.

## Training cells — run only after approval

**7. Start one GPU run.** Use a new Drive output directory. The download switch allows fetching only the pinned checkpoint through the trainer's model load. Omit that switch if the exact revision is already cached in Colab.

```python
!python /content/scifact_phase5a/train_colab.py --start-training --allow-downloads --output /content/drive/MyDrive/scifact-phase5a/run-01
```

**8. Monitor metrics.** The training cell prints step loss and epoch validation metrics. Inspect the latest completed checkpoint after stopping or completing the run.

```python
import json
from pathlib import Path

run = Path("/content/drive/MyDrive/scifact-phase5a/run-01")
states = sorted(run.glob("checkpoint-*/trainer_state.json"),
                key=lambda p: int(p.parent.name.split("-")[-1]))
if states:
    print(json.loads(states[-1].read_text())["log_history"][-8:])
```

**9. Verify best-model export.** Successful completion saves `best-model/` on Drive, selected by internal validation Macro-F1. Verify `best_validation_details.json` also exists before interpreting the best score.

```python
assert (run / "best-model" / "config.json").is_file()
assert (run / "best_validation_details.json").is_file()
```

**10. Resume only after a completed epoch checkpoint.** Use the same Drive directory, dataset, config and package versions as the original run. The trainer checks optimizer, scheduler, and trainer state. If the first checkpoint never completed, start in a new output directory.

```python
!python /content/scifact_phase5a/train_colab.py --start-training --allow-downloads --resume --output /content/drive/MyDrive/scifact-phase5a/run-01
```

**11. Export the selected model and metrics.** Keep full training states in Drive if future resume is needed.

```python
import shutil, tempfile
from pathlib import Path
with tempfile.TemporaryDirectory() as temp:
    export = Path(temp)
    shutil.copytree(run / "best-model", export / "best-model")
    for path in run.glob("*.json"):
        shutil.copy2(path, export)
    shutil.make_archive(str(run / "model_and_metrics"), "zip", export)
```

The internal validation neutral class uses weak unrelated evidence. This pilot cannot establish performance on genuinely relevant but insufficient evidence.
