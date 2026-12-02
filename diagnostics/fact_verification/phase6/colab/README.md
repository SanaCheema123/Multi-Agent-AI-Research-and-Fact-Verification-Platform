# Phase 6 Colab GPU evaluation

This package runs an offline scientific comparison on frozen inputs. The only network use is dependency installation and downloading the pinned public checkpoint. It needs no Gemini key, full SciFact corpus, retrieval index, app, Colab training artifacts, or fine-tuned checkpoint. The ZIP contains no weights. The pinned snapshot download includes about 370 MB of weights plus tokenizer assets, which are checked against the production cache hashes.

## Colab execution

1. Upload `phase6_colab_evaluation.zip` to the root of Google Drive (My Drive). In Colab, use **Runtime → Change runtime type → GPU**. Run this Python cell.

   ```python
   from google.colab import drive
   drive.mount("/content/drive")
   ```

2. Run this Bash cell to check CRC and paths, then extract to a fresh directory. The command fails if the destination already exists.

   ```bash
   %%bash
   set -euo pipefail
   python - <<'PY'
   from pathlib import Path, PurePosixPath
   from zipfile import ZipFile

   archive = Path("/content/drive/MyDrive/phase6_colab_evaluation.zip")
   destination = Path("/content/phase6_colab")
   with ZipFile(archive) as z:
       names = z.namelist()
       assert len(names) == len(set(names)) == 16
       assert all(not PurePosixPath(n).is_absolute()
                  and ".." not in PurePosixPath(n).parts and "\\" not in n
                  and ":" not in n and not n.endswith("/") for n in names)
       assert z.testzip() is None
       destination.mkdir()
       for name in names:
           path = destination / name
           path.parent.mkdir(parents=True, exist_ok=True)
           path.write_bytes(z.read(name))
   PY
   cd /content/phase6_colab
   python verify_package.py
   ```

3. Install the pinned text dependencies and verify CUDA in the existing PyTorch runtime.

   ```bash
   %%bash
   set -euo pipefail
   cd /content/phase6_colab
   python -m pip install -r requirements.txt
   nvidia-smi
   python -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))'
   python run_evaluation.py --check-only
   ```

4. Run real inference and save the result and its checksum to a fresh Google Drive folder.

   ```bash
   %%bash
   set -euo pipefail
   cd /content/phase6_colab
   run=/content/drive/MyDrive/phase6_results/$(date -u +%Y%m%dT%H%M%SZ)
   mkdir -p /content/drive/MyDrive/phase6_results
   mkdir "$run"
   python -u run_evaluation.py --output "$run/phase6_gpu_results.json" 2>&1 | tee "$run/run.log"
   (cd "$run" && sha256sum phase6_gpu_results.json run.log > SHA256SUMS)
   ```

## What to compare

| Method | Evidence and reuse |
|---|---|
| `full` | Original cached passage strings and production exact-text reuse within each claim |
| `sentence` | One verbatim lexical anchor for each input passage, scored separately |
| `context` | Anchor and bounded, verbatim same-document sentences, scored separately per input passage |
| `context_dedup` | Same assembled inputs as context, with reuse by document ID and ordered original sentence indices |

The scorer uses FP32, one pair at a time, evidence first and hypothesis second, with premise-only right truncation at the production cap when necessary. It retains the production TRAIN cutoffs (0.4 support, 0.9 refute). TF32 is disabled. GPU kernels, drivers, and Torch versions can still cause numerical differences. The score replay reports actual values, rounded historical reference values, deltas, and a predeclared absolute tolerance of 0.001. It independently records whether the two full passages cast reversed threshold votes. A mismatch is an experimental result.

Evidence assembly selects whole source sentences with lexical overlap and preserves source indices. It does not infer clinical scope. Scope diagnostics distinguish shared source anchors and grounded differences when analyst metadata exists, leaving other pairs unknown. They leave scores and aggregate verdicts intact. Conflict metrics count same-claim opposing votes, not the entire web application's pair-scoring and review workflow. The six analyst-labeled synthetic comparable pairs are reference positives. Single-passage synthetic cases serve only as structural negatives for opposing votes. Unlabeled multi-passage cases and TRAIN pairs are excluded from the conflict denominator.

## Data and result interpretation

- `data/challenge.json` contains the 60 reused synthetic development cases. Each evidence string is treated as one atomic input in this comparison, matching the existing Phase 6 design. It supplies no document context to the assembler.
- `data/source_train.json` contains the first ten rows per class in original file order from Configuration A's prepared internal validation file drawn from SciFact TRAIN. These are reused gold-pair development samples. Neutral pairs are weak synthetic negatives. The source document subset preserves all needed sentence text, titles and original positions.
- `data/risedronate.json` contains the exact extracted claim, cited sentence, full texts and provenance for the two recorded chunks, and the reported rounded scores. This is a separate diagnostic, excluded from both aggregate metrics.
- `phase6_gpu_results.json` contains raw logits and probabilities, per-case verdicts and provenance, token counts, forward and reuse counts, per-dataset classification and conflict metrics, the replay and controlled ablations, and performance and environment metadata. Classification metrics use the raw aggregate three-class verdict. Review flags are separate.
- The runner synchronizes CUDA before recording elapsed case time, warms up each method, and reports sampled process RSS and available host RAM plus PyTorch CUDA allocation and reservation peaks. CUDA allocator reservations can persist across methods. This is a within-session GPU comparison using fixed supplied evidence. It neither measures full pipeline latency nor establishes a speedup over Windows CPU.
- The original held-out 90-case benchmark is excluded. No tuning, training, independent validation, Configuration B work, or production integration occurs.
