# Phase 4 training and evaluation protocol

Training is pending approval. The local script defaults to preflight and loads neither model weights nor a trainer on that path.

## Data and scientific limits

- Training and checkpoint selection use only the source TRAIN split. Character TF-IDF neighbors at cosine 0.85 or above are grouped before the five-fold split. This is lexical screening. Semantic duplicate adjudication is still pending.
- Gold support and refutation preserve the entire annotated sentence set. A synthetic weak neutral is drawn only for a claim without annotated evidence, from a distinct document outside the entire TRAIN gold-document pool, with zero retained lexical token overlap. This reduces obvious contamination, but does not prove neutrality. The validation weak-neutral class uses the same low-overlap construction and can reward a topic shortcut.
- The unlabeled review queue includes lexically retrieved hard candidates and subsets of multi-sentence evidence. They are hypotheses for review. Reviewers should mark support, contradiction or insufficient evidence using claim scope, full evidence, and any annotation omissions they can identify. Do not load the queue into training or checkpoint selection.
- Internal splits share some source documents. Previously inspected SciFact DEV has exact and lexical overlap with original TRAIN. Report those results separately, with an overlap-sensitive breakdown. Public TEST has no gold labels. Existing 60-case development data and 120 pending-review cases are excluded from fitting.

## Checkpoint and GPU

Primary candidate is the existing NLI-trained DeBERTa-v3-base snapshot, so before/after improvement can be attributed to scientific fine-tuning without an architecture change. Use revision `6f5cf0a2b59cabb106aca4c287eed12e357e90eb`. The native classifier IDs are entailment 0, neutral 1 and contradiction 2.

DeBERTa-v3-small is a later CPU deployment option. The vanilla small checkpoint lacks a trained three-way NLI head. A fair small-model experiment needs its own three-class NLI initialization and before/after baseline, or must explicitly label a newly initialized head as such. Microsoft reports 86M versus 44M backbone parameters; both model cards list about 98M embedding parameters.

Use a Colab GPU runtime. The planned T4 configuration uses FP16, dynamic padding, batch 2, accumulation 8, checkpointed activations, max length 448 and AdamW. The effective single-device batch is 16. The training config uses seed 42, learning rate 2e-5, weight decay .01, linear scheduling with 10% warmup, up to four epochs and patience two on internal validation Macro-F1. Use ordinary cross-entropy in the first run so weighting and domain adaptation are not confounded. Inspect class recall before testing reweighting.

Before an approved run, plan for approximately 3–4 GB for two full-state checkpoints plus exported weights, and reserve at least 8 GB for checkpoints, model cache and headroom. These are planning estimates. CUDA peak VRAM is unmeasured and needs a short pilot. Colab T4 fit is expected with the configured microbatch and checkpointed activations, subject to runtime package/device behavior. Windows is for preparation and CPU inference, not this training configuration.

## Colab instructions after approval

Copy the Phase 4 directory to a Colab workspace. Mount Drive and choose a private output directory per run. Keep the runtime's CUDA-enabled PyTorch and record the package versions.

```python
from google.colab import drive
drive.mount("/content/drive")
```

```bash
python -m pip install 'transformers==5.24.0' accelerate sentencepiece scikit-learn
python /content/phase4/train_colab.py
python /content/phase4/train_colab.py --start-training --allow-downloads --output /content/drive/MyDrive/scifact-phase4/run-01
```

The last command is for the approved run. To avoid network use on Colab, prepopulate the Hugging Face cache with the pinned snapshot and omit `--allow-downloads`. Recover a disconnected run using the original command plus `--resume`, the same dependency versions, data and config. Full optimizer/scheduler state is saved at epoch checkpoints. If interruption happens before the first complete checkpoint, start in a new directory. Checkpoint export, history and metrics stay on Drive.

## Comparison after training

1. Original pretrained model and selected candidate before fine-tuning are the same checkpoint in this controlled experiment. Evaluate top-class argmax at the same tokenizer cap and identical evidence for both before and after. Record the current production threshold/aggregation policy as a separate comparator. A later architecture alternative must have its own initialization baseline.
2. Report **gold-evidence NLI** separately by passage, including label order, confusion matrix and choice of binary or three-class scoring. Do not compare forced binary directly with three-class output.
3. For **retrieval-to-verdict**, freeze identical retrieved evidence/chunk order for all models. Compare the current scoring/aggregation procedure and the fine-tuned scorer with the same policy first. Keep the saved historical SciFact metrics intact.
4. **Diagnostic challenge** results are development stress tests. Do not use the saved SciFact DEV or the fresh human-review candidates for tuning. If a decision policy later needs calibration, derive a separate grouped calibration subset from TRAIN or collect a new, independent development set.
5. **Independent validation** requires genuine blind reviews and adjudication under Phase 3's protocol. Freeze checkpoint and policy before any scoring. Report coverage, false definitive verdicts, per-class precision/recall/F1, Macro-F1, confusion matrix, and subgroup and overlap-sensitive results. Label the current three-class internal scores as weak-neutral development estimates.

References: [Microsoft DeBERTa-v3 base model card](https://huggingface.co/microsoft/deberta-v3-base), [Microsoft DeBERTa-v3 small model card](https://huggingface.co/microsoft/deberta-v3-small), [Transformers Trainer documentation](https://huggingface.co/docs/transformers/main_classes/trainer).
