# Model evaluation

SciFact provides scientific claims, annotated evidence sentence sets and an abstract corpus. The public test split has no gold labels. The production retrieval-to-verdict benchmark uses a held-out development slice, balanced at 30 claims per verdict: 56/90 accuracy (62.22%), Macro-F1 0.6215, retrieval hits 56/60, and NEI recall 53.33%. Its 95% Wilson accuracy interval is approximately 51.90% to 71.54%. It uses BGE-M3, FAISS, MiniLM, pretrained DeBERTa and frozen TRAIN cutoffs. Its prediction CSV verifies the reported accuracy. This is a development-slice result, not official SciFact test-set performance, and it evaluates claim verdicts rather than research-question answerability.

The separate 100-pair NLI diagnostic evaluates binary SUPPORT/CONTRADICT predictions on supplied gold evidence pairs; its 86% figure is forced binary-argmax accuracy, not three-class or end-to-end accuracy. It shares 37 claim IDs with the 90-claim development slice. The evaluation tasks differ, but this overlap means they are not independent claim-level validation samples.

## Configuration A

The historical Colab run started from the pretrained NLI checkpoint. It grouped lexical neighbors within TRAIN before splitting, preserved annotated sentence sets, and constructed weak neutral examples from unrelated documents. The run manifest records seed 42, a maximum length of 448, microbatch two with eight-step accumulation and learning rate 2e-5. The trainer selects by validation Macro-F1. The export records four validation epochs, with the best Macro-F1 at epoch three. Batch 5 performed no training.

| Condition | Samples | Pretrained accuracy / Macro-F1 | Fine-tuned accuracy / Macro-F1 |
|---|---:|---:|---:|
| Internal validation | 260 pairs | 54.62% / 56.96% | 91.15% / 91.19% |
| External gold evidence | 338 pairs | 46.45% / 63.31% | 91.42% / 91.35% |
| Non-shared document gold subset | 139 pairs | 41.73% / 59.18% | 92.81% / 92.87% |
| Strict gold subset | 138 pairs | 41.30% / 58.77% | 92.75% / 92.77% |
| TF-IDF retrieved evidence | 298 claims | 57.38% / 56.10% | 61.07% / 59.51% |

The fine-tuned results around 91% above are supplied-evidence pair-classification metrics, not end-to-end claim-verification accuracy.

Internal metrics were derived from recorded matrices and checked against saved summaries. Other classification metrics came from saved predictions. The gold-pair Macro-F1 averages support and refutation. Gold evidence-pair metrics evaluate NLI on supplied pairs; internal weak-label metrics evaluate that experiment's constructed pairs. Neither is end-to-end claim accuracy or research-question answerability. Retrieved metrics score all three classes after TF-IDF retrieval and claim aggregation. TF-IDF Hit Rate@5 was 80.32% and MRR@5 was 0.6476, measured among 188 annotated claims. Fusion achieved 58.72% accuracy, 57.76% Macro-F1, and 69.09% NEI recall. These are historical experimental results and do not indicate that Phase 2 improved accuracy.

Fine-tuning reduced retrieved NEI recall from 65.45% to 41.82%. Among gold NEI claims, false support rose from 24 to 39 and false refutation from 14 to 25. Production keeps pretrained DeBERTa on this evidence. Weak neutral construction and residual overlap may affect generalization. The strict subset screens known overlaps. Internal predictions, training accuracy and the separate 20-case challenge are unavailable in the export.

## Phase 6 and Phase 7 evidence-processing experiments

Phase 6 and Phase 7 are separate GPU experiments on fixed, supplied evidence. They replay the pinned production DeBERTa checkpoint and frozen TRAIN cutoffs while changing how each supplied passage is represented or reused. They do not run the production retrieval-to-verdict pipeline and are not comparable to its balanced 90-claim SciFact development evaluation above.

The verified Phase 6 export is [`phase6_gpu_results.json`](../results/phase6_gpu/phase6_gpu_results.json), with its run log, checksum list, and import manifest in the same directory. It compares `full` (original passage), `sentence` (a verbatim lexical anchor), `context` (anchor plus bounded same-document sentences), and `context_dedup` (context with exact source-position reuse). Its classification datasets are 60 reused synthetic development cases and 30 reused SciFact TRAIN evidence pairs; the TRAIN neutral examples are weakly constructed. The saved metrics include three-class accuracy, macro precision/recall/F1, per-class scores, NEI recall, a confusion matrix, false-support rate among gold non-support cases, and false-refutation rate among gold non-refute cases. Opposing-vote recall and false-conflict rate use six analyst-labeled synthetic comparable pairs and single-passage structural negatives; they do not measure the full application's conflict-review workflow. Per-case time, NLI forwards, reuse counts, CUDA memory, and sampled process RSS describe this GPU scoring run, not end-to-end latency. A separate risedronate replay and controlled ablations are diagnostics, not part of the aggregate dataset metrics.

The verified Phase 7 export is [`phase7_gpu_results.json`](../results/phase7_gpu/phase7_gpu_results.json), also accompanied by a run log, checksum list, failure audit, and import manifest. It compares `full`, `context`, `context_dedup`, `normalized_full`, and `normalized_context_dedup` representations. It uses the same 60 synthetic development cases and 30 reused TRAIN pairs, plus 16 authored robustness controls. In addition to the Phase 6 classification and GPU measurement families, its paired outcomes report case IDs that improved or regressed relative to full passages. The authored controls are synthetic; paired outcomes describe only these fixed inputs. The same six synthetic conflict positives and structural negatives do not establish general conflict-detection performance.

The local loaders validate the imported exports against their checksums, saved predictions, metrics, and run records. This documents artifact consistency; it is not an independent rerun in this audit. Neither phase provides independent validation or a production benchmark result, and neither changes or demonstrates improvement to the production 90-claim result. Phase 8 contains experimental evaluation code and configurations, but no verified scored result artifact is present in the current workspace; no Phase 8 benchmark result or production improvement is claimed.

Sources include the [production run](../results/e2e_final_heldout.json), [import audit](../results/experiments/import-audit.json) and [training protocol](../diagnostics/fact_verification/phase4/training_protocol.md).
