# Approach A: QRS-centred local/global ECG classifiers

The baseline models remain in `ecg/baseline/`. This experiment uses 100 Hz physical-unit ECGs, the same train-only RMS scaling, official train folds 1–8 and validation fold 9. Five diagnostic labels include NORM. Each ECG, including records with no detected windows, contributes one record-level BCE loss.

**Next: [train-only masked pretraining protocol](../../active/masked_pretraining/README.md), [Colab GPU notebook](../../active/masked_pretraining/colab.ipynb).** Pretrain the original beat encoder by reconstructing masked waveform segments for 20 fixed epochs on folds 1–8; compare random versus pretrained initialization using the same two-view BCE + JS classification recipe. Results go to `MyDrive/ecg_checkpoints/active/masked_pretraining/`. All phases stream live tqdm; pretraining adds compute and its time is reported separately.

The [readout results](../../archive/coarse_readout/RESULTS.md) retain the original flatten encoder: coarse AUROC/AP .930763/.819172 versus control .932091/.826143, with no decisive robustness advantage. The [readout protocol](../../archive/coarse_readout/README.md) and [notebook](../../archive/coarse_readout/colab.ipynb) remain available. The new study keeps the same inference architecture and five-superclass task.

The [consistency results](../crop_consistency/RESULTS.md) show similar clean AUROC (control .932104 / JS .932091) and improved worst-offset AUROC with JS (.927667 → .928899). Patient-bootstrap intervals support this shift benefit for the trained seed, not a clean-performance gain. The [previous protocol](../crop_consistency/README.md) and [notebook](../crop_consistency/colab.ipynb) remain available.

The [temporal-scale results](../../archive/temporal_scale/RESULTS.md) retain class-attention: the dilation candidate underperformed control on original-window AUROC (.927254 vs .931701) and every tested shift. Its [protocol](../../archive/temporal_scale/README.md) and [notebook](../../archive/temporal_scale/colab.ipynb) remain available for reproduction.

The [five-class error/LR design](../../archive/lr_schedule/README.md) and [LR notebook](../../archive/lr_schedule/colab.ipynb) remain available for reproduction. Mean/class-attention probability averaging showed limited complementarity, not a decisive replacement for either model.

[A4 results](stage4_pooling/RESULTS.md), [B1–4 results](../../archive/lead_geometry/stage4_contrast/RESULTS.md), and the [input audit](../context_windows/FINDINGS.md) remain archived. Subclass auxiliary training was reverted. [Broader proposals](../../../reports/RESEARCH_PLAN.md) retain the same five-superclass objective. No XResNet control is built and literature scores remain context rather than fixed targets.

## Files

- `tokenization.py`: 500 Hz XQRS consensus and fixed 12×80 windows (−0.30/+0.50 seconds).
- `prepare_cache.py`, `cache.py`: compact, resumable QRS cache with record/configuration checks.
- `preprocessing.py`: raw cache loading, train-only scaling, window construction, batch padding/masks.
- `models.py`: candidate models and the matched no-RR control; the archived CNN extractor is reused for global features.
- `attention_pooling.py`: masked gated pooling, shared or diagnosis-specific, initialized as mean pooling.
- `train.py`: AdamW/BCE, tqdm, early stopping by validation BCE, checkpoints and metrics.
- `evaluate.py`: standalone validation evaluation with the saved scale and exact QRS cache.
- `check_cache.py`: verify every cached train/validation window without training.
- `colab_train.ipynb`: Drive paths, packed cache loading and sequential training.
- `colab_stage2.ipynb`: the next three runs after stage-1 review; reuses the same caches.
- `colab_stage3.ipynb`: train-only crop jitter control and fixed-weight alignment curves.
- `colab_stage4.ipynb`: shared/class-specific beat weighting; reuses the completed jitter reference.
- `check_alignment.py`: matched-token validation crop offsets; also verifies saved predictions.
- `analyze.py`: verify stage-1/2/3/4 predictions and compute paired patient comparisons, F1 definitions and plots.
- `DESIGN.md`: model/input decisions and their limitations.

## Prepare QRS indices locally

The existing `ptbxl_100hz_raw_mv_v1.npy` and `.json` raw cache are reused. No additional large waveform array is needed. QRS detection reads local 500 Hz records once (II/V2/V5, detector-only standardization), and saves positions/support/source rather than ECG copies.

```powershell
.venv\Scripts\python.exe tools/prepare_qrs_cache.py --workers 4
.venv\Scripts\python.exe tools/check_qrs_cache.py
```

Preparation resumes from `ptbxl_qrs500_consensus_v1.partial.json` after interruption. Completed caches are reused only when record/configuration checks match. Detection/file errors are retained as explicit missing-window records; `check_cache.py` reports source counts and coverage. Coverage is not peak accuracy: expert annotations have not been used.

Upload **`data/cache/ptbxl_qrs500_consensus_v1.json`** to **`MyDrive/ecg_data/cache/`**, alongside the existing raw `.npy`/`.json`. Quality CSV and summary JSON are for local inspection and are not required in Colab. No 500 Hz files need to be read by Colab.

The local PTB-XL 1.0.3 cache has been generated and all windows verified:

| Split | Records | Complete windows | Median windows | Min–max |
| --- | ---: | ---: | ---: | ---: |
| Train | 17,084 | 193,895 | 11 | 4–32 |
| Validation | 2,146 | 24,483 | 11 | 5–31 |

The QRS JSON is 2,901,655 bytes. Of 19,230 records, 19,228 use consensus and 2 use Lead II fallback. There are no detection/file errors or zero-window records in this cache. These figures describe availability and consistency, not expert-verified QRS accuracy.

## Colab training

Open `experiments/reference/beat_models/stage1_beat_vs_global/colab.ipynb` in a GPU runtime. Code is pulled into `/content/ecg_analysis`. Metadata stays under `MyDrive/ecg_data`; the packed waveform is copied once to `/content/ptbxl_cache` with progress. Checkpoints and validation artifacts go into `MyDrive/ecg_checkpoints/reference/beat_models/`.

Default first-stage runs:

| CLI name | Model |
| --- | --- |
| `global-cnn` | Same global CNN, freshly trained through this runner for a matched control |
| `beat-mean` | Shared beat CNN → masked mean → linear head |
| `fusion-mean` | Global CNN + beat mean → concatenation/MLP |
| `fusion-uniform` | Same fusion architecture, count-matched uniformly positioned windows |

After comparing those results, select `beat-transformer` and `fusion-transformer` in the notebook for the temporal candidates. They use d=128, 2 layers, 4 heads and explicit RR/timestamp features. The uniform control never consumes timing features. Default seed is 42; the deferred 3-seed experiment is not run by this notebook.

Stage 1 is complete: Beat-Mean reached validation macro-AUROC 0.9291 versus 0.9177 for Global CNN. The controlled QRS-aligned fusion exceeded uniform fusion by 0.00836 AUROC. See [stage-1 analysis](stage1_beat_vs_global/RESULTS.md). Stage 2 compared `beat-transformer`, `beat-transformer-no-rr`, and `fusion-transformer`. No-RR retains timestamps but zeros explicit RR values/presence flags without changing model parameter counts. The archived stage-2 notebook preserves stage-1 files and creates `comparison_stage2_seed42.csv`.

Stage 3 (completed) trains `beat-mean-jitter` with the exact Beat-Mean architecture/parameter count/initialization rules. Each training token receives an independently sampled integer crop offset in [-4,+4] samples at 100 Hz, shared across its leads. Edge crops are clipped to valid boundaries; original token counts, RR/timestamps, physical voltage and window length are retained. Validation and checkpoint selection use original crops. Both fixed models are then evaluated at -40/-20/0/+20/+40 ms using the same original tokens that support every offset. All validation records remain included. This stress check does not measure detector accuracy. Checkpoints/validation/alignment outputs and stage-3 comparison CSVs go into `MyDrive/ecg_checkpoints/reference/beat_models/`.

All candidates start from scratch. Defaults are batch 128, AdamW lr=3e-4, weight decay 0.01, max 20 epochs, patience 5, no MixUp. Losses are averaged over records (including the final small batch). The global reference is rerun through this same loop to avoid differences in epoch selection caused by the baseline runner's batch-averaged losses.

Stage 4 adds `beat-attention-jitter` (215,205 parameters) and `beat-class-attention-jitter` (215,461), compared with the completed 198,629-parameter Beat-Mean-Jitter. Both preserve the initial encoder/classifier weights and start with uniform attention. Only record-level labels supervise the five final logits. The notebook trains the two new candidates, preserves all existing checkpoints and compares the three models' matched-token alignment curves. Keep the Beat-Mean-Jitter checkpoint and its validation folder on Drive. Full details and the diagnostic evidence are in [STAGE4_PLAN.md](stage4_pooling/PLAN.md).

Training uses one updating tqdm bar per model, refreshed at most about once a second, with epoch, train/val phase, running mean losses, best validation loss/epoch and ETA. Per-epoch print lines are replaced by the saved history in `run.json`.

Individual command from the repository root:

```bash
python ecg/beat/train.py --model beat-mean --cache-dir data/cache
```

Example output checkpoint: `a_beat-mean_qrs-v1_seed42.pt`. Each model/seed has a distinct filename; a repeat of that same run replaces its own file. Checkpoints store classes, normalization, QRS configuration/hash, seed, training settings, best epoch and weights. No baseline checkpoint is overwritten.

## Evaluation and report files

Training evaluates the best validation-loss weights and saves a sibling `<checkpoint_stem>_validation/` folder:

- `metrics.json`: macro-AUROC, macro-AP, sample-centric Fmax, HYP AUROC without STTC, class metrics, source-group coverage/performance.
- `validation_predictions.csv`: record IDs, labels, probabilities, token counts, detector source.
- `class_metrics.csv`: class AUROC/AP and FP/FN counts at 0.5.
- `run.json`: settings, parameter count, duration, loss history and overall validation metrics.

Fmax is selected on validation and is a descriptive validation score; it is not a held-out estimate of threshold performance. Clinical accuracy of individual peak positions has not been established. Report all ECG records and the missing-window subgroup rather than excluding detection failures.

Re-evaluate without training or fitting a new scale:

```bash
python ecg/beat/evaluate.py --checkpoint checkpoints/reference/beat_models/a_beat-mean_qrs-v1_seed42.pt
```

The QRS cache hash must match training. Preserve the cache JSON when sharing checkpoints. Share the four first-stage `.pt` files and, preferably, their validation folders for comparison. Fold 10 is not evaluated.

## Verification without training

```powershell
& 'C:/ProgramData/anaconda3/python.exe' -m unittest discover -s tests -p 'test_*.py'
```

Tests cover padding invariance, all-missing inputs, valid-only beat encoding, gradient connectivity without optimizer steps, record/cache alignment, saved scaling and complete validation exports. Local model fitting is not part of these checks.

Reproduce stage-2 statistics and the original fixed-weight robustness check:

```bash
python experiments/reference/beat_models/analyze.py --stage 2
python experiments/reference/beat_models/analyze.py --stage 3
python experiments/reference/beat_models/analyze.py --stage 4
python ecg/beat/check_alignment.py --output-dir outputs/reference/beat_models/stage2/alignment
```

These commands perform validation analysis/inference only. For the new run use `colab_stage3.ipynb`; it saves `a_beat-mean-jitter_qrs-v1_seed42.pt`. Keep the original Beat-Mean checkpoint and its validation folder on Drive for the paired alignment comparison. Seed, worker count and software/device conditions should be held fixed for reproducibility.
