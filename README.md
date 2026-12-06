# CSE216 Project: accent monitoring and steering

This repository studies Chinese-accented English in bilingual speech generation: can internal model states predict an external accent detector's output, and can an activation intervention reduce that output while preserving content and naturalness?

It contains **published numeric results, archival training sources, and a separate toolkit for future experiments**. It is not a complete deployable Qwen voice-chat application.

## Where to start

- **Understand the results:** [milestone report](reports/MILESTONE_REPORT.txt), [human ratings](data/human_ratings.csv), and [reproduced statistics](reports/REPRODUCED.json).
- **Reproduce the published numbers:** [analysis/reproduce.py](analysis/reproduce.py).
- **Understand probe and controller training:** [training/README.md](training/README.md) and the file guide below.
- **Prepare a new multi-detector experiment:** [toolkit instructions](tools/accent-language-benchmark/README.md), then its [validation status](tools/accent-language-benchmark/VALIDATION.md).

## How the pieces fit together

The historical research pipeline is:

1. Generate speech with Qwen and capture internal Talker activations.
2. Locate eligible English audio and obtain the external AccentCL seven-class Chinese probability.
3. Train a ridge **probe** to predict that continuous detector probability from past internal activations.
4. Use a direction derived from the ridge readout to intervene during generation. **Original** has no intervention; **Fixed** uses constant strength; **Linear** uses strength depending on the probe readout.
5. Evaluate generated audio with AccentCL, ASR content checks, other archived accent detectors and a small human listening pilot.

The released Linear controller intervenes at **Talker layer 15 only**. Its direction is derived from the ridge readout, not a contrastive native-versus-accented activation pair. Although some captured datasets contain all 24 layers, that does not mean this controller steers all layers. Its English control intervals are frozen from the baseline; post-generation language identification is not an online language gate.

The separate toolkit follows a different path: corpus metadata → supported-language VITS generation or imported Qwen audio → reviewed English windows → three accent evaluators → detector-agreement report. It does not train probes or steering controllers.

## Folder overview

| Folder | Purpose | Calculates or stores |
|---|---|---|
| `analysis/` | Reproduce numeric paper/milestone statistics | Means, correlations, pair-order agreement, WER aggregates and listener uncertainty |
| `data/` | Released numeric inputs | Ratings, archived detector probabilities, waveform identities, paired comparisons and WER |
| `reports/` | Saved reports/results | Historical summaries and independently reproduced numeric outputs |
| `provenance/` | Trace sources and release scope | Source hashes, model specifications and derivation notes |
| `training/probe/` | Archived probe-expansion source | Ridge prediction of AccentCL output from internal states |
| `training/controller/` | Archived intervention/optimization source | Strength selection from generated-audio outcomes and once-frozen validation |
| `tools/accent-language-benchmark/` | Separate future-experiment toolkit | Corpus classification, TTS, shared audio windows and multi-detector scoring |
| Toolkit `examples/`, `tests/`, `.github/workflows/` | Schemas and protocol checks | Example inputs, metadata checks and a nested workflow template |

## What the calculations mean

### Probe: predict a detector, not human accent severity

The historical feature is a past two-second L15 activation summary (100 speech-code states, pooled through four 25-code means). Its target is continuous AccentCL Chinese-class probability on a future six-second English window, separated by a 0.5-second gap. Ridge training minimizes weighted squared prediction error with regularization, retaining content-group fold separation.

The archival training drivers save held-out prediction reports, comparisons, bootstrap results and fixed acceptance gates. They depend on historical helper functions and arrays outside this repository. Probe predictive performance and actual steering benefit are different questions.

### Controller: optimize real audio outcomes

The Linear policy uses:

```text
alpha_t = a + b * probe_readout_t
h_edited = h - alpha_t * ||h|| * unit_direction
```

The edited state is renormalized to preserve its original norm. Updates use past states, every 25 speech codes (about 0.5 seconds). Coefficients are signed and have no hard upper/lower bounds.

The archived optimizer uses unbounded Nelder–Mead with at most eight objective evaluations, including two cached policies (Original and Fixed). That allows at most six new training policies × 32 cases, followed by 16 validation cases for the frozen winner. Training has eight independent contents × four conditions; validation has four other contents × four conditions. These are development splits, not a new final confirmation set. The best observed coefficients are `a=0.025, b=0.125`; finite-budget selection is not proof of convergence or a global optimum.

Each case's optimization loss is:

```text
(new AccentCL pChinese - original pChinese)
+ 0.25 * max(new WER - original WER, 0)
+ 0.10 * abs(log(new duration / original duration))
+ max(new clipping fraction - original clipping fraction, 0)
```

Missing/invalid cases receive loss 1 and remain in the planned denominator. Thus a lower detector score is penalized when it damages content, duration or clipping; it still does not certify perceptual accent improvement.

### Evaluation statistics

- **WER:** word substitutions + deletions + insertions, divided by reference word count, after the script's text normalization. This is ASR-based approximate content QA, not accent severity.
- **Spearman correlation:** agreement between score rankings, with average ranks for ties. Correlation does not measure calibrated accuracy.
- **Paired ordering agreement:** whether another detector identifies the same higher-scoring member of a matched pair as AccentCL.
- **Content-cluster bootstrap:** resamples source contents while keeping their dependent observations together. The listener supplement uses 10,000 resamples; the historical controller report uses 2,000 and only complete content groups. These are distinct analyses with distinct denominators.
- **SHA checks:** verify artifact identity; they do not assess audio quality.

## Current published findings and limits

The listening pilot has **two listeners, 20 triplets, 60 clips, 120 rating rows and 12 source contents**. Each version has 40 ratings. Examples were selected partly for detector differences and include development material.

| Human mean (1–7) | Original | Fixed | Linear |
|---|---:|---:|---:|
| Chinese accent strength, lower is weaker | 2.450 | 2.325 | 2.275 |
| Naturalness, higher is better | 5.35 | 5.60 | 5.35 |

Content-cluster intervals for the method changes cross zero. Mean human accent versus AccentCL rank correlation is about **.13**; between-listener accent correlation is about **.07**. These results do not establish reliable perceptual Linear superiority.

| Agreement with AccentCL | MMS/ylacombe | Vox-Profile WavLM | dima806 |
|---|---:|---:|---:|
| Clip-score Spearman, 48 generated windows | .188 | .087 | −.296 |
| Same higher member, 500 usable / 512 planned content-matched comparisons | 322/500 | 336/500 | 277/500 |
| Same higher member, 48 method-pair comparisons in frozen 16-case subset | 23/48 | 32/48 | 16/48 |

Vox aligns best on these paired-order diagnostics; MMS aligns best on clip ranking. Neither result establishes perceptual accuracy. The 48 windows and 48 pair comparisons are different units, and shared contents/audio are not independent observations.

The archived 16-case mean WER is Original **0.15489**, Fixed **0.16685**, Linear **0.06858**. Much of the difference comes from two high-error Original cases; this small subset does not demonstrate broad content improvement.

AccentCL is useful here because it has an explicit Chinese-accented English class, published code/checkpoint and an established pinned project baseline. Its probabilities are **not human accent-strength labels**, and it is not proven more accurate than the alternatives on this dataset. Since it also supplies probe labels and controller reward, evaluation with it is not an independent test of perceptual improvement. Do not average probabilities from detectors with different label inventories; Vox's East Asia class is broader than Chinese.

## File-by-file guide

Tables below cover every tracked file in this documentation revision. JSON/CSV result files store existing outputs; reading them does not launch the original experiment.

### Root files

| File | Purpose / calculation / output |
|---|---|
| [.gitignore](.gitignore) | Keeps caches, local outputs and private/large assets out of Git. |
| [COURSE_SUBMISSION.md](COURSE_SUBMISSION.md) | Course-deliverable checklist and submission notes; not an analysis program. |
| [README.md](README.md) | This project overview, file guide and reproduction instructions. |
| [REVIEW_MANIFEST.json](REVIEW_MANIFEST.json) | Snapshot of release review, reproduction status and file hashes. Historical proposed visibility fields are not live repository settings. |

### Numeric analysis

| File | Purpose / calculation / output |
|---|---|
| [analysis/reproduce.py](analysis/reproduce.py) | Reads packaged ratings and detector outputs; computes listener means, tied-rank Spearman correlations and paired detector ordering agreement. Checks matching audio hashes. Writes the requested output JSON. |
| [analysis/supplement_audit.py](analysis/supplement_audit.py) | Reads staged ratings and validation WER; calculates method mean WER, paired listener changes, 10,000 content-cluster bootstrap intervals (seed 20261203), lower/tied/higher counts and descriptive sign tests. Writes AUDIT_RESULT.json. |

### Released data

| File | Purpose / calculation / output |
|---|---|
| [data/accentcl_48_scores.json](data/accentcl_48_scores.json) | Archived AccentCL seven-class distributions, Chinese-class probability, status and audio identity for 48 generated windows. |
| [data/detector_pairs.csv](data/detector_pairs.csv) | Archived planned pair comparisons: two scores, their difference, ordering and missingness, separated by analysis scope. |
| [data/dima_48_scores.json](data/dima_48_scores.json) | Archived dima806 detector distributions, including the mandarin target, for the same 48 windows. |
| [data/generated_clip_manifest.json](data/generated_clip_manifest.json) | Identities, methods, conditions, content groups, waveform hashes and interval metadata for the 48 scored windows; no waveform data. |
| [data/human_ratings.csv](data/human_ratings.csv) | 120 pseudonymous rating rows: two listeners × 60 clips, decoded Original/Fixed/Linear method, content identity, 1–7 accent/naturalness and archived AccentCL score. |
| [data/validation_wer.json](data/validation_wer.json) | 48 case-level archived ASR/WER records: 16 validation cases × three methods; supplies the supplement's WER comparison. |
| [data/vox_wavlm_48_scores.json](data/vox_wavlm_48_scores.json) | Archived Vox-Profile WavLM distributions; target East Asia is broader than Chinese accent. |
| [data/ylacombe_48_scores.json](data/ylacombe_48_scores.json) | Archived ylacombe/MMS-based classifier distributions; target Chinese. |

### Saved reports

| File | Purpose / calculation / output |
|---|---|
| [reports/MILESTONE_REPORT.txt](reports/MILESTONE_REPORT.txt) | Milestone report snapshot in plain text, not the current complete Overleaf paper. |
| [reports/REPRODUCED.json](reports/REPRODUCED.json) | Saved numeric reproduction output, actually produced on SSRDE CPU job 1673617 (COMPLETED 0:0). |
| [reports/SUPPLEMENT_AUDIT.json](reports/SUPPLEMENT_AUDIT.json) | Saved WER and listener bootstrap audit from SSRDE CPU job 1674046. |
| [reports/clip_rank_original_summary.json](reports/clip_rank_original_summary.json) | Original archived detector-versus-AccentCL clip-score rank-correlation summary. |
| [reports/human_original_summary.json](reports/human_original_summary.json) | Original archived human-rating means and listener/correlation summary. |
| [reports/pairwise_original_summary.json](reports/pairwise_original_summary.json) | Original archived detector pair-order agreement counts and denominators. |

### Provenance

| File | Purpose / calculation / output |
|---|---|
| [provenance/data_release.json](provenance/data_release.json) | Documents numeric-data derivation, exclusions and intended release; historical visibility notes are not current GitHub settings. |
| [provenance/historical_detector_specs.json](provenance/historical_detector_specs.json) | Identifies the historical evaluator implementations, model sources and label definitions. |
| [provenance/source_sha256.json](provenance/source_sha256.json) | SHA-256 references tying released numeric data to archived source artifacts. |
| [provenance/supplement_sources.json](provenance/supplement_sources.json) | Source identities and hashes for the training/code and WER/statistical supplement. |

### Training documentation and probe sources

| File | Purpose / calculation / output |
|---|---|
| [training/README.md](training/README.md) | Explains archived training sources, required historical assets and portability limits. |
| [training/probe/DERIVATION.json](training/probe/DERIVATION.json) | Hashes and derivation notes connecting the expanded input helper to its parent recipe; preparation provenance alone is not proof of a completed fit. |
| [training/probe/PLAN.json](training/probe/PLAN.json) | Frozen data-expansion plan: past-2-second L15 features predict future AccentCL Chinese probability; content-group folds, original ridge recipe and fixed evaluation gates. |
| [training/probe/SOURCE_MANIFEST.json](training/probe/SOURCE_MANIFEST.json) | Pinned source hashes and five-fit/no-new-search constraints for the expansion. |
| [training/probe/new_inputs_288.py](training/probe/new_inputs_288.py) | Helper for the 288-content expansion (four conditions, 1,152 planned recordings). Verifies generation/scoring provenance, eligible causal windows and folds, then returns L15 feature/target arrays and coverage. |
| [training/probe/train_expanded.py](training/probe/train_expanded.py) | Adds eligible expansion rows to the previous dataset, performs five content-group ridge fits under the original recipe, compares held-out predictions to the previous probe and saves models, predictions, reports, hashes or error evidence. |
| [training/probe/train_primary512.py](training/probe/train_primary512.py) | Historical primary-512-content expansion driver: verifies immutable inputs/leakage, reuses previous secondary results, fits five L15 ridge models and saves held-out predictions, comparison metrics/bootstrap/gates. No automatic promotion to steering. |

### Controller sources and saved run records

| File | Purpose / calculation / output |
|---|---|
| [training/controller/FROZEN_BEST_POLICY.json](training/controller/FROZEN_BEST_POLICY.json) | Coefficients selected using training objective before validation; a saved policy, not executable code. |
| [training/controller/OPTIMIZATION_HISTORY.json](training/controller/OPTIMIZATION_HISTORY.json) | Actual evaluated coefficient policies and objective values; records the finite search rather than a convergence guarantee. |
| [training/controller/PLAN.json](training/controller/PLAN.json) | Frozen controller data groups, objective, budget and experimental protocol. |
| [training/controller/SIGNED_CONTROLLER_QA.json](training/controller/SIGNED_CONTROLLER_QA.json) | Saved technical checks for zero, positive, negative and large signed interventions; not a perceptual-quality test. |
| [training/controller/VALIDATION_RESULT.json](training/controller/VALIDATION_RESULT.json) | Once-frozen policy's held-out development-content comparison against Original. |
| [training/controller/asr_template.py](training/controller/asr_template.py) | Whisper transcription/content QA on localized English scopes; computes word-edit WER, caches identical audio/scope and records unavailable/failed cases. Writes CONTENT_ASR_QA.json and progress. |
| [training/controller/continuous_controller.py](training/controller/continuous_controller.py) | Inference-time L15 Talker hook: pools past states, reads ridge risk p, sets alpha=a+b*p, edits in the learned direction and preserves state norm. Saves control trace; uses frozen English timing, not online language detection. |
| [training/controller/lid_template.py](training/controller/lid_template.py) | Post-generation Whisper-based waveform language localization (2-second windows, 0.25-second hops) and English eligibility/crops. Writes language records/progress; does not control generation online. |
| [training/controller/optimize.py](training/controller/optimize.py) | Unbounded two-parameter Nelder–Mead over real generated/scored audio, including cached Original/Fixed policies. Freezes a training winner, then evaluates validation once. Requires historical cluster generation/scoring code and assets. |
| [training/controller/report_template.py](training/controller/report_template.py) | Joins attempts and scores, pairs methods by source case, measures duration/clipping, aggregates deltas by condition and computes 2,000 complete-content bootstrap resamples (seed 2026110196). Writes SUMMARY.json and SCORED_COMPLETE.json. |
| [training/controller/run_config.json](training/controller/run_config.json) | Saved generation/runtime/controller configuration and source references for the archived run. |

### Separate benchmark toolkit

| File | Purpose / calculation / output |
|---|---|
| [tools/accent-language-benchmark/.github/workflows/protocol.yml](tools/accent-language-benchmark/.github/workflows/protocol.yml) | Metadata/unit-check workflow template. Because it is nested here rather than repository-root .github/workflows/, GitHub does not automatically run it for this repository. |
| [tools/accent-language-benchmark/.gitignore](tools/accent-language-benchmark/.gitignore) | Excludes toolkit assets, local corpora, caches and generated runs. |
| [tools/accent-language-benchmark/CORPUS_CATALOG.json](tools/accent-language-benchmark/CORPUS_CATALOG.json) | Saved corpus language-condition inventory and source/split notes; counts are inputs, not completed model responses. |
| [tools/accent-language-benchmark/PACKAGE_MANIFEST.json](tools/accent-language-benchmark/PACKAGE_MANIFEST.json) | Packaged toolkit file/source manifest for release traceability. |
| [tools/accent-language-benchmark/PILOT_RESULT.json](tools/accent-language-benchmark/PILOT_RESULT.json) | Archived small TTS pilot results/status; not evidence of completed three-detector inference. |
| [tools/accent-language-benchmark/README.md](tools/accent-language-benchmark/README.md) | Detailed toolkit protocol, model choices, corpus language categories, commands and interpretation limits. |
| [tools/accent-language-benchmark/THIRD_PARTY.md](tools/accent-language-benchmark/THIRD_PARTY.md) | External model, corpus and code sources and applicable licensing/usage notes. |
| [tools/accent-language-benchmark/VALIDATION.md](tools/accent-language-benchmark/VALIDATION.md) | What was actually tested: protocol checks and historical SSRDE CPU TTS pilot; explicitly records unverified end-to-end detector deployment. |
| [tools/accent-language-benchmark/common.py](tools/accent-language-benchmark/common.py) | Shared hashing, JSON/JSONL, safe-ID, supported-language and reviewed-window validation helpers. Text-script diagnostics are not acoustic language detection. |
| [tools/accent-language-benchmark/corpus.py](tools/accent-language-benchmark/corpus.py) | Normalizes corpus metadata and writes language/split JSONLs, counts and optional adjacent switching candidates; does not prove sentence-level code-switch boundaries. |
| [tools/accent-language-benchmark/detectors.py](tools/accent-language-benchmark/detectors.py) | Loads pinned AccentCL, MMS and Vox evaluators, verifies assets and converts logits into complete class-probability distributions for identical six-second windows. |
| [tools/accent-language-benchmark/examples/cases.jsonl](tools/accent-language-benchmark/examples/cases.jsonl) | Illustrative generation manifest schema; example text is not an ASCEND data release. |
| [tools/accent-language-benchmark/examples/reviewed_audio.template.jsonl](tools/accent-language-benchmark/examples/reviewed_audio.template.jsonl) | Template for importing reviewed generated/Qwen audio with method, content, hash and verified English boundaries. |
| [tools/accent-language-benchmark/generate.py](tools/accent-language-benchmark/generate.py) | Runs released sherpa-onnx VITS for each model's supported language; writes WAVs, audio.jsonl, provenance and completion/failure counts. This is transcript reading, not Qwen dialogue. |
| [tools/accent-language-benchmark/prepare_assets.py](tools/accent-language-benchmark/prepare_assets.py) | Downloads/verifies registered assets and freezes revisions, commits and file hashes in assets/LOCK.json; does not perform model inference. |
| [tools/accent-language-benchmark/registry.json](tools/accent-language-benchmark/registry.json) | Model/evaluator URLs, revisions, archive hashes, supported languages and target labels. |
| [tools/accent-language-benchmark/report.py](tools/accent-language-benchmark/report.py) | Writes per_window.csv and summary.json with status denominators, grouped detector means and same-audio cross-detector Spearman correlations. Does not average incompatible detector scales. |
| [tools/accent-language-benchmark/requirements.txt](tools/accent-language-benchmark/requirements.txt) | Python dependency pins for the portable toolkit; install a compatible PyTorch/CUDA environment on the compute host. |
| [tools/accent-language-benchmark/score.py](tools/accent-language-benchmark/score.py) | Scores the same verified 16-kHz mono six-second windows with one detector; saves full probabilities, statuses and provenance. Stops on inference failure; resume skips all attempted IDs, including failures. |
| [tools/accent-language-benchmark/tests/test_protocol.py](tools/accent-language-benchmark/tests/test_protocol.py) | Metadata/protocol unit checks without downloading weights or running audio/model inference. |
| [tools/accent-language-benchmark/windows.py](tools/accent-language-benchmark/windows.py) | Validates reviewed English bounds and source hashes; extracts the first continuous six seconds as 16-kHz mono WAVs and writes windows.jsonl/provenance, retaining exclusions. |

## Reproduce the packaged numeric results

The main numeric reproduction uses Python 3.10+ standard library only: no weights, audio processing or GPU. The released output was actually produced on SSRDE a01 CPU in Slurm job **1673617**, **COMPLETED 0:0**. No speech was regenerated or rescored.

From repository root, inside the project's approved cluster environment:

```bash
sbatch --partition=general --cpus-per-task=1 --mem=512M --time=00:05:00 \
  --wrap='python3 analysis/reproduce.py --out results/reproduced.json'
```

Use the runner's actual partition/account. The script requires a Slurm job and refuses to overwrite its output. Compare the new JSON with the archived report; it reproduces selected headline statistics, not every historical experiment.

**Supplement audit staging:** `analysis/supplement_audit.py` currently reads `human_ratings.csv` and `validation_wer.json` beside its own file. Copy that script and those two files from `data/` into a new cluster work directory, then run the staged script in a CPU Slurm allocation. It writes `AUDIT_RESULT.json` there. Simply running it from the repository's `analysis/` directory will not locate those inputs. The published audit is [reports/SUPPLEMENT_AUDIT.json](reports/SUPPLEMENT_AUDIT.json).

## What is and is not runnable from this release

| Component | Status |
|---|---|
| Numeric milestone reproduction | Packaged inputs and analysis included; completed cluster reproduction archived |
| Supplement statistics | Inputs and script included; stage the two inputs beside the script as described above |
| Probe/controller retraining and Qwen generation | Archival source transparency, not a standalone runnable package: historical arrays, weights, helpers, runtimes and cluster paths are required |
| Monolingual VITS toolkit | Historical CPU pilot executed; current protocol limits each monolingual model to its supported language |
| New portable three-detector pipeline | Adapters provided, but complete new-environment setup/inference has not been validated end to end; run actual single-window smoke checks before a batch |
| Live voice conversation | No complete deployable real-time service included |

The toolkit's Mandarin VITS reads Mandarin; English VITS reads English. These released models differ in speakers, data and other factors, so they do not isolate pretraining language composition. Mandarin-only output is not eligible for English-accent ranking. Code-switch and human-audio-conditioned free responses belong to bilingual models and must be evaluated as separate tasks.

Corpus train/validation/test labels are the publisher's partitions; they do not mean this toolkit trains a model. Mixed labels and adjacent-language candidates require review before claiming intra- or inter-sentential switching. See the toolkit README for corpus counts and the sealed-test protocol.

## Release scope and related documents

This public repository contains anonymized numeric data, source and summaries. It does **not** contain participant/generated audio, model weights, credentials, participant free text or private transport logs. Numeric rows are derived from archived analyses, not untouched original CSV exports. External corpus/model licenses still apply.

The milestone text is a historical snapshot. The current full paper and Appendix D, **Participant Information and Consent Template** (the blank version of the consent form used in the pilot), are maintained separately in [Overleaf](https://www.overleaf.com/project/6b1362f3bb41962368419c79); those materials are not included here. Course submission notes are tracked separately in the root course document. Historical release manifests may describe earlier proposed visibility or earlier file hashes; they are snapshots, not a guarantee that every subsequently edited file still has the old hash.
