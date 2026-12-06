# Archival probe and steering code

These are source snapshots from the experiments reported in the paper, not a new run. They expose the actual algorithms and their historical path/hash/environment guards. **They are not a standalone portable training pipeline.** Probe training additionally requires the pinned original feature arrays, labels, content folds, original core/helper/configuration modules, and model/corpus assets referenced by the source manifest. Controller optimization requires the cached Qwen, AccentCL, Whisper, frozen case bundle and original/fixed audio scores at the archived paths. Those inputs and model weights are not redistributed here. Do not remove identity guards and silently rerun, or reuse historical output directories.

`probe/train_expanded.py` runs five content-grouped ridge fits using the original recipe; `train_primary512.py` is its immediate helper. `controller/optimize.py` evaluates generated audio, using `continuous_controller.py` for inference-time intervention. The templates expose the historical LID, report and ASR stages. Plans, optimization history, selected policy and run configuration record the budget, seeds and settings. `provenance/supplement_sources.json` records exact source SHA-256 hashes.

The reported direction is the unit-normalized ridge coefficient after undoing feature standardization, at Talker layer 15 only. The controller subtracts alpha times the activation norm times this direction and renormalizes. It does not implement contrastive direction extraction or all-layer steering. Strength is `alpha = a + b * p`, with signed unconstrained coefficients; language timing follows the frozen original-English interval, not online language detection. Generation seed is 42 and decoder seed 43.

The search evaluated six new policies on eight contents under four conditions (192 new training recordings), plus cached Original/Fixed candidates. The selected policy, a=.025 and b=.125, was frozen before four-content, 16-input validation. This is a budget-limited search, not demonstrated convergence or a global optimum. The 16 inputs are development validation, not a sealed final test.

The actual loss is change in AccentCL Chinese-class probability + .25 times positive WER change + .10 times absolute log duration ratio + positive clipping-rate change. Missing/failed evaluations receive loss 1; all planned cases remain in the denominator. WER is content QA, not perceptual naturalness. `data/validation_wer.json` releases all 48 Original/Fixed/Linear WER entries, their waveform hashes and source-file hashes, without transcripts or participant audio.

`reports/SUPPLEMENT_AUDIT.json` was computed in SSRDE CPU Slurm job 1674046, not on the local machine. To reproduce its statistics, stage `analysis/supplement_audit.py`, `data/human_ratings.csv` and `data/validation_wer.json` together in a new cluster directory, then run that script in a Slurm CPU allocation. This audit only reads archived metadata; it does not regenerate or rescore speech.

## Listening-study documentation

The current paper records the listener instructions, listener background, compensation and approximate session duration.

Section 4.3 of the paper reports that both pilot listeners signed the consent form on November 14, 2026, before the rating session. Appendix D, **Participant Information and Consent Form**, is the blank version of the consent form used in the pilot; it does not include the signed participant copies.

The blank form is maintained in the [current Overleaf paper](https://www.overleaf.com/project/6b1362f3bb41962368419c79). Signed participant records are kept private and are not included in this repository.

Canvas explicitly requires a consent-form appendix when data were collected from people (including pilot participants), AI chat logs as PDFs when AI was used, and a repository plus demo video when an artifact was built. These are course requirements, not requirements introduced by this README. No demo video is included: the software is an offline generation-and-scoring pipeline with no interactive interface or user feedback, as explained in Appendix B of the paper and in [COURSE_SUBMISSION.md](../COURSE_SUBMISSION.md). This is the authors' reading of the requirement, not a ruling by course staff.

Two chat-log PDFs are available in [ai-use/](../ai-use/). Submit the complete set separately as PDFs via Canvas Supplementary Materials; the public copies do not replace that submission.
