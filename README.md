# CSE216 Project

Accent change in bilingual voice interaction: milestone analysis and numeric research data.

Research code, anonymized numeric data and milestone report for **jil472-hue/cse216-project** (public repository). The report and this release were reviewed and approved by the project owner.

The packaged numeric analysis was actually executed on SSRDE a01 CPU in Slurm job **1673617**, **COMPLETED 0:0**. The headline listener means, clip-rank correlations and paired agreement counts were reproduced; the output is included as `reports/REPRODUCED.json`. No audio was regenerated or rescored for this verification.

## What is included

- Two pseudonymous listeners' numeric ratings: 20 triplets, 60 clips, 120 rating rows from 12 source contents.
- Archived AccentCL, MMS/ylacombe, Vox-Profile WavLM and dima806 outputs for 48 identical generated English audio windows.
- The archived per-pair detector table, with unavailable comparisons retained.
- A small analysis script to reproduce the milestone means, human correlation, detector rank correlation and paired ordering counts.
- A source-hash manifest and a snapshot of the edited milestone report.
- `tools/accent-language-benchmark/`: the separately documented generation/scoring toolkit for future experiments; its inference-validation limits remain explicit.

No participant audio, free-text comments, model weights, school login files or private transport logs are included. Numeric rows are derived from the archived analysis, with original scale values preserved; they are not untouched original CSV exports. Corpus and model terms remain applicable.

## Main findings

The two-listener pilot has mean accent ratings Original **2.450**, Fixed **2.325**, Linear **2.275** (lower means less perceived Chinese accent). Naturalness means are **5.35**, **5.60**, **5.35**, respectively. These selected diagnostic examples do not establish reliable Linear superiority. AccentCL/human average rank correlation is about **.13**, and between-listener accent agreement about **.07**.

The answer to “which detector aligns most with AccentCL?” depends on the measure:

| Measure and scope | MMS/ylacombe | Vox-Profile WavLM | dima806 |
|---|---:|---:|---:|
| Clip-score Spearman, 48 generated windows | .188 | .087 | -.296 |
| Paired higher/lower agreement, 500 available of 512 same-content comparisons | 322/500 | **336/500** | 277/500 |
| Paired agreement, 48 Original/Fixed/Linear comparisons in frozen 16-case subset | 23/48 | **32/48** | 16/48 |

Use **Vox-Profile as a secondary paired-order check**, retaining MMS as a Chinese-label sensitivity check. This is an exploratory choice from these diagnostics, not a claim that Vox is most perceptually accurate. East Asia is broader than Chinese. The 48 clip scores and the 48 pair comparisons are different units; neither represents 48 independent contents. The 500 comparisons also share contents and recordings.

Do not average detector probabilities or treat agreement with AccentCL as independent proof of accent improvement. AccentCL supplies the original probe/controller labels, so human perception and held-out evaluators remain necessary.

## Reproduce numeric analysis

Python 3.10+ standard library only; no weights, GPU or audio are needed. Numerical research analysis for this project runs inside SSRDE Slurm CPU allocation. From repository root:

```bash
sbatch --partition=general --cpus-per-task=1 --mem=512M --time=00:05:00 \
  --wrap='python3 analysis/reproduce.py --out results/reproduced.json'
```

Change partition/account only to the runner's actual cluster configuration. The command refuses to overwrite a result. Inspect archived original summary files under `reports/` separately from newly reproduced output. Do not run model generation or rescore audio to reproduce these tables.

## Data dictionary

- `human_ratings.csv`: participant pseudonym, item, anonymous clip label, decoded method, source/content identifiers, 1–7 accent strength, 1–7 naturalness, archived AccentCL score.
- `generated_clip_manifest.json`: 48 window identities, method (`affine` is the historical Linear policy), condition, content group, waveform SHA and interval metadata.
- `*_48_scores.json`: original class distributions, status and audio SHA. Different label inventories remain intact.
- `detector_pairs.csv`: every archived scope's planned pair, its two detector values/delta and higher member; unavailable rows remain present.

Only the named scopes in the reproduction script enter the headline comparison. Do not pool the controller-training, native96, and original content-condition scopes into a purported independent test. The human examples were selected partly for score differences and include development material. The final confirmation set is not opened here.

## Language-model comparison scope

Mandarin-only VITS reads Mandarin only; English-only VITS reads English only. The English baseline can be compared with bilingual systems on matched English texts. Mandarin outputs are a Chinese-generation control, not English-accent samples. Code-switch and real audio-conditioned response tests belong to bilingual models. Different released models do not isolate the causal effect of pretraining language composition.

## Final-paper supplement

`training/` now contains archival probe/controller source, frozen plans, search history, policy and run configuration. Read `training/README.md` for required historical inputs and portability limits. This is source transparency, not a standalone retraining package. `data/validation_wer.json` provides the 48 case-level WER records; `reports/SUPPLEMENT_AUDIT.json` verifies their means and reports explicitly seeded content-cluster listener intervals (SSRDE CPU job 1674046). No speech was regenerated or rescored. Consent materials, participant background, demo video and full AI chat exports remain unprovided.
