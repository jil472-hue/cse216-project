# Validation status, 2026-12-03

Current user decision: monolingual models read only their corresponding language; code-switch tests belong to bilingual models. Unsupported-language challenge mode has been removed. The completed trial below is historical evidence, preserved without rerunning cases.

- 10 metadata/protocol unit checks passed. Python files compile.
- Pinned `sherpa-onnx==1.12.26` release was verified against PyPI and actually installed on SSRDE a01. An initial draft pin that was unavailable was corrected before job submission.
- TTS adapters were actually executed on SSRDE a01 CPU in Slurm job **1673457**, exit **COMPLETED 0:0**, elapsed **1m39s** (including installation and asset downloads).
- The frozen trial contains five ASCEND validation transcripts: two English, two Chinese, one mixed. Both models attempted all five: **10 attempts, eight waveform files, two empty-generation failures**. An emitted WAV does not imply the requested content/language was spoken.
- AISHELL-3 VITS: Chinese native cases emitted ~10.08s and ~9.13s. English-only challenges emitted ~0.122s and ~0.109s; the frontend logged ignored English OOV words. The mixed challenge also logged ignored English words. These are not successful accented-English examples.
- LJSpeech VITS: English native cases emitted ~8.07s and ~7.31s; both Chinese-only challenges failed with empty output. The mixed challenge emitted ~4.95s; output content still requires review.
- No new AccentCL, MMS or Vox-Profile accent score has been claimed for this trial. No perceptual improvement or pretraining causal conclusion is established.
- Detector adapters reuse previously successful loading mechanisms from this project, with pinned model revisions and official source commits. **The new portable package's complete detector setup/inference has not yet been run end to end.** Run each actual detector smoke on the friend's compute host before a batch.
- No sealed test audio, large model inference, resampling or acoustic analysis ran on the local Windows machine. Local actions were code checks, metadata inspection, archive/byte transfer, decompression and SHA verification.

Trial source SHA256: `dc9612aeab6ee770e68338f68c94e7e195b11f4a8f0f92352950a50c7071e363`.

Trial output archive SHA256: `1e665443e1fb791b9734955930bfba2e7f0e0b269183cedeadcfa1b7425e68b2`.

Later portable-package changes (sealed scoring guard, recorded archive checksums, documentation and namespace handling) are separate from the frozen trial source; do not imply they were all executed in job 1673457. Keep the original run source/ledger intact.
