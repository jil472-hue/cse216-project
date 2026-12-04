"""Monolingual TTS reading baseline, NOT human-audio-conditioned dialogue.

Run on the friend's compute host/Slurm allocation. No implicit unsupported-language fallback.
"""
import argparse
from pathlib import Path
from common import ROOT, allowed_case, append, digest, dump, load, rows, safe_id

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--manifest', required=True); ap.add_argument('--assets', required=True)
    ap.add_argument('--model', choices=['vits_zh','vits_en'], required=True)
    ap.add_argument('--out', required=True); ap.add_argument('--speaker', type=int, default=0)
    ap.add_argument('--limit', type=int, help='Smoke run only; limit is logged, not a full study')
    a = ap.parse_args(); spec = load(ROOT/'registry.json')['tts'][a.model]
    if not 0 <= a.speaker < spec['speakers']: raise ValueError('Speaker ID out of range')
    records = rows(a.manifest)
    if a.limit is not None:
        if a.limit < 1: raise ValueError('limit must be positive')
        records = records[:a.limit]
    out = Path(a.out).resolve(); out.mkdir(parents=True, exist_ok=False)
    dump(out/'RUN.json', {'model': a.model, 'manifest_sha256': digest(a.manifest),
                         'assets_lock_sha256': digest(Path(a.assets)/'LOCK.json'), 'limit': a.limit,
                         'task': 'transcript_reading', 'language_scope': 'native_monolingual_only',
                         'seed_control': 'not exposed by this sherpa API; waveform hashes recorded'})
    tts = None; failed = 0
    with (out/'audio.jsonl').open('x', encoding='utf-8') as stream:
        for row in records:
            result = {**row, 'model': a.model, 'method': 'original', 'task': 'transcript_reading', 'speaker_id': a.speaker}
            reason = allowed_case(row, spec)
            result.update(declared_supported_language=row.get('language') in spec['supported_languages'])
            if reason:
                result.update(status='skipped', reason=reason); append(stream,result); continue
            try:
                if tts is None:
                    import sherpa_onnx
                    lock = load(Path(a.assets)/'LOCK.json')['tts'][a.model]
                    base = Path(lock['directory'])
                    for filename, expected in lock['files'].items():
                        if digest(base/filename) != expected: raise ValueError('TTS asset hash mismatch')
                    cfg = sherpa_onnx.OfflineTtsConfig(
                        model=sherpa_onnx.OfflineTtsModelConfig(
                            vits=sherpa_onnx.OfflineTtsVitsModelConfig(
                                model=str(base/spec['onnx']), lexicon=str(base/'lexicon.txt'), tokens=str(base/'tokens.txt')),
                            num_threads=2, provider='cpu', debug=False),
                        rule_fsts=','.join(str(base/r) for r in spec['rules']), max_num_sentences=1)
                    if not cfg.validate(): raise ValueError('Invalid sherpa TTS config')
                    tts = sherpa_onnx.OfflineTts(cfg)
                import numpy as np
                import soundfile as sf
                audio = tts.generate(row['text'], sid=a.speaker, speed=1.0)
                wave = np.asarray(audio.samples, dtype=np.float32)
                if not len(wave) or not np.isfinite(wave).all(): raise ValueError('Empty/nonfinite generation')
                path = out/(safe_id(row['id'])+'.wav'); sf.write(path,wave,audio.sample_rate,subtype='FLOAT')
                result.update(status='ok', audio_path=str(path), audio_sha256=digest(path), duration_s=len(wave)/audio.sample_rate,
                              english_verified=False, note='Review output language and annotate English interval before scoring')
            except Exception as e:
                result.update(status='failed', error=f'{type(e).__name__}: {e}'); failed += 1
            append(stream,result)
            if result['status'] == 'failed':
                # Stop before wasting the batch on a startup/runtime defect. Remaining IDs unattempted.
                dump(out/'STOPPED.json', {'failed_id': row['id'], 'error': result['error']}); return 1
    dump(out/'COMPLETE.json', {'planned_rows': len(records), 'failed': failed, 'audio_manifest_sha256': digest(out/'audio.jsonl')})
    return 0

if __name__ == '__main__': raise SystemExit(main())
