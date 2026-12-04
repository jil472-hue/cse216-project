"""On compute host, export one fixed six-second window per reviewed English span.

For multiple spans, make multiple input records with distinct IDs and shared content_group.
Failures/skips stay in the denominator. Do not concatenate disconnected English words.
"""
import argparse
import math
from pathlib import Path
from common import append, digest, dump, rows, safe_id, window_bounds

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--manifest', required=True); ap.add_argument('--out', required=True)
    a=ap.parse_args(); source=Path(a.manifest).resolve(); records=rows(source)
    out=Path(a.out).resolve(); out.mkdir(parents=True, exist_ok=False)
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly
    with (out/'windows.jsonl').open('x', encoding='utf-8') as stream:
        for row in records:
            result={**row, 'parent_status': row.get('status','ok')}
            try:
                if row.get('status','ok') != 'ok': raise ValueError('upstream_not_ok')
                path=Path(row['audio_path']); path=path if path.is_absolute() else source.parent/path
                original_sha=digest(path)
                if row.get('audio_sha256') and row['audio_sha256'] != original_sha: raise ValueError('source_audio_hash_mismatch')
                wave,sr=sf.read(path, dtype='float32', always_2d=True)
                if not len(wave) or not np.isfinite(wave).all(): raise ValueError('empty_or_nonfinite_audio')
                start,end=window_bounds(row,len(wave)/sr)
                cut=wave[round(start*sr):round(end*sr)].mean(axis=1)
                if sr!=16000:
                    divisor=math.gcd(sr,16000); cut=resample_poly(cut,16000//divisor,sr//divisor)
                if len(cut)!=96000: raise ValueError('resampled_window_not_six_seconds')
                target=out/(safe_id(row['id'])+'.wav'); sf.write(target,cut,16000,subtype='FLOAT')
                result.update(status='ok', window_path=str(target), window_sha256=digest(target),
                              source_audio_sha256=original_sha, source_sample_rate=sr,
                              window_start_s=start, window_end_s=end, window_policy='first_six_seconds_of_reviewed_span')
            except Exception as e:
                result.update(status='excluded', exclusion=f'{type(e).__name__}: {e}')
            append(stream,result)
    dump(out/'PROVENANCE.json', {'input_sha256':digest(source), 'window_manifest_sha256':digest(out/'windows.jsonl'), 'planned':len(records)})

if __name__=='__main__': main()
