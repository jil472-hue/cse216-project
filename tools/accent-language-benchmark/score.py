"""Score already reviewed common English windows; preserve every attempted ID.

Use --limit 1 into a distinct smoke directory before authorizing a full batch.
Resume only skips prior attempted IDs; failures are NEVER retried automatically.
"""
import argparse
from pathlib import Path
from common import append, digest, dump, load, rows

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--manifest',required=True); ap.add_argument('--assets',required=True)
    ap.add_argument('--detector',choices=['accentcl','mms','vox'],required=True)
    ap.add_argument('--device',default='cuda'); ap.add_argument('--out',required=True)
    ap.add_argument('--limit',type=int); ap.add_argument('--resume',action='store_true')
    a=ap.parse_args(); manifest=Path(a.manifest).resolve(); records=rows(manifest)
    if a.limit is not None:
        if a.limit<1: raise ValueError('limit must be positive')
        records=records[:a.limit]
    out=Path(a.out).resolve()
    signature={'manifest_sha256':digest(manifest),'asset_lock_sha256':digest(Path(a.assets)/'LOCK.json'),
               'detector':a.detector,'device':a.device,'limit':a.limit,'score_source_sha256':digest(__file__),
               'adapter_source_sha256':digest(Path(__file__).with_name('detectors.py'))}
    done=set()
    if a.resume:
        if load(out/'RUN.json')!=signature: raise ValueError('Resume signature changed')
        done={r['id'] for r in rows(out/'scores.jsonl')}
    else:
        out.mkdir(parents=True,exist_ok=False); dump(out/'RUN.json',signature)
    model=None; errors=0
    with (out/'scores.jsonl').open('a' if a.resume else 'x',encoding='utf-8') as stream:
        for row in records:
            if row['id'] in done: continue
            result={**row,'detector':a.detector}
            if row['status']!='ok':
                result.update(status='excluded'); append(stream,result); continue
            try:
                import numpy as np
                import soundfile as sf
                path=Path(row['window_path']); path=path if path.is_absolute() else manifest.parent/path
                if digest(path)!=row['window_sha256']: raise ValueError('Window hash mismatch')
                wave,sr=sf.read(path,dtype='float32',always_2d=False)
                if sr!=16000 or wave.shape!=(96000,) or not np.isfinite(wave).all(): raise ValueError('Invalid window')
                if model is None:
                    from detectors import Detector
                    model=Detector(a.detector,a.assets,a.device); dump(out/'PROVENANCE.json',model.provenance)
                probabilities=model.score(wave)
                result.update(status='ok',probabilities=probabilities,target_label=model.target,
                              target_probability=probabilities[model.target],top_label=max(probabilities,key=probabilities.get))
            except Exception as e:
                result.update(status='failed',error=f'{type(e).__name__}: {e}'); errors+=1
            append(stream,result)
            if result['status']=='failed':
                dump(out/'STOPPED.json',{'id':row['id'],'error':result['error'],'remaining':'unattempted; inspect before resume'})
                return 1
    final=rows(out/'scores.jsonl')
    dump(out/'COMPLETE.json',{'planned':len(records),'attempted':len(final),'ok':sum(r['status']=='ok' for r in final),
                             'failed':sum(r['status']=='failed' for r in final),'scores_sha256':digest(out/'scores.jsonl')})
    return 1 if any(r['status']=='failed' for r in final) else 0

if __name__=='__main__': raise SystemExit(main())
