"""On compute host, export per-window detector outputs and identity-matched agreement.

No average across recognizers. No claimed accent-strength calibration or accuracy.
"""
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path
from common import dump, rows

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--scores',nargs='+',required=True); ap.add_argument('--out',required=True)
    a=ap.parse_args(); out=Path(a.out); out.mkdir(parents=True,exist_ok=False)
    groups=defaultdict(list); all_rows=[]; maps={}
    for source in a.scores:
        records=rows(source)
        detector_names={r['detector'] for r in records}
        if len(detector_names)!=1: raise ValueError('One detector per file required')
        detector=next(iter(detector_names))
        if detector in maps: raise ValueError('Duplicate detector file')
        maps[detector]={r['id']:r for r in records}
        for r in records:
            key=(detector,r.get('model','unknown'),r.get('condition',r.get('language','unknown')),r.get('method','original'))
            groups[key].append(r)
            all_rows.append({k:r.get(k) for k in ['id','detector','model','method','condition','content_group','status',
                'window_sha256','window_start_s','window_end_s','target_label','target_probability','top_label','error','exclusion']})
    with (out/'per_window.csv').open('x',encoding='utf-8',newline='') as f:
        fields=list(all_rows[0]) if all_rows else ['id']; writer=csv.DictWriter(f,fields); writer.writeheader(); writer.writerows(all_rows)
    summary=[]
    for key,group in sorted(groups.items()):
        valid=[r for r in group if r['status']=='ok']
        summary.append({'detector':key[0],'model':key[1],'condition':key[2],'method':key[3],
            'planned':len(group),'status_counts':dict(Counter(r['status'] for r in group)),
            'mean_target_probability':sum(r['target_probability'] for r in valid)/len(valid) if valid else None,
            'warning':'Descriptive only; different texts, speakers, or detector scales are not interchangeable'})
    import itertools
    agreements=[]
    for x,y in itertools.combinations(sorted(maps),2):
        union=set(maps[x])|set(maps[y]); valid=[]
        for i in sorted(union):
            rx,ry=maps[x].get(i),maps[y].get(i)
            if not rx or not ry or rx['status']!='ok' or ry['status']!='ok': continue
            if rx['window_sha256']!=ry['window_sha256']: raise ValueError('Same ID refers to different audio windows')
            valid.append((rx['target_probability'],ry['target_probability']))
        rho=None
        if len(valid)>2:
            from scipy.stats import spearmanr
            import math
            value=float(spearmanr([v[0] for v in valid],[v[1] for v in valid]).statistic)
            rho=value if math.isfinite(value) else None
        agreements.append({'detectors':[x,y],'planned_union':len(union),'valid_same_audio':len(valid),
                           'missing_or_failed':len(union)-len(valid),'spearman':rho})
    dump(out/'summary.json',{'groups':summary,'detector_agreement':agreements,
        'interpretation':'Agreement is not accuracy. Chinese and East Asia labels differ. Do not select a winner on this audit and call it independent validation.'})

if __name__=='__main__': main()
