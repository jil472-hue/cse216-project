"""Reproduce report numbers from released numeric tables; run on allocated compute.

No model inference, no fitting, no audio required. All scopes remain separate.
"""
import argparse
from collections import defaultdict
import csv
import json
import math
import os
from pathlib import Path
import statistics

def ranks(values):
    order=sorted(range(len(values)),key=values.__getitem__);result=[0.]*len(values);i=0
    while i<len(order):
        j=i+1
        while j<len(order) and values[order[j]]==values[order[i]]:j+=1
        for k in order[i:j]:result[k]=(i+1+j)/2
        i=j
    return result

def rho(x,y):
    if len(x)<3:return None
    x,y=ranks(x),ranks(y);mx,my=statistics.mean(x),statistics.mean(y)
    den=math.sqrt(sum((v-mx)**2 for v in x)*sum((v-my)**2 for v in y))
    return sum((a-mx)*(b-my) for a,b in zip(x,y))/den if den else None

def read_csv(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',type=Path,default=Path(__file__).resolve().parents[1]/'data')
    ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('Run numerical analysis inside an allocated compute job')
    if a.out.exists():raise RuntimeError('Refusing to overwrite existing result')
    h=read_csv(a.data/'human_ratings.csv'); identity=[(r['participant'],r['item'],r['clip']) for r in h]
    if len(identity)!=len(set(identity)):raise ValueError('Duplicate rating identity')
    methods={m:{'n':len(rr),'mean_accent':statistics.mean(int(r['accent']) for r in rr),
        'mean_naturalness':statistics.mean(int(r['naturalness']) for r in rr)}
        for m in ['original','fixed','linear'] if (rr:=[r for r in h if r['method']==m])}
    clips=defaultdict(list)
    for r in h:clips[(r['item'],r['clip'])].append(r)
    if any(len(rr)!=2 for rr in clips.values()):raise ValueError('Need both listeners per clip')
    keys=sorted(clips)
    humanrho=rho([statistics.mean(int(r['accent']) for r in clips[k]) for k in keys],
                 [float(clips[k][0]['accentcl']) for k in keys])
    listener_rho=rho([int(next(r for r in clips[k] if r['participant']=='P01')['accent']) for k in keys],
                     [int(next(r for r in clips[k] if r['participant']=='P02')['accent']) for k in keys])
    targets={'accentcl':'chinese','ylacombe':'Chinese','vox_wavlm':'East Asia','dima':'mandarin'}
    scores={}
    for alias in targets:
        values=json.loads((a.data/f'{alias}_48_scores.json').read_text(encoding='utf-8'))
        scores[alias]={r['id']:r for r in values if r['status']=='ok'}
    rank_results={}
    for alias in ['ylacombe','vox_wavlm','dima']:
        common=sorted(set(scores['accentcl'])&set(scores[alias]))
        for i in common:
            if scores['accentcl'][i]['audio_sha256']!=scores[alias][i]['audio_sha256']:raise ValueError('Different waveform under same ID')
        rank_results[alias]={'n':len(common),'spearman':rho([scores['accentcl'][i]['probabilities']['chinese'] for i in common],
            [scores[alias][i]['probabilities'][targets[alias]] for i in common])}
    pairrows=read_csv(a.data/'detector_pairs.csv');pair_results={}
    for scope in ['original_content_matched','frozen_validation16']:
        rr=[r for r in pairrows if r['scope']==scope];valid=[r for r in rr if r['all4_available']=='True']
        same={}
        for alias in ['ylacombe','vox_wavlm','dima']:
            same[alias]=sum(r['accentcl_higher_member']==r[f'{alias}_higher_member'] for r in valid)
        pair_results[scope]={'planned':len(rr),'all4_available':len(valid),'missing':len(rr)-len(valid),'same_direction_with_accentcl':same}
    result={'job':os.environ['SLURM_JOB_ID'],'human':{'rating_rows':len(h),'unique_clips':len(clips),'methods':methods,
        'spearman_mean_human_vs_accentcl':humanrho,'between_listener_accent_spearman':listener_rho},
        'clip_rank_agreement':rank_results,'paired_order_agreement':pair_results,
        'limitation':'Descriptive agreement is not accuracy. Paired comparisons share content; no independence or causal claim.'}
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
