"""CPU metadata analysis only. Run under SSRDE Slurm; no inference."""
import csv,json,math,os,random,statistics
from pathlib import Path
assert os.environ.get('SLURM_JOB_ID')
p=Path(__file__).parent
rows=list(csv.DictReader((p/'human_ratings.csv').open()))
wer=json.loads((p/'validation_wer.json').read_text())
out={'job':os.environ['SLURM_JOB_ID'],'seed':20261203,'resamples':10000,'wer':{},'listener':{}}
for m in ['original','fixed','linear']:
 rr=[r for r in wer if r['method']==m]
 assert len(rr)==16 and all(r['wer'] is not None for r in rr)
 out['wer'][m]={'n':16,'macro_mean':statistics.mean(r['wer'] for r in rr)}
groups=sorted({r['content_group'] for r in rows})
def percentile(x,p):
 x=sorted(x);v=(len(x)-1)*p;i=int(v);return x[i]+(x[min(i+1,len(x)-1)]-x[i])*(v-i)
for method in ['linear','fixed']:
 for metric in ['accent','naturalness']:
  index={(r['participant'],r['item'],r['method']):r for r in rows}
  diffs={g:[] for g in groups}
  for (participant,item,m),r in index.items():
   if m!=method:continue
   diffs[r['content_group']].append(int(r[metric])-int(index[participant,item,'original'][metric]))
  all_d=[d for g in groups for d in diffs[g]]
  rng=random.Random(20261203);boot=[]
  for _ in range(10000):
   sampled=[d for g in rng.choices(groups,k=len(groups)) for d in diffs[g]]
   boot.append(statistics.mean(sampled))
  pos=sum(d>0 for d in all_d);neg=sum(d<0 for d in all_d);n=pos+neg
  sign=min(1,2*sum(math.comb(n,k) for k in range(min(pos,neg)+1))/(2**n)) if n else 1
  out['listener'][method+'_'+metric]={'mean_delta':statistics.mean(all_d),'ci95':[percentile(boot,.025),percentile(boot,.975)],'less':neg,'ties':len(all_d)-n,'greater':pos,'sign_p_non_independent':sign,'clusters':len(groups),'pairs':len(all_d)}
(p/'AUDIT_RESULT.json').write_text(json.dumps(out,indent=2))
print(json.dumps(out))
