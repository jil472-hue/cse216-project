"""Unbounded signed affine steering policy, actual-audio black-box fitting.
Runs only in the department n01 Slurm allocation. No coefficient clipping.
"""
import os,json,hashlib,subprocess,shutil,time,math,socket
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
assert os.environ.get('SLURM_JOB_ID') and socket.gethostname().split('.')[0]=='ssrde-c-n01'
P=Path(__file__).parent; OLD=Path('/var/tmp/accentcl_steer96_native_full_v1_jil472')
GEN='/var/tmp/accentcl_arm_local_omni_v2_jil472/bin/python'
SCORE='/var/tmp/accentcl_arm_local_scoring_v2_jil472/bin/python'
MODEL='/var/tmp/accentcl_arm_omni_assets_v1_jil472/models/qwen'
R=Path('/var/tmp/accentcl_arm_postprocess_v2_jil472/runtime_root')
plan=json.loads((P/'PLAN.json').read_text());assert plan['max_new_training_policies']==6
summary=json.loads((OLD/'SUMMARY.json').read_text());qa=json.loads((OLD/'CONTENT_ASR_QA.json').read_text())
qa_by={r['id']:r for r in qa['rows']};parent_rows={r['id']:r for r in summary['rows']}
old_attempts=[json.loads(x) for x in (OLD/'ALL_ATTEMPTS.jsonl').read_text().splitlines()]
base_attempts={r['id']:r for r in old_attempts if r.get('pilot_mode','baseline_reuse')=='baseline_reuse'}
dataset=json.loads((OLD/'scored/dataset.json').read_text())
base_records={r['id']:r for r in dataset['records']}
cache={};history=[];new_count=0

def dump(path,value):
 tmp=Path(str(path)+'.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2));tmp.replace(path)

def run(command,log,env=None,allowed=(0,)):
 with log.open('w') as f:r=subprocess.run(command,stdout=f,stderr=subprocess.STDOUT,env=env)
 if r.returncode not in allowed:raise RuntimeError(f'{command[1]} exit={r.returncode}; see {log}')

def loss_rows(rows,asr):
 # Content, clipping and duration are observable safeguards, not naturalness labels.
 values=[];details=[]
 for item in rows:
  if item['mode']=='baseline_reuse':continue
  base=parent_rows[item['source_id']];bq=qa_by[item['source_id']];q=asr.get(item['id'],{})
  valid=item['generation_status']=='ok' and item['raw_p_chinese'] is not None and q.get('status')=='transcribed'
  if valid:
   accent=item['raw_p_chinese']-base['raw_p_chinese']
   content=max(q['wer']-bq['wer'],0.)
   duration=abs(math.log(item['duration_s']/base['duration_s']))
   clipping=max(float(item.get('clipped_fraction') or 0)-float(base.get('clipped_fraction') or 0),0.)
   value=accent+.25*content+.10*duration+clipping
  else:accent=content=duration=clipping=None;value=1.
  values.append(value);details.append({'id':item['id'],'valid':valid,'accent_delta':accent,'positive_wer_delta':content,'absolute_log_duration_ratio':duration,'positive_clipping_delta':clipping,'loss':value})
 return float(np.mean(values)),details

def warm(c,groups):
 ids=[r['id'] for r in summary['rows'] if r['mode']=='baseline_reuse' and r['content_group'] in groups]
 if c==[0.,0.]:return 0.,[{'id':i,'valid':True,'loss':0.} for i in ids]
 rows=[r for r in summary['rows'] if r['mode']=='fixed005' and r['content_group'] in groups]
 assert len(rows)==len(ids)
 return loss_rows(rows,qa_by)

def evaluate(c,groups,name):
 global new_count
 c=[float(x) for x in c];assert np.isfinite(c).all()
 d=P/name;assert not d.exists(),'No retry/reuse of already-attempted directory'
 d.mkdir();dump(d/'COEFFICIENTS.json',{'coefficients':c,'policy':'alpha=intercept+slope*probe_prediction','bounds':None,'groups':groups,'parent_plan_sha256':hashlib.sha256((P/'PLAN.json').read_bytes()).hexdigest()})
 bases=[r for r in base_attempts.values() if r['case']['content_group'] in groups];assert len(bases)==4*len(groups)
 cases=[]
 for base in bases:
  case=dict(base['case']);case['pilot_source_id']=base['id'];case['id']=base['id']+'_'+name;cases.append(case)
 (d/'CASES.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in cases))
 dump(P/'RUNNING.json',{'stage':'generate','policy':name,'coefficients':c,'new_training_policies_attempted':new_count,'groups':groups,'job':os.environ['SLURM_JOB_ID']})
 env=dict(os.environ,ACCENT_STEERING_MODE='affine',ACCENT_STEERING_BUNDLE=str(OLD/'BUNDLE.json'),ACCENT_AFFINE_COEFFICIENTS=json.dumps(c))
 run([GEN,'-B',str(P/'generate_arm_qa.py'),'--cases',str(d/'CASES.jsonl'),'--out',str(d/'generated'),'--model',MODEL,'--legacy-dir',str(P),'--run-id',name,'--seed','42','--decoder-seed','43','--max-new-tokens','3072','--minimum-free-gib','10'],d/'generation.log',env,allowed=(0,1))
 attempts=[json.loads(x) for x in (d/'generated/results.jsonl').read_text().splitlines()];assert len(attempts)==len(cases) and {r['id'] for r in attempts}=={r['id'] for r in cases}
 for r in attempts:r['pilot_mode']='affine'
 (d/'NEW_ATTEMPTS.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in attempts))
 (d/'ALL_ATTEMPTS.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in bases+attempts))
 for source,target in [('lid_template.py','lid.py'),('report_template.py','report.py'),('asr_template.py','asr.py')]:shutil.copyfile(P/source,d/target)
 dump(P/'RUNNING.json',{'stage':'external_audio_evaluation','policy':name,'coefficients':c,'job':os.environ['SLURM_JOB_ID']})
 run([SCORE,'-I','-B',str(d/'lid.py')],d/'language.log',env)
 run([SCORE,'-I','-B',str(R/'accentcl_overnight_v3/build_dataset.py'),'--manifest',str(d/'NEW_ATTEMPTS.jsonl'),'--language-audit',str(d/'language/acoustic_language.json'),'--out',str(d/'scored'),'--parent',str(R/'qwen3_accent_pilot'),'--device','cuda','--feature-seconds','2','--minimum-feature-seconds','2','--forecast-gap-seconds','.5','--target-seconds','6','--mixed-extra-trim-seconds','1','--max-anchors','1'],d/'scoring.log',env,allowed=(0,2))
 f=d/'scored/dataset.json';ds=json.loads(f.read_text());dump(d/'NEW_SCORED_DATASET_ORIGINAL.json',ds)
 # Reuse exact existing baseline scores/records; do not rerun old baseline models.
 ds['records']=[base_records[b['id']] for b in bases]+ds['records'];dump(f,ds)
 run([SCORE,'-I','-B',str(d/'report.py')],d/'report.log',env)
 run([SCORE,'-I','-B',str(d/'asr.py')],d/'asr.log',env)
 report=json.loads((d/'SUMMARY.json').read_text());aq=json.loads((d/'CONTENT_ASR_QA.json').read_text());value,details=loss_rows(report['rows'],{r['id']:r for r in aq['rows']})
 result={'policy':name,'coefficients':c,'objective':value,'details':details,'accent':report['aggregate']['affine'],'content_qa':aq['aggregate']['affine'],'generation_statuses':[r['status'] for r in attempts],'groups':groups,'actual_audio_response':True}
 dump(d/'POLICY_RESULT.json',result);return result

def objective(c):
 global new_count
 key=tuple(float(x) for x in c)
 if key in cache:return cache[key]['objective']
 if new_count>=6:raise RuntimeError('Frozen six-new-policy generation budget exhausted')
 new_count+=1;name=f'train_{new_count:02d}'
 result=evaluate(c,plan['train_groups'],name);cache[key]=result;history.append(result)
 dump(P/'OPTIMIZATION_HISTORY.json',{'new_training_policies_attempted':new_count,'evaluations':history,'validation_not_opened':True})
 return result['objective']

for c in [[0.,0.],[.05,0.]]:
 value,details=warm(c,plan['train_groups']);r={'coefficients':c,'objective':value,'details':details,'existing_audio_reused':True};cache[tuple(c)]=r;history.append(r)
dump(P/'OPTIMIZATION_HISTORY.json',{'evaluations':history,'validation_not_opened':True})
# Initial scales are search step sizes, never lower/upper limits. Nelder-Mead
# can reflect/expand in either sign with no bounds, threshold or output clipping.
result=minimize(objective,[.05,0.],method='Nelder-Mead',options={'initial_simplex':np.asarray([[0.,0.],[.05,0.],[0.,.25]]),'maxfev':8,'maxiter':20,'xatol':.001,'fatol':.0001})
best=min(cache.values(),key=lambda r:r['objective']);c=best['coefficients']
dump(P/'FROZEN_BEST_POLICY.json',{'coefficients':c,'training_objective':best['objective'],'all_training_evaluations':history,'optimizer_result':{'x':result.x.tolist(),'fun':float(result.fun),'success':bool(result.success),'message':str(result.message)},'domain':'R2 unbounded signed','validation_groups':plan['validation_groups'],'training_complete_before_validation':True,'not_a_global_optimum_guarantee':True})
if c in [[0.,0.],[.05,0.]]:
 val,details=warm(c,plan['validation_groups']);validation={'coefficients':c,'objective':val,'details':details,'existing_audio_reused':True}
else:validation=evaluate(c,plan['validation_groups'],'validation_frozen_best')
validation['beats_original_combined_objective']=validation['objective']<0
validation['cached_fixed005_validation_objective']=warm([.05,0.],plan['validation_groups'])[0]
validation['not_automatically_adopted']=True
dump(P/'VALIDATION_RESULT.json',validation)
dump(P/'COMPLETE.json',{'job':os.environ['SLURM_JOB_ID'],'status':'bounded_budget_unbounded_coefficients_optimization_complete_not_adopted','best_coefficients':c,'validation':validation,'new_training_policies':new_count,'no_global_optimum_claim':True,'confirmation_set_opened':False})
