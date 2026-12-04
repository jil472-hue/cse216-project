"""All-attempt paired evaluation; no parameter fitting or score-based filtering."""
import os,json,hashlib
from pathlib import Path
import numpy as np
import soundfile as sf
P=Path(__file__).parent
attempts=[json.loads(z) for z in (P/'ALL_ATTEMPTS.jsonl').read_text().splitlines()];d=json.loads((P/'scored/dataset.json').read_text());scored={r['id']:r for r in d['records']};rows=[];by_source={}
for a in attempts:
 mode=a.get('pilot_mode','baseline_reuse');source=a['case'].get('pilot_source_id',a['id']);r=scored.get(a['id']);audio=a.get('output_audio');available=bool(audio and Path(audio).is_file());peak=clipping=None
 if available:
  w,sr=sf.read(audio,dtype='float32');peak=float(np.max(np.abs(w)));clipping=float(np.mean(np.abs(w)>=.999))
 item={'id':a['id'],'source_id':source,'content_group':a['case']['content_group'],'condition':a['case']['condition'],'mode':mode,'generation_status':a['status'],'scored':r is not None,'raw_p_chinese':None if r is None else r['y'],'english_scope':None if r is None else r['language_scope'],'target_start_s':None if r is None else r['target_start_s'],'target_end_s':None if r is None else r['target_end_s'],'audio':audio if available else None,'sha256':a.get('output_audio_sha256'),'duration_s':a.get('audio_seconds'),'sample_peak':peak,'clipped_fraction':clipping,'thinker_text_exact':a.get('exact_forced_text_verified',False),'speech_eos':a.get('audio_generation_ended_on_eos',False),'auditory_quality_not_validated':True,'controller':a.get('step_trace',{}).get('continuous_controller'),'identity_score_alias':False}
 rows.append(item)
 if mode=='baseline_reuse':by_source[source]=item
for item in rows:
 if item['mode']=='baseline_reuse' or item['scored'] or item['generation_status']!='ok':continue
 base=by_source[item['source_id']]
 if item['sha256'] and item['sha256']==base['sha256'] and base['scored']:
  with np.load(Path(item['audio']).parent/'control_trace.npz',allow_pickle=False) as z:item['identity_alias_zero_alpha']=bool(np.all(z['fraction']==0))
  # Exact same output bytes have the same acoustic score even when a small
  # nonzero latent edit leaves every sampled code unchanged. Do not assert
  # zero edit or mistake duplicate-audio exclusion for a generation failure.
  assert next(a for a in attempts if a['id']==item['id'])['case']['english_target_text']==next(a for a in attempts if a['id']==base['id'])['case']['english_target_text']
  for k in ['raw_p_chinese','english_scope','target_start_s','target_end_s']:item[k]=base[k]
  item['identity_score_alias']=True
paired=[]
for item in rows:
 if item['mode']=='baseline_reuse':continue
 base=by_source[item['source_id']];valid=item['raw_p_chinese'] is not None and base['raw_p_chinese'] is not None
 paired.append({'id':item['id'],'source_id':item['source_id'],'content_group':item['content_group'],'condition':item['condition'],'mode':item['mode'],'generation_status':item['generation_status'],'baseline_score':base['raw_p_chinese'],'steered_score':item['raw_p_chinese'],'delta_score':item['raw_p_chinese']-base['raw_p_chinese'] if valid else None,'identity_alias_verified':item['identity_score_alias'],'duration_ratio':item['duration_s']/base['duration_s'] if item['duration_s'] is not None and base['duration_s'] is not None and base['duration_s'] > 0 else None})
def stats(cells,expected_per_content):
 valid=[r for r in cells if r['delta_score'] is not None];dy=np.asarray([r['delta_score'] for r in valid]);groups={}
 for r in valid:groups.setdefault(r['content_group'],[]).append(r['delta_score'])
 complete=np.asarray([np.mean(v) for v in groups.values() if len(v)==expected_per_content]);ci=None
 if len(complete)>1:
  rng=np.random.default_rng(2026110196);boot=complete[rng.integers(0,len(complete),(2000,len(complete)))].mean(1);ci=np.quantile(boot,[.025,.975]).tolist()
 return {'planned':len(cells),'paired_scores_available':len(valid),'missing_pairs':len(cells)-len(valid),'baseline_mean':float(np.mean([r['baseline_score'] for r in valid])) if len(valid) else None,'steered_mean':float(np.mean([r['steered_score'] for r in valid])) if len(valid) else None,'mean_delta':float(dy.mean()) if len(dy) else None,'median_delta':float(np.median(dy)) if len(dy) else None,'decreased':int((dy<0).sum()),'increased':int((dy>0).sum()),'unchanged':int((dy==0).sum()),'complete_content_groups_for_CI':len(complete),'content_bootstrap_delta_CI95':ci,'CI_excludes_incomplete_contents':True}
aggregate={}
for mode in ['affine']:
 cells=[r for r in paired if r['mode']==mode];z={'all':stats(cells,4)}
 for condition in ['read_en','read_cs','respond_zh_en','respond_zh_cs']:z[condition]=stats([r for r in cells if r['condition']==condition],1)
 z['pure_en']=stats([r for r in cells if r['condition'] in ['read_en','respond_zh_en']],2);z['mixed']=stats([r for r in cells if r['condition'] in ['read_cs','respond_zh_cs']],2);aggregate[mode]=z
summary={'job':os.environ['SLURM_JOB_ID'],'status':'expanded_native_matched_fixed_vs_dynamic_evaluation_complete_not_adopted','planned':{'contents':len(set(r['content_group'] for r in rows)),'baseline':len(by_source),'affine':len(by_source)},'rows':rows,'paired':paired,'aggregate':aggregate,'exclusions':d['exclusions'],'new_probe_fits':0,'linear_policy_candidate_in_training':True,'fresh_confirmation_opened':False,'limits':['Gain tuning/validation subsets of existing development collection; not untouched final confirmation.','Same-content cases use content-excluded OOF probes.','Independently localized English windows can shift; no exact wordalignment.','RawpChinese is not humanseverity.','Failed/truncated/missing records retained; no score-based resampling.']}
(P/'SUMMARY.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2));print(json.dumps({'status':'scored','aggregate':aggregate}))
artifacts=[]
for f in sorted(P.rglob('*')):
 if f.is_file() and any(x in f.parts for x in ['scored','language','baseline','generated']) and f.suffix in ['.wav','.json','.jsonl','.npz','.txt']:
  artifacts.append({'path':str(f),'bytes':f.stat().st_size,'sha256':hashlib.sha256(f.read_bytes()).hexdigest()})
(P/'SCORED_COMPLETE.json').write_text(json.dumps({'job':os.environ['SLURM_JOB_ID'],'summary_sha256':hashlib.sha256((P/'SUMMARY.json').read_bytes()).hexdigest(),'artifacts':artifacts},indent=2))
