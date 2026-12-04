"""One frozen Whisper content-only pass on successful evaluated English scopes."""
import os,socket,json,re,hashlib
from pathlib import Path
assert os.environ.get('SLURM_JOB_ID') and socket.gethostname().split('.')[0]=='ssrde-c-n01'
P=Path(__file__).parent;OUT=P/'CONTENT_ASR_QA.json';assert not OUT.exists()
import numpy as np
import soundfile as sf
import librosa
import torch
from transformers import AutoProcessor,WhisperForConditionalGeneration
model_path='/var/tmp/accentcl_arm_local_scoring_assets_v2_jil472/rootfs/tmp/ascend_pilot_20261021/qwen3_accent_pilot/hf/hub/models--openai--whisper-large-v3/snapshots/06f233fe06e710322aca913c1bc4249a0d71fce1'
processor=AutoProcessor.from_pretrained(model_path,local_files_only=True);model=WhisperForConditionalGeneration.from_pretrained(model_path,local_files_only=True,torch_dtype=torch.float16,attn_implementation='sdpa').cuda().eval()
oldqa=json.loads(Path('/var/tmp/accentcl_steer96_native_full_v1_jil472/CONTENT_ASR_QA.json').read_text());oldby={r['id']:r for r in oldqa['rows']}
s=json.loads((P/'SUMMARY.json').read_text());attempts={r['id']:r for r in [json.loads(z) for z in (P/'ALL_ATTEMPTS.jsonl').read_text().splitlines()]};rows=[];cache={}
def words(t):return re.findall(r"[a-z]+(?:'[a-z]+)?|[0-9]+",t.lower())
def wer(a,b):
 previous=list(range(len(b)+1))
 for i,x in enumerate(a,1):
  current=[i]
  for j,y in enumerate(b,1):current.append(min(previous[j]+1,current[j-1]+1,previous[j-1]+(x!=y)))
  previous=current
 return previous[-1]/max(len(a),1)
for r in s['rows']:
 scope=r['english_scope'];meta={k:r[k] for k in ['id','source_id','mode','condition','content_group']}
 if r['generation_status']!='ok' or r['audio'] is None or scope is None:
  rows.append({**meta,'status':'no_evaluable_audio_or_English_scope'});continue
 if scope['end_s']-scope['start_s']>30:
  rows.append({**meta,'status':'scope_over30s_not_silently_truncated'});continue
 key=(r['sha256'],scope['start_s'],scope['end_s'])
 if r['mode']=='baseline_reuse':
  old=oldby[r['id']];assert old['audio_sha256']==r['sha256'] and old['scope']==scope;result={**old,**meta,'reused_existing_baseline_QA':True};rows.append(result);cache[key]=result;continue
 if key in cache:rows.append({**cache[key],**meta,'reused_identical_audio_and_scope':True});continue
 try:
  wave,sr=sf.read(r['audio'],dtype='float32',always_2d=True);wave=wave.mean(1)[round(scope['start_s']*sr):round(scope['end_s']*sr)];assert len(wave)>0
  if sr!=16000:wave=librosa.resample(wave,orig_sr=sr,target_sr=16000)
  inputs=processor(wave,sampling_rate=16000,return_tensors='pt',return_attention_mask=True);inputs={k:v.to('cuda',dtype=torch.float16 if v.is_floating_point() else v.dtype) for k,v in inputs.items()}
  with torch.inference_mode():ids=model.generate(**inputs,language='en',task='transcribe',do_sample=False,max_new_tokens=256)
  transcript=processor.batch_decode(ids,skip_special_tokens=True)[0];reference=attempts[r['id']]['case']['english_target_text'];result={**meta,'status':'transcribed','transcript':transcript,'reference':reference,'wer':wer(words(reference),words(transcript)),'audio_sha256':r['sha256'],'scope':scope,'reused_identical_audio_and_scope':False};cache[key]=result;rows.append(result)
 except Exception as e:rows.append({**meta,'status':'asr_error','error':str(e)})
 (P/'CONTENT_ASR_PROGRESS.json').write_text(json.dumps({'job':os.environ['SLURM_JOB_ID'],'done':len(rows),'total':len(s['rows']),'last_status':rows[-1]['status']},ensure_ascii=False));print(json.dumps({'done':len(rows),'id':r['id'],'status':rows[-1]['status']}),flush=True)
byid={r['id']:r for r in rows};paired=[]
for r in rows:
 if r['mode']=='baseline_reuse' or r['status']!='transcribed':continue
 b=byid[r['source_id']]
 if b['status']=='transcribed':paired.append({'id':r['id'],'mode':r['mode'],'content_group':r['content_group'],'condition':r['condition'],'baseline_wer':b['wer'],'steered_wer':r['wer'],'delta_wer':r['wer']-b['wer']})
aggregate={}
for mode in ['affine']:
 v=[r for r in paired if r['mode']==mode];delta=np.asarray([r['delta_wer'] for r in v]);aggregate[mode]={'paired_available':len(v),'baseline_mean_wer':float(np.mean([r['baseline_wer'] for r in v])) if v else None,'steered_mean_wer':float(np.mean([r['steered_wer'] for r in v])) if v else None,'mean_delta':float(delta.mean()) if v else None,'worse':int((delta>1e-12).sum()),'better':int((delta< -1e-12).sum()),'unchanged':int((abs(delta)<=1e-12).sum())}
OUT.write_text(json.dumps({'job':os.environ['SLURM_JOB_ID'],'rows':rows,'paired':paired,'aggregate':aggregate,'purpose':'Whisper approximate content QA only, not accent supervision; scope trims may omit reference boundary words; ASR errors do not prove audio corruption.'},ensure_ascii=False,indent=2));print('ASR_QA_COMPLETE')
